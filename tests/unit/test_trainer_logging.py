from pathlib import Path

import pytest

from connectomics.config.pipeline import from_dict
from connectomics.training.lightning.trainer import create_trainer


@pytest.mark.parametrize("mode", ["test", "tune", "tune-test"])
def test_create_trainer_disables_logger_for_non_train_modes(tmp_path: Path, mode: str):
    cfg = from_dict(
        {
            "system": {"num_gpus": 0},
            "optimization": {"max_epochs": 1},
        }
    )

    trainer = create_trainer(cfg, run_dir=tmp_path, mode=mode)

    assert trainer.logger is None
    assert not (tmp_path / "logs").exists()


def test_create_trainer_disables_lightning_distributed_sampler_replacement_for_test(
    tmp_path: Path, monkeypatch
):
    cfg = from_dict(
        {
            "system": {"num_gpus": 0},
            "optimization": {"max_epochs": 1},
        }
    )
    captured = {}

    class _FakeTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.logger = kwargs.get("logger")

    monkeypatch.setattr("connectomics.training.lightning.trainer.pl.Trainer", _FakeTrainer)

    trainer = create_trainer(cfg, run_dir=tmp_path, mode="test")

    assert isinstance(trainer, _FakeTrainer)
    assert captured["use_distributed_sampler"] is False


def test_create_trainer_uses_single_mps_device_and_safe_precision(tmp_path: Path, monkeypatch):
    cfg = from_dict(
        {
            "system": {"accelerator": "mps", "num_gpus": 1},
            "optimization": {"max_epochs": 1, "precision": "16-mixed"},
        }
    )
    captured = {}

    class _FakeTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.logger = kwargs.get("logger")

    monkeypatch.setattr(
        "connectomics.training.lightning.trainer.resolve_accelerator_type",
        lambda _requested: "mps",
    )
    monkeypatch.setattr(
        "connectomics.training.lightning.trainer.get_accelerator_device_count",
        lambda _accelerator: 1,
    )
    monkeypatch.setattr("connectomics.training.lightning.trainer.pl.Trainer", _FakeTrainer)

    create_trainer(cfg, run_dir=tmp_path, mode="test")

    assert captured["accelerator"] == "mps"
    assert captured["devices"] == 1
    assert captured["precision"] == "32-true"
    assert captured["strategy"] == "auto"


def test_create_trainer_adds_periodic_step_checkpoint_callback(tmp_path: Path, monkeypatch):
    cfg = from_dict(
        {
            "system": {"num_gpus": 0},
            "optimization": {"max_epochs": 1},
            "monitor": {
                "checkpoint": {
                    "save_top_k": 3,
                    "save_every_n_steps": 50000,
                },
                "logging": {"images": {"enabled": False}},
            },
        }
    )
    checkpoint_kwargs = []
    trainer_kwargs = {}

    class _FakeModelCheckpoint:
        def __init__(self, **kwargs):
            checkpoint_kwargs.append(kwargs)

    class _FakeOptimizerStepCheckpoint(_FakeModelCheckpoint):
        pass

    class _FakeTrainer:
        def __init__(self, **kwargs):
            trainer_kwargs.update(kwargs)
            self.logger = kwargs.get("logger")

    monkeypatch.setattr(
        "connectomics.training.lightning.trainer.ModelCheckpoint",
        _FakeModelCheckpoint,
    )
    monkeypatch.setattr(
        "connectomics.training.lightning.trainer.OptimizerStepCheckpoint",
        _FakeOptimizerStepCheckpoint,
    )
    monkeypatch.setattr("connectomics.training.lightning.trainer.pl.Trainer", _FakeTrainer)

    trainer = create_trainer(cfg, run_dir=tmp_path, mode="train")

    assert isinstance(trainer, _FakeTrainer)
    assert len(checkpoint_kwargs) == 2
    assert checkpoint_kwargs[0]["save_top_k"] == 3
    assert checkpoint_kwargs[0]["monitor"] == cfg.monitor.checkpoint.monitor
    assert checkpoint_kwargs[1]["monitor"] is None
    assert checkpoint_kwargs[1]["filename"] == "{step:08d}"
    assert checkpoint_kwargs[1]["save_top_k"] == -1
    assert checkpoint_kwargs[1]["every_n_train_steps"] == 50000
    assert checkpoint_kwargs[1]["every_n_epochs"] == 0
    assert sum(isinstance(cb, _FakeModelCheckpoint) for cb in trainer_kwargs["callbacks"]) == 2
    checkpoints = [cb for cb in trainer_kwargs["callbacks"] if isinstance(cb, _FakeModelCheckpoint)]
    assert type(checkpoints[0]) is _FakeModelCheckpoint
    assert type(checkpoints[1]) is _FakeOptimizerStepCheckpoint


def test_last_only_checkpoint_is_resumable_before_training_finishes(tmp_path: Path):
    import pytorch_lightning as pl
    import torch
    from torch.utils.data import DataLoader

    cfg = from_dict(
        {
            "system": {"num_gpus": 0, "accelerator": "cpu"},
            "optimization": {"max_epochs": 3, "precision": "32-true"},
            "monitor": {
                "checkpoint": {"save_top_k": 0, "save_last": True},
                "logging": {"images": {"enabled": False}},
            },
        }
    )
    directory = tmp_path / "checkpoints"

    def check_file(step):
        assert list(directory.glob("*.ckpt")) == [directory / "last.ckpt"]
        saved = torch.load(directory / "last.ckpt", map_location="cpu", weights_only=False)
        assert saved["global_step"] == step
        assert saved["optimizer_states"][0]["state"]

    class TinyModel(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(2, 1)

        def on_train_epoch_start(self):
            if self.current_epoch:
                check_file(self.current_epoch)

        def training_step(self, batch, batch_idx):
            return self.layer(batch).mean()

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters())

    trainer = create_trainer(cfg, run_dir=tmp_path)
    trainer.fit(TinyModel(), DataLoader(torch.ones(1, 2)))
    check_file(3)


@pytest.mark.parametrize("accumulation", [1, 4])
@pytest.mark.parametrize("unit", ["epoch", "step"])
def test_validation_interval_counts_optimizer_steps(tmp_path: Path, accumulation, unit):
    cfg = from_dict(
        {
            "system": {"num_gpus": 0},
            "optimization": {
                "max_epochs": 1,
                "val_check_interval": 3,
                "val_check_interval_unit": unit,
                "accumulate_grad_batches": accumulation,
            },
        }
    )

    trainer = create_trainer(cfg, run_dir=tmp_path, mode="test")

    if unit == "step":
        assert trainer.check_val_every_n_epoch is None
        assert trainer.val_check_interval == 3 * accumulation
    else:
        assert trainer.check_val_every_n_epoch == 3
        assert trainer.val_check_interval == 1.0


def test_training_keeps_loss_history_and_step_checkpoints(tmp_path: Path, capsys):
    """Loss reaches the console, CSV and TensorBoard; step checkpoints are not overwritten."""
    import csv
    import json

    import pytorch_lightning as pl
    import torch
    from torch.utils.data import DataLoader

    cfg = from_dict(
        {
            "system": {"num_gpus": 0, "accelerator": "cpu"},
            "optimization": {"max_epochs": 3, "precision": "32-true", "log_every_n_steps": 1},
            "monitor": {
                "checkpoint": {
                    "save_top_k": 0,
                    "save_last": True,
                    "save_every_n_steps": 2,
                },
                "logging": {"images": {"enabled": False}},
            },
        }
    )

    class TinyModel(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(2, 1)

        def training_step(self, batch, batch_idx):
            loss = self.layer(batch).pow(2).mean()
            self.log("train_loss_total", loss, on_step=True, on_epoch=True)
            return loss

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters())

    trainer = create_trainer(cfg, run_dir=tmp_path)
    trainer.fit(TinyModel(), DataLoader(torch.ones(2, 2), batch_size=1))

    checkpoints = sorted(p.name for p in (tmp_path / "checkpoints").glob("*.ckpt"))
    assert checkpoints == [
        "last.ckpt",
        "step=00000002.ckpt",
        "step=00000004.ckpt",
        "step=00000006.ckpt",
    ]
    saved = torch.load(tmp_path / "checkpoints" / "step=00000004.ckpt", weights_only=False)
    assert saved["global_step"] == 4

    assert list((tmp_path / "logs").glob("events.out.tfevents.*"))
    with open(tmp_path / "logs" / "csv" / "metrics.csv") as stream:
        rows = list(csv.DictReader(stream))
    step_losses = [
        float(r["train_loss_total_step"]) for r in rows if r.get("train_loss_total_step")
    ]
    epoch_losses = [
        float(r["train_loss_total_epoch"]) for r in rows if r.get("train_loss_total_epoch")
    ]
    assert len(step_losses) == 6 and len(epoch_losses) == 3

    lines = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("[train-metrics] ")
    ]
    records = [json.loads(line.split(" ", 1)[1]) for line in lines]
    assert [r["epoch"] for r in records] == [0, 1, 2]
    assert [r["global_step"] for r in records] == [2, 4, 6]
    assert [r["train_loss_total_epoch"] for r in records] == pytest.approx(epoch_losses)
    assert all(r["scope"] == "rank0" and r["lr"] > 0 for r in records)


@pytest.mark.parametrize("value,enabled", [("auto", False), (" True ", True), ("false", False)])
def test_progress_and_csv(tmp_path, monkeypatch, value, enabled):
    import sys

    from pytorch_lightning.loggers import TensorBoardLogger

    from connectomics.training.lightning.callbacks import VisualizationCallback

    cfg = from_dict(
        {
            "system": {"num_gpus": 0},
            "monitor": {
                "logging": {
                    "progress_bar": value,
                    "csv": False,
                    "images": {"enabled": True, "include_val": True},
                }
            },
        }
    )
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    trainer = create_trainer(cfg, run_dir=tmp_path)
    assert (trainer.progress_bar_callback is not None) == enabled
    assert len(trainer.loggers) == 1 and isinstance(trainer.logger, TensorBoardLogger)
    assert next(cb for cb in trainer.callbacks if isinstance(cb, VisualizationCallback)).include_val


@pytest.mark.parametrize("value", ["on", "off", "yes", "invalid"])
def test_invalid_progress(tmp_path, value):
    cfg = from_dict({"monitor": {"logging": {"progress_bar": value}}})
    with pytest.raises(ValueError, match="progress_bar"):
        create_trainer(cfg, run_dir=tmp_path, mode="test")


def _fit_case(tmp_path, *, cadence=1, accum=1, enabled=True, detailed=True):
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.loggers import CSVLogger

    from connectomics.config import Config
    from connectomics.training.lightning.model import ConnectomicsModule

    cfg = Config()
    cfg.model.loss.losses = [{"function": "BCEWithLogitsLoss", "weight": 1.0}]
    cfg.monitor.nan_detection.check_every_n_steps = cadence
    cfg.monitor.nan_detection.enabled = enabled
    cfg.monitor.logging.detailed_losses = detailed
    module = ConnectomicsModule(cfg, model=torch.nn.Conv3d(1, 1, 1))
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=CSVLogger(str(tmp_path)),
        log_every_n_steps=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accumulate_grad_batches=accum,
    )
    optimizer = torch.optim.SGD(module.parameters(), lr=0.01)
    updates = []
    optimizer.register_step_post_hook(lambda *_: updates.append(trainer.global_step))
    module.configure_optimizers = lambda: optimizer
    return trainer, module, updates


def _train_loader(n, *, nan_batch=None, iterable=False):
    import torch
    from torch.utils.data import DataLoader, IterableDataset

    samples = [
        {
            "image": torch.ones(1, 2, 2, 2),
            "label": torch.full((1, 2, 2, 2), float("nan") if i == nan_batch else 0.0),
        }
        for i in range(n)
    ]

    class Stream(IterableDataset):
        def __iter__(self):
            yield from samples

    return DataLoader(Stream() if iterable else samples, batch_size=1)


@pytest.mark.parametrize("detailed", [True, False])
def test_lightning_emits_exact_loss_keys(tmp_path, detailed):
    import csv

    trainer, module, updates = _fit_case(tmp_path, detailed=detailed)
    trainer.fit(module, _train_loader(1))
    assert updates == [0] and module._deferred_nonfinite is None
    with open(Path(trainer.logger.log_dir) / "metrics.csv") as stream:
        keys = set(csv.DictReader(stream).fieldnames)
    assert {"train_loss_total_step", "train_loss_total_epoch"} <= keys
    for term in ("raw", "coef", "weighted"):
        assert f"train_loss_term_0_{term}_epoch" in keys
        assert (f"train_loss_term_0_{term}_step" in keys) == detailed


def test_invalid_check_cadence(tmp_path):
    with pytest.raises(ValueError, match="check_every_n_steps"):
        _fit_case(tmp_path, cadence=0)


@pytest.mark.parametrize("iterable", [False, True])
@pytest.mark.parametrize(
    "n,accum,cadence,bad,completed",
    [(5, 2, 2, 4, 2), (6, 4, 2, 4, 1), (6, 4, 3, 4, 1), (4, 2, 1, 0, 0)],
)
def test_nan_prevents_partial_update(tmp_path, iterable, n, accum, cadence, bad, completed):
    trainer, module, updates = _fit_case(tmp_path, cadence=cadence, accum=accum)
    with pytest.raises(
        ValueError, match="NaN/Inf detected during deferred" if n != 5 else "NaN/Inf"
    ):
        trainer.fit(module, _train_loader(n, nan_batch=bad, iterable=iterable))
    assert len(updates) == completed
    assert module._deferred_nonfinite is None


def test_disabled_detection_does_not_raise(tmp_path):
    trainer, module, updates = _fit_case(tmp_path, cadence=3, accum=4, enabled=False)
    trainer.fit(module, _train_loader(6, nan_batch=4))
    assert len(updates) == 2 and module._deferred_nonfinite is None


def test_checked_steps_have_one_combined_loss_transfer(tmp_path, monkeypatch):
    import sys

    import torch

    trainer, module, updates = _fit_case(tmp_path, cadence=4)
    calls, transfers = [], []
    original = module.loss_orchestrator.compute_standard_loss

    def compute(*args, **kwargs):
        calls.append(kwargs["sync_scalars"])
        return original(*args, **kwargs)

    monkeypatch.setattr(module.loss_orchestrator, "compute_standard_loss", compute)

    def instrument(name):
        method = getattr(torch.Tensor, name)

        def observed(tensor, *args, **kwargs):
            # Count actual tensor extractions in the loss path, excluding Lightning's
            # own logger and optimizer. tolist on the transferred CPU copy is local.
            caller = sys._getframe(1)
            if caller.f_globals["__name__"] in {
                "connectomics.training.losses.orchestrator",
                "connectomics.training.losses.balancing",
                "connectomics.training.lightning.model",
            }:
                transfers.append((len(calls) - 1, name, tensor.numel()))
            return method(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, observed)

    for method in ("cpu", "item", "tolist"):
        instrument(method)
    trainer.fit(module, _train_loader(8))
    assert len(updates) == 8
    assert calls == [False, False, False, True] * 2
    assert transfers == [(i, op, 5) for i in (3, 7) for op in ("cpu", "tolist")]


def test_deferred_fallbacks_only_flush_on_late_last_batch_or_epoch_end(tmp_path, monkeypatch):
    import torch

    _, module, _ = _fit_case(tmp_path, cadence=4)
    flag = torch.tensor(True)
    module._deferred_nonfinite = flag
    module.on_before_optimizer_step(None)
    assert module._deferred_nonfinite is flag
    monkeypatch.setattr(module, "_trainer_is_last_batch", lambda: True)
    with pytest.raises(ValueError, match="deferred"):
        module.on_before_optimizer_step(None)
    assert module._deferred_nonfinite is None
    module._deferred_nonfinite = flag
    with pytest.raises(ValueError, match="deferred"):
        module.on_train_epoch_end()
    assert module._deferred_nonfinite is None
