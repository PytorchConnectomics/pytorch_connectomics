"""Unit and integration tests for PR-07: training lifecycle on PyTorch Lightning 2.x."""

from __future__ import annotations

import multiprocessing
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset, TensorDataset

from connectomics.config import Config
from connectomics.data.datasets.base import PatchDataset
from connectomics.training.debugging import NaNDetectionHook
from connectomics.training.lightning.callbacks import (
    ResyncLRToSchedulerCallback,
    ValidationReseedingCallback,
)
from connectomics.training.lightning.runtime import (
    _timestamp_file,
    cleanup_run_directory,
    modify_checkpoint_state,
    setup_run_directory,
)
from connectomics.training.lightning.trainer import create_trainer


class _TinyLightningModule(pl.LightningModule):
    """Minimal Lightning 2.x module for real train -> checkpoint -> resume tests."""

    def __init__(self, *, val_loss_sequence: list[float] | None = None, base_lr: float = 0.1):
        super().__init__()
        self.layer = nn.Linear(4, 1)
        self.base_lr = base_lr
        self.val_loss_sequence = list(val_loss_sequence) if val_loss_sequence else []
        self.val_call_count = 0
        self.observed_lrs: list[float] = []
        self.observed_epochs_at_train_start: list[int] = []
        self.observed_steps_at_train_start: list[int] = []
        self.opt_step_before_first_batch: int | None = None

    def on_train_epoch_start(self) -> None:
        self.observed_epochs_at_train_start.append(int(self.current_epoch))
        self.observed_steps_at_train_start.append(int(self.global_step))
        opt = self.optimizers()
        if isinstance(opt, list):
            opt = opt[0]
        if self.opt_step_before_first_batch is None:
            param = next(self.parameters())
            state = opt.state.get(param, {})
            step_val = state.get("step", 0)
            self.opt_step_before_first_batch = (
                int(step_val.item()) if isinstance(step_val, torch.Tensor) else int(step_val)
            )
        self.observed_lrs.append(float(opt.param_groups[0]["lr"]))

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.layer(x), y)
        self.log("train_loss_total_epoch", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx: int) -> torch.Tensor:
        x, y = batch
        if self.val_loss_sequence:
            idx = min(self.val_call_count, len(self.val_loss_sequence) - 1)
            val_val = self.val_loss_sequence[idx]
            loss = torch.tensor(val_val, dtype=x.dtype, device=x.device)
        else:
            loss = torch.nn.functional.mse_loss(self.layer(x), y)
        self.log("val_loss_total", loss, on_step=False, on_epoch=True)
        return loss

    def on_validation_epoch_end(self) -> None:
        if not self.trainer.sanity_checking:
            self.val_call_count += 1

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.base_lr)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


def _make_tiny_loaders(n_samples: int = 8, batch_size: int = 4) -> tuple[DataLoader, DataLoader]:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n_samples, 4, generator=g)
    y = torch.randn(n_samples, 1, generator=g)
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size), DataLoader(ds, batch_size=batch_size)


def _train_base_checkpoint(tmp_path: Path) -> Path:
    train_dl, val_dl = _make_tiny_loaders()
    # Monotonically worsening val_loss: epoch 0 -> 1.0 (best), epoch 1 -> 2.0 (wait_count=1)
    model = _TinyLightningModule(val_loss_sequence=[1.0, 2.0], base_lr=0.1)
    es = EarlyStopping(
        monitor="val_loss_total",
        patience=3,
        mode="min",
        check_on_train_epoch_end=False,
    )
    mc = ModelCheckpoint(dirpath=str(tmp_path / "base_ckpt"), save_last=True)
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        callbacks=[es, mc],
    )
    trainer.fit(model, train_dl, val_dl)
    ckpt_path = tmp_path / "base_ckpt" / "last.ckpt"
    assert ckpt_path.exists()
    assert es.wait_count == 1
    assert es.best_score.item() == pytest.approx(1.0)
    return ckpt_path


def test_lightning2_resume_reset_epoch_optimizer_scheduler_early_stopping(tmp_path: Path):
    """Real Lightning 2.x 2-epoch train -> ckpt -> resume validates all 4 reset flags."""
    base_ckpt = _train_base_checkpoint(tmp_path)
    train_dl, val_dl = _make_tiny_loaders()

    # 1. --reset-epoch only: restarts at epoch=0, global_step=0, keeps optimizer step=4
    run1 = tmp_path / "reset_epoch"
    run1.mkdir()
    ckpt_epoch = modify_checkpoint_state(str(base_ckpt), run1, reset_epoch=True)
    m_epoch = _TinyLightningModule(val_loss_sequence=[1.5], base_lr=0.1)
    t_epoch = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        default_root_dir=str(run1),
    )
    t_epoch.fit(m_epoch, train_dl, val_dl, ckpt_path=ckpt_epoch)
    assert m_epoch.observed_epochs_at_train_start == [0]
    assert m_epoch.observed_steps_at_train_start == [0]
    assert m_epoch.opt_step_before_first_batch == 4  # Optimizer state preserved
    assert t_epoch.global_step == 2

    # 2. --reset-optimizer only: resumes epoch=2, global_step=4, fresh optimizer (step=0)
    run2 = tmp_path / "reset_opt"
    run2.mkdir()
    ckpt_opt = modify_checkpoint_state(str(base_ckpt), run2, reset_optimizer=True)
    m_opt = _TinyLightningModule(val_loss_sequence=[1.5], base_lr=0.1)
    t_opt = pl.Trainer(
        max_epochs=3,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        default_root_dir=str(run2),
    )
    t_opt.fit(m_opt, train_dl, val_dl, ckpt_path=ckpt_opt)
    assert m_opt.observed_epochs_at_train_start == [2]
    assert m_opt.observed_steps_at_train_start == [4]
    assert m_opt.opt_step_before_first_batch == 0  # Optimizer state reset cleanly
    assert t_opt.global_step == 6

    # 3. --reset-scheduler only: resumes epoch=2, fresh StepLR starts at base_lr=0.1 (not 0.025)
    run3 = tmp_path / "reset_sch"
    run3.mkdir()
    ckpt_sch = modify_checkpoint_state(str(base_ckpt), run3, reset_scheduler=True)
    m_sch = _TinyLightningModule(val_loss_sequence=[1.5], base_lr=0.1)
    t_sch = pl.Trainer(
        max_epochs=3,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        default_root_dir=str(run3),
    )
    t_sch.fit(m_sch, train_dl, val_dl, ckpt_path=ckpt_sch)
    assert m_sch.observed_epochs_at_train_start == [2]
    assert m_sch.observed_lrs[0] == pytest.approx(0.1, rel=1e-6)

    # 4. --reset-early-stopping: best_score reset to +inf, wait_count=0 -> 5.0 becomes new best
    run4 = tmp_path / "reset_es"
    run4.mkdir()
    ckpt_es = modify_checkpoint_state(str(base_ckpt), run4, reset_early_stopping=True)
    m_es = _TinyLightningModule(val_loss_sequence=[5.0], base_lr=0.1)
    es_resumed = EarlyStopping(
        monitor="val_loss_total",
        patience=3,
        mode="min",
        check_on_train_epoch_end=False,
    )
    t_es = pl.Trainer(
        max_epochs=3,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        default_root_dir=str(run4),
        callbacks=[es_resumed],
    )
    t_es.fit(m_es, train_dl, val_dl, ckpt_path=ckpt_es)
    assert es_resumed.wait_count == 0
    assert es_resumed.best_score.item() == pytest.approx(5.0)


def test_early_stopping_respects_multi_epoch_and_step_val_intervals(tmp_path: Path):
    """create_trainer uses check_on_train_epoch_end=False for val_* monitors."""
    # Case A: val_check_interval = 2 epochs, patience = 1, max_epochs = 4
    # Val runs at epoch 1 (val_loss=1.0 -> best) and epoch 3 (val_loss=2.0 -> wait=1 -> stop).
    # With old check_on_train_epoch_end=True, non-val epoch 2 would already burn patience=1!
    cfg_ep = Config()
    cfg_ep.system.num_gpus = 0
    cfg_ep.optimization.precision = "32-true"
    cfg_ep.optimization.max_epochs = 4
    cfg_ep.optimization.val_check_interval = 2
    cfg_ep.optimization.val_check_interval_unit = "epoch"
    cfg_ep.optimization.num_sanity_val_steps = 0
    cfg_ep.monitor.early_stopping.enabled = True
    cfg_ep.monitor.early_stopping.monitor = "val_loss_total"
    cfg_ep.monitor.early_stopping.patience = 1
    cfg_ep.monitor.early_stopping.mode = "min"
    cfg_ep.monitor.checkpoint.monitor = "val_loss_total"
    cfg_ep.monitor.logging.images.enabled = False

    trainer_ep = create_trainer(cfg_ep, run_dir=tmp_path / "ep_run", mode="train")
    es_cbs = [cb for cb in trainer_ep.callbacks if isinstance(cb, EarlyStopping)]
    assert len(es_cbs) == 1
    assert es_cbs[0]._check_on_train_epoch_end is False

    train_dl, val_dl = _make_tiny_loaders(n_samples=4, batch_size=4)
    model_ep = _TinyLightningModule(val_loss_sequence=[1.0, 2.0])
    trainer_ep.fit(model_ep, train_dl, val_dl)
    assert model_ep.val_call_count == 2  # Both epoch 1 and epoch 3 validations ran

    # Case B: val_check_interval_unit = "step", val_check_interval = 2 steps, patience = 1
    cfg_step = Config()
    cfg_step.system.num_gpus = 0
    cfg_step.optimization.precision = "32-true"
    cfg_step.optimization.max_steps = 6
    cfg_step.optimization.val_check_interval = 2
    cfg_step.optimization.val_check_interval_unit = "step"
    cfg_step.optimization.num_sanity_val_steps = 0
    cfg_step.monitor.early_stopping.enabled = True
    cfg_step.monitor.early_stopping.monitor = "val_loss_total"
    cfg_step.monitor.early_stopping.patience = 1
    cfg_step.monitor.early_stopping.mode = "min"
    cfg_step.monitor.checkpoint.monitor = "val_loss_total"
    cfg_step.monitor.logging.images.enabled = False

    trainer_step = create_trainer(cfg_step, run_dir=tmp_path / "step_run", mode="train")
    es_step_cbs = [cb for cb in trainer_step.callbacks if isinstance(cb, EarlyStopping)]
    assert len(es_step_cbs) == 1
    assert es_step_cbs[0]._check_on_train_epoch_end is False

    train_dl2, val_dl2 = _make_tiny_loaders(n_samples=24, batch_size=4)  # 6 steps in 1 epoch
    model_step = _TinyLightningModule(val_loss_sequence=[1.0, 2.0, 3.0])
    trainer_step.fit(model_step, train_dl2, val_dl2)
    # Stops right after 2nd val check (step 4) when wait_count reaches patience=1
    assert model_step.val_call_count == 2
    assert trainer_step.global_step == 4

    # Case C: train_* monitor still checks on train epoch end
    cfg_tr = Config()
    cfg_tr.system.num_gpus = 0
    cfg_tr.optimization.precision = "32-true"
    cfg_tr.monitor.early_stopping.enabled = True
    cfg_tr.monitor.early_stopping.monitor = "train_loss_total_epoch"
    cfg_tr.monitor.logging.images.enabled = False
    trainer_tr = create_trainer(cfg_tr, run_dir=tmp_path / "tr_run", mode="train")
    es_tr_cbs = [cb for cb in trainer_tr.callbacks if isinstance(cb, EarlyStopping)]
    assert es_tr_cbs[0]._check_on_train_epoch_end is True


class _RecordingDataset(PatchDataset):
    """Minimal PatchDataset recording set_epoch calls and sampled crop positions."""

    def __init__(self, *, mode: str = "val", random_sampling: bool | None = None):
        super().__init__(
            patch_size=(2, 2, 2),
            iter_num=4,
            mode=mode,
            random_sampling=random_sampling,
        )
        self.volume_sizes = [(8, 8, 8)]
        self.recorded_epochs: list[tuple[int, int]] = []

    def set_epoch(self, epoch: int, base_seed: int = 0) -> None:
        super().set_epoch(epoch, base_seed)
        self.recorded_epochs.append((int(epoch), int(base_seed)))

    def _crop_volumes(self, vol_idx: int, pos: tuple[int, ...]) -> dict:
        return {"image": np.asarray(pos, dtype=np.int64)}

    def _has_labels(self, vol_idx: int) -> bool:
        return False


def test_validation_reseeding_all_ranks_sanity_and_step_interval():
    """ValidationReseedingCallback reseeds all ranks, survives sanity checks, and handles steps."""
    # 1. Non-zero DDP rank MUST still reseed (only logging is gated on rank 0)
    ds_rank1 = _RecordingDataset(mode="val", random_sampling=True)
    dl_rank1 = DataLoader(ds_rank1, batch_size=1)
    cb = ValidationReseedingCallback(base_seed=123, log_all_ranks=False, verbose=False)

    trainer_sanity = SimpleNamespace(
        global_rank=1,
        current_epoch=0,
        global_step=0,
        sanity_checking=True,
        check_val_every_n_epoch=1,
        val_dataloaders=dl_rank1,
    )
    cb.on_validation_epoch_start(trainer_sanity, None)  # type: ignore[arg-type]

    # Real epoch 0 right after sanity check MUST NOT be skipped!
    trainer_ep0 = SimpleNamespace(
        global_rank=1,
        current_epoch=0,
        global_step=10,
        sanity_checking=False,
        check_val_every_n_epoch=1,
        val_dataloaders=dl_rank1,
    )
    cb.on_validation_epoch_start(trainer_ep0, None)  # type: ignore[arg-type]
    pos_ep0 = [tuple(ds_rank1[i]["image"].tolist()) for i in range(4)]

    trainer_ep1 = SimpleNamespace(
        global_rank=1,
        current_epoch=1,
        global_step=20,
        sanity_checking=False,
        check_val_every_n_epoch=1,
        val_dataloaders=dl_rank1,
    )
    cb.on_validation_epoch_start(trainer_ep1, None)  # type: ignore[arg-type]
    pos_ep1 = [tuple(ds_rank1[i]["image"].tolist()) for i in range(4)]

    assert ds_rank1.recorded_epochs == [(-1, 123), (0, 123), (1, 123)]
    assert pos_ep0 != pos_ep1  # val random_sampling=True produces distinct crops per epoch

    # 2. Step-based validation reseeds multiple times within epoch 0 using global_step
    ds_step = _RecordingDataset(mode="val", random_sampling=True)
    dl_step = DataLoader(ds_step, batch_size=1)
    cb_step = ValidationReseedingCallback(base_seed=7, step_interval=True, verbose=False)

    for step in (50, 100, 150):
        tr = SimpleNamespace(
            global_rank=0,
            current_epoch=0,
            global_step=step,
            sanity_checking=False,
            check_val_every_n_epoch=None,
            val_dataloaders=dl_step,
        )
        cb_step.on_validation_epoch_start(tr, None)  # type: ignore[arg-type]

    assert ds_step.recorded_epochs == [(50, 7), (100, 7), (150, 7)]


def test_setup_run_directory_torchrun_and_multinode_srun(tmp_path: Path, monkeypatch):
    """Global rank 0 creates run_dir under torchrun/srun; non-zero global ranks join it."""
    # Clear any ambient launcher env vars first
    for key in (
        "RANK",
        "LOCAL_RANK",
        "SLURM_PROCID",
        "SLURM_LOCALID",
        "SLURM_JOB_ID",
        "SLURM_STEP_ID",
        "OMPI_COMM_WORLD_RANK",
    ):
        monkeypatch.delenv(key, raising=False)

    # Simulated torchrun: RANK=0, LOCAL_RANK=0 creates run_dir (no 30s timeout!)
    output_base = tmp_path / "torchrun_out"
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    cfg0 = Config()
    run_dir_0 = setup_run_directory("train", cfg0, str(output_base))
    assert run_dir_0.exists()
    assert _timestamp_file(output_base).read_text().strip() == run_dir_0.name

    # Simulated torchrun worker: RANK=1, LOCAL_RANK=1 joins the exact same run_dir
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    cfg1 = Config()
    run_dir_1 = setup_run_directory("train", cfg1, str(output_base))
    assert run_dir_1 == run_dir_0
    assert cfg1.save_path == cfg0.save_path

    # cleanup_run_directory on rank 1 must NOT delete .latest_timestamp
    cleanup_run_directory(output_base)
    assert _timestamp_file(output_base).exists()

    # cleanup_run_directory on rank 0 cleans up .latest_timestamp
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    cleanup_run_directory(output_base)
    assert not _timestamp_file(output_base).exists()

    # Simulated multi-node srun: node 1 local rank 0 has SLURM_PROCID=1, SLURM_LOCALID=0
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    srun_base = tmp_path / "srun_out"
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_LOCALID", "0")
    cfg_n0 = Config()
    srun_dir_0 = setup_run_directory("train", cfg_n0, str(srun_base))

    monkeypatch.setenv("SLURM_PROCID", "1")
    monkeypatch.setenv("SLURM_LOCALID", "0")
    cfg_n1 = Config()
    srun_dir_1 = setup_run_directory("train", cfg_n1, str(srun_base))
    assert srun_dir_1 == srun_dir_0

    # sbatch + plain python: Lightning's launcher sets only LOCAL_RANK on the children,
    # which all inherit the batch step's SLURM_PROCID=0. They must still join rank 0.
    sbatch_base = tmp_path / "sbatch_out"
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_PROCID", "0")
    sbatch_dir_0 = setup_run_directory("train", Config(), str(sbatch_base))
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert setup_run_directory("train", Config(), str(sbatch_base)) == sbatch_dir_0
    assert len([p for p in sbatch_base.iterdir() if p.is_dir()]) == 1


def test_stale_timestamp_file_from_killed_run_is_not_read(tmp_path: Path, monkeypatch):
    """A handoff file left by another Slurm job must not be accepted by a non-zero rank."""
    import connectomics.training.lightning.runtime as runtime_mod

    for key in ("RANK", "LOCAL_RANK", "SLURM_PROCID", "SLURM_STEP_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    setup_run_directory("train", Config(), str(tmp_path))  # job 1, never cleaned up

    monkeypatch.setenv("SLURM_JOB_ID", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    clock = iter(range(0, 1000, 20))
    monkeypatch.setattr("time.monotonic", lambda: float(next(clock)))
    monkeypatch.setattr("time.sleep", lambda _s: None)
    with pytest.raises(RuntimeError, match="timed out"):
        runtime_mod.setup_run_directory("train", Config(), str(tmp_path))


def test_nan_detection_hook_raises_runtime_error_instead_of_pdb():
    """NaNDetectionHook(debug_on_nan=True) fails fast with RuntimeError and never enters pdb."""
    hook = NaNDetectionHook("test_layer", debug_on_nan=True)
    layer = nn.Identity()
    bad_tensor = torch.tensor([1.0, float("nan")])
    with pytest.raises(RuntimeError, match="NaN detected in layer 'test_layer'"):
        hook(layer, (bad_tensor,), bad_tensor)


class _EpochRecordingDataset(Dataset):
    """Each sample is the reseed epoch visible to the worker that fetched it."""

    def __init__(self) -> None:
        self.epoch = multiprocessing.Value("q", -99, lock=False)

    def set_epoch(self, epoch: int, base_seed: int = 0) -> None:
        self.epoch.value = int(epoch)

    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor([float(self.epoch.value)])


class _TinyModule(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(1, 1)
        self.val_seen: list[int] = []

    def training_step(self, batch, batch_idx):
        return self.layer(batch).sum()

    def validation_step(self, batch, batch_idx):
        self.val_seen.append(int(batch.item()))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


class _LateReseeding(ValidationReseedingCallback):
    """Pre-fix behaviour: reseed only in on_validation_epoch_start (made slow on purpose)."""

    def _arm(self, trainer, seed_epoch):
        return None

    def on_validation_epoch_start(self, trainer, pl_module):
        time.sleep(1.0)
        super().on_validation_epoch_start(trainer, pl_module)


@pytest.mark.parametrize(
    "callback_cls, expect_stale",
    [(ValidationReseedingCallback, False), (_LateReseeding, True)],
)
def test_validation_seed_is_armed_before_workers_prefetch(tmp_path, callback_cls, expect_stale):
    """Lightning builds the val iterator (workers start prefetching) before
    on_validation_epoch_start fires.

    The late control proves the fixture observes that ordering; with the real callback
    every sample of validation pass ``e`` must see reseed epoch ``e``.
    """
    module = _TinyModule()
    trainer = pl.Trainer(
        default_root_dir=str(tmp_path),
        max_epochs=3,
        num_sanity_val_steps=0,
        limit_train_batches=2,
        callbacks=[callback_cls(base_seed=1, log_fingerprint=False, verbose=False)],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
    )
    trainer.fit(
        module,
        train_dataloaders=DataLoader(torch.zeros(4, 1), batch_size=1),
        val_dataloaders=DataLoader(
            _EpochRecordingDataset(), batch_size=1, num_workers=2, persistent_workers=True
        ),
    )
    expected = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert (module.val_seen != expected) is expect_stale, module.val_seen


class _WarmupModule(_TinyModule):
    """SGD with a per-epoch warmup (factor 0.1 at scheduler epoch 0, then 1.0)."""

    def __init__(self) -> None:
        super().__init__()
        self.lrs_at_epoch_start: list[float] = []

    def on_train_epoch_start(self) -> None:
        self.lrs_at_epoch_start.append(self.trainer.optimizers[0].param_groups[0]["lr"])

    def configure_optimizers(self):
        opt = torch.optim.SGD(self.parameters(), lr=1.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.1 if e == 0 else 1.0)
        return {"optimizer": opt, "lr_scheduler": sched}


@pytest.mark.parametrize("resync, first_lr", [(True, 0.1), (False, 1.0)])
def test_reset_scheduler_resume_restarts_warmup(tmp_path, resync, first_lr):
    """--reset-scheduler must restart at the warmup LR; the control shows it otherwise does not."""
    kwargs = {
        "accelerator": "cpu",
        "logger": False,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "num_sanity_val_steps": 0,
        "limit_train_batches": 1,
    }
    loader = DataLoader(torch.zeros(2, 1), batch_size=1)
    base = pl.Trainer(max_epochs=2, default_root_dir=str(tmp_path), **kwargs)
    first = _WarmupModule()
    base.fit(first, train_dataloaders=loader)
    assert first.lrs_at_epoch_start == pytest.approx([0.1, 1.0])
    ckpt = tmp_path / "base.ckpt"
    base.save_checkpoint(ckpt)

    resumed_ckpt = modify_checkpoint_state(str(ckpt), tmp_path, reset_scheduler=True)
    resumed = _WarmupModule()
    trainer = pl.Trainer(
        max_epochs=3,
        default_root_dir=str(tmp_path),
        callbacks=[ResyncLRToSchedulerCallback()] if resync else [],
        **kwargs,
    )
    trainer.fit(resumed, train_dataloaders=loader, ckpt_path=resumed_ckpt)
    assert resumed.lrs_at_epoch_start == pytest.approx([first_lr])
