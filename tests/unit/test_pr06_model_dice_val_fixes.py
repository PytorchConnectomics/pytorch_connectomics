"""Unit tests for PR-06: RSUNet DS ordering/depth, CPU nnUNet, torchmetrics Dice, sigmoid val."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from connectomics.config.schema.model import ModelConfig
from connectomics.config.schema.root import Config
from connectomics.evaluation.context import EvaluationContext
from connectomics.evaluation.metric_execution import compute_binary_metrics
from connectomics.models.architectures import nnunet_models
from connectomics.models.architectures.rsunet import RSUNet, build_rsunet_iso
from connectomics.training.lightning.model import ConnectomicsModule


@pytest.mark.parametrize("depth", [3, 4, 5, 6])
def test_rsunet_deep_supervision_ordering_and_depth_scaling(depth: int):
    """RSUNet emits ds_1..ds_k finest-to-coarsest without channel mismatch for depth 3..6."""
    width = [4 * (i + 1) for i in range(depth + 1)]
    down_factors = [(1, 2, 2)] * depth
    model = RSUNet(
        in_channels=1,
        out_channels=2,
        width=width,
        down_factors=down_factors,
        norm="group",
        num_groups=4,
        deep_supervision=True,
    )

    expected_ds_count = min(4, depth)
    assert model.output_scales == 1 + expected_ds_count

    x = torch.randn(1, 1, 4, 64, 64, requires_grad=True)
    outputs = model(x)
    assert isinstance(outputs, dict)
    expected_keys = {"output", *(f"ds_{k}" for k in range(1, expected_ds_count + 1))}
    assert set(outputs.keys()) == expected_keys
    assert outputs["output"].shape == (1, 2, 4, 64, 64)

    for k in range(1, expected_ds_count + 1):
        expected_hw = 64 // (2**k)
        assert outputs[f"ds_{k}"].shape == (1, 2, 4, expected_hw, expected_hw)

    loss = torch.stack([v.square().mean() for v in outputs.values()]).sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    model_no_ds = RSUNet(
        in_channels=1,
        out_channels=2,
        width=width,
        down_factors=down_factors,
        norm="group",
        num_groups=4,
        deep_supervision=False,
    )
    assert model_no_ds.output_scales == 1
    out_single = model_no_ds(torch.randn(1, 1, 4, 64, 64))
    assert isinstance(out_single, torch.Tensor)
    assert out_single.shape == (1, 2, 4, 64, 64)


@pytest.mark.parametrize("prefix", ["", "model."])
def test_rsunet_loads_legacy_coarsest_first_ds_heads(prefix: str):
    """Checkpoints saved with the old coarsest-first ds_heads order load into the new order."""

    def _make() -> nn.Module:
        net = RSUNet(
            in_channels=1,
            out_channels=2,
            width=[4, 8, 12, 16],
            norm="group",
            num_groups=4,
            deep_supervision=True,
        )
        return nn.ModuleDict({"model": net}) if prefix else net

    torch.manual_seed(0)
    source = _make()
    current = source.state_dict()
    ds_prefix = f"{prefix}ds_heads."
    num_heads = 3
    legacy = {}
    for key, value in current.items():
        if key.startswith(ds_prefix):
            idx, rest = key[len(ds_prefix) :].split(".", 1)
            key = f"{ds_prefix}{num_heads - 1 - int(idx)}.{rest}"
        legacy[key] = value
    # Old order: ds_heads[0] reads the deepest level (width[3] = 16 channels).
    assert legacy[f"{ds_prefix}0.weight"].shape[1] == 16

    torch.manual_seed(1)
    target = _make()
    target.load_state_dict(legacy, strict=True)
    for key, value in target.state_dict().items():
        assert torch.equal(value, current[key]), key

    # Current-order checkpoints are loaded untouched.
    torch.manual_seed(2)
    target = _make()
    target.load_state_dict(current, strict=True)
    for key, value in target.state_dict().items():
        assert torch.equal(value, current[key]), key


def test_build_rsunet_iso_wires_depth_2d_and_activation_kwargs():
    """build_rsunet_iso forwards depth_2d, kernel_2d, act_init, and act_negative_slope."""
    model_cfg = OmegaConf.structured(ModelConfig)
    model_cfg.in_channels = 1
    model_cfg.out_channels = 2
    model_cfg.rsunet.width = [4, 8, 12]
    model_cfg.rsunet.norm = "group"
    model_cfg.rsunet.num_groups = 4
    model_cfg.rsunet.activation = "prelu"
    model_cfg.rsunet.act_init = 0.125
    model_cfg.rsunet.depth_2d = 1
    model_cfg.rsunet.kernel_2d = [1, 3, 3]

    model_prelu = build_rsunet_iso(SimpleNamespace(model=model_cfg))
    input_convs = [m for m in model_prelu.input_conv.modules() if isinstance(m, nn.Conv3d)]
    assert input_convs and all(m.kernel_size == (1, 3, 3) for m in input_convs)
    prelu_modules = [m for m in model_prelu.modules() if isinstance(m, nn.PReLU)]
    assert prelu_modules
    assert all(torch.allclose(m.weight.detach(), torch.tensor([0.125])) for m in prelu_modules)

    model_cfg.rsunet.activation = "leakyrelu"
    model_cfg.rsunet.act_negative_slope = 0.2
    model_lrelu = build_rsunet_iso(SimpleNamespace(model=model_cfg))
    lrelu_modules = [m for m in model_lrelu.modules() if isinstance(m, nn.LeakyReLU)]
    assert lrelu_modules
    assert all(m.negative_slope == pytest.approx(0.2) for m in lrelu_modules)


def test_build_nnunet_stays_device_neutral_on_cpu(tmp_path, monkeypatch):
    """build_nnunet leaves constructed network on CPU even if cfg requests cuda/auto."""
    ckpt_path = tmp_path / "model.pth"
    plans_path = tmp_path / "plans.json"
    dataset_path = tmp_path / "dataset.json"
    plans_path.write_text("{}", encoding="utf-8")
    dataset_path.write_text("{}", encoding="utf-8")

    class _SpyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv3d(1, 2, kernel_size=1)
            self.to_calls: list = []

        def to(self, *args, **kwargs):
            self.to_calls.append((args, kwargs))
            return super().to(*args, **kwargs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    ref_net = _SpyNet()
    torch.save(
        {
            "trainer_name": "DummyTrainer",
            "init_args": {"configuration": "3d_fullres"},
            "network_weights": ref_net.state_dict(),
            "deep_supervision": False,
        },
        ckpt_path,
    )

    built_nets: list[_SpyNet] = []

    class _DummyTrainer:
        @staticmethod
        def build_network_architecture(*args, **kwargs):
            net = _SpyNet()
            built_nets.append(net)
            return net

    class _DummyPlansManager:
        def __init__(self, _plans):
            pass

        def get_configuration(self, _name):
            return SimpleNamespace(
                configuration_name="3d_fullres",
                network_arch_class_name="SpyNet",
                network_arch_init_kwargs={},
                network_arch_init_kwargs_req_import={},
                patch_size=[16, 16, 16],
            )

        def get_label_manager(self, _dataset_json):
            return SimpleNamespace(num_segmentation_heads=2)

    monkeypatch.setattr(nnunet_models, "NNUNET_AVAILABLE", True)
    monkeypatch.setattr(nnunet_models, "nnunetv2", SimpleNamespace(__path__=[str(tmp_path)]))
    monkeypatch.setattr(nnunet_models, "load_json", lambda _p: {}, raising=False)
    monkeypatch.setattr(nnunet_models, "PlansManager", _DummyPlansManager, raising=False)
    monkeypatch.setattr(
        nnunet_models, "determine_num_input_channels", lambda *args: 1, raising=False
    )
    monkeypatch.setattr(
        nnunet_models,
        "recursive_find_python_class",
        lambda *args: _DummyTrainer,
        raising=False,
    )

    cfg = SimpleNamespace(
        model=SimpleNamespace(
            in_channels=1,
            nnunet=SimpleNamespace(
                checkpoint=str(ckpt_path),
                plans=str(plans_path),
                dataset=str(dataset_path),
                device="cuda",
                spatial_dims=3,
            ),
        )
    )
    wrapped = nnunet_models.build_nnunet(cfg)
    assert len(built_nets) == 1
    assert built_nets[0].to_calls == []
    assert all(p.device.type == "cpu" for p in wrapped.parameters())


class _KnownLogitModel(nn.Module):
    """Emits logit +0.2 where input > 0.5 and -0.2 otherwise (sigmoid: 0.55 vs 0.45)."""

    def __init__(self, out_channels: int = 1) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.where(x > 0.5, torch.full_like(x, 0.2), torch.full_like(x, -0.2))
        if self.out_channels > 1:
            logits = logits.repeat(1, self.out_channels, 1, 1, 1)
        return logits + self.dummy * 0.0


def test_binary_validation_metrics_apply_sigmoid_and_support_torchmetrics_18_dice():
    """Validation applies sigmoid before threshold and computes binary Dice on torchmetrics 1.8+."""
    cfg = Config()
    cfg.model.in_channels = 1
    cfg.model.out_channels = 1
    cfg.model.loss.losses = [{"function": "BCEWithLogitsLoss", "weight": 1.0}]
    cfg.evaluation.enabled = True
    cfg.evaluation.metrics = ["dice", "jaccard", "accuracy"]
    cfg.evaluation.prediction_threshold = 0.5

    module = ConnectomicsModule(cfg, model=_KnownLogitModel(out_channels=1))
    logged: dict[str, object] = {}

    def _record_log(name: str, value: object, **kwargs: object) -> None:
        logged[name] = value

    module.log = _record_log  # type: ignore[method-assign]
    module.on_validation_start()

    target = torch.zeros(1, 1, 4, 4, 4)
    target[:, :, :2, :, :] = 1.0
    batch = {"image": target.clone(), "label": target.clone()}

    loss = module.validation_step(batch, 0)
    assert torch.isfinite(loss)
    assert module.val_dice is not None
    assert module.val_jaccard is not None
    assert module.val_accuracy is not None

    # logit +0.2 -> sigmoid(0.2) = 0.5498 > 0.5 (positive), -0.2 -> 0.4502 <= 0.5 (negative)
    # Without sigmoid, raw 0.2 < 0.5 would classify all voxels as negative and yield Dice == 0.0!
    assert module.val_dice.compute().item() == pytest.approx(1.0, abs=1e-6)
    assert module.val_jaccard.compute().item() == pytest.approx(1.0, abs=1e-6)
    assert module.val_accuracy.compute().item() == pytest.approx(1.0, abs=1e-6)
    assert {"val_dice", "val_jaccard", "val_accuracy"} <= set(logged.keys())


def test_prepare_metric_predictions_and_multiclass_dice_metric():
    """_prepare_metric_predictions applies sigmoid and _create_metrics supports multiclass Dice."""
    logits = torch.tensor([[[[[0.2, -0.2]]]]])
    target = torch.tensor([[[[[1.0, 0.0]]]]])
    preds, targets = ConnectomicsModule._prepare_metric_predictions(
        logits, target, prediction_threshold=0.5
    )
    assert torch.equal(preds, torch.tensor([[[[1, 0]]]]))
    assert torch.equal(targets, torch.tensor([[[[1, 0]]]]))

    # Multiclass dice metric creation and computation on torchmetrics 1.8+
    cfg = Config()
    cfg.model.out_channels = 3
    cfg.model.loss.losses = [{"function": "CrossEntropyLoss", "weight": 1.0}]
    cfg.evaluation.enabled = True
    cfg.evaluation.metrics = ["dice"]
    module = ConnectomicsModule(cfg, model=_KnownLogitModel(out_channels=3))
    module._create_metrics("val_", ["dice"], num_classes=3, use_binary=False)
    assert module.val_dice is not None
    pred_mc = torch.tensor([[0, 1, 2, 1], [2, 0, 1, 2]])
    targ_mc = torch.tensor([[0, 1, 2, 2], [2, 0, 0, 2]])
    module.val_dice.update(pred_mc, targ_mc)
    # Per-class Dice: c0=4/5=0.8, c1=2/4=0.5, c2=6/7=0.8571428 -> macro=0.7190476
    assert module.val_dice.compute().item() == pytest.approx(
        (0.8 + 0.5 + 6.0 / 7.0) / 3.0, rel=1e-5
    )


def test_evaluation_compute_binary_metrics_dice_on_torchmetrics_18():
    """compute_binary_metrics scores logits and computes Dice cleanly on torchmetrics 1.8+."""
    cfg = Config()
    cfg.model.out_channels = 1
    cfg.model.loss.losses = [{"function": "BCEWithLogitsLoss", "weight": 1.0}]
    cfg.evaluation.enabled = True
    cfg.evaluation.metrics = ["dice", "jaccard", "accuracy"]
    cfg.evaluation.prediction_threshold = 0.5

    module = ConnectomicsModule(cfg, model=_KnownLogitModel(out_channels=1))
    module._create_metrics("test_", ["dice", "jaccard", "accuracy"], num_classes=2, use_binary=True)

    ctx = EvaluationContext(
        cfg=cfg,
        evaluation_cfg=cfg.evaluation,
        metrics={
            "dice": module.test_dice,
            "jaccard": module.test_jaccard,
            "accuracy": module.test_accuracy,
        },
        device=torch.device("cpu"),
    )
    target = torch.zeros((4, 4, 4), dtype=torch.float32)
    target[:2, :, :] = 1.0
    # Pass raw logits with out-of-[0,1] values (e.g. -0.2 and +0.2) to exercise sigmoid path
    logits = torch.where(target > 0.5, torch.full_like(target, 0.2), torch.full_like(target, -0.2))

    results: dict[str, float] = {}
    compute_binary_metrics(
        ctx,
        logits.numpy(),
        target.numpy(),
        volume_prefix="",
        metrics_dict=results,
        prediction_threshold=0.5,
    )
    assert results["dice"] == pytest.approx(1.0, abs=1e-6)
    assert results["jaccard"] == pytest.approx(1.0, abs=1e-6)
    assert results["accuracy"] == pytest.approx(1.0, abs=1e-6)
    assert module.test_dice is not None
    assert module.test_dice.compute().item() == pytest.approx(1.0, abs=1e-6)
