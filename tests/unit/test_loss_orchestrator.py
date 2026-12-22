from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from connectomics.models.losses import LossMetadata, create_loss
from connectomics.models.losses.losses import (
    PerChannelBCEWithLogitsLoss,
    ScnpLoss,
    WeightedBCEWithLogitsLoss,
    WeightedMSELoss,
)
from connectomics.training.losses import LossOrchestrator, match_target_to_output


def _cfg(losses=None, *, heads=None, primary_head=None):
    loss = SimpleNamespace(
        deep_supervision_clamp_min=-20.0,
        deep_supervision_clamp_max=20.0,
        deep_supervision_weights=None,
        losses=losses,
    )
    model = SimpleNamespace(loss=loss, heads=heads or {}, primary_head=primary_head)
    data = SimpleNamespace(
        label_transform=SimpleNamespace(
            targets=[],
            stack_outputs=True,
        )
    )
    return SimpleNamespace(model=model, data=data)


class WeightAwareSpyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self._connectomics_loss_metadata = LossMetadata(
            name="WeightAwareSpyLoss",
            call_kind="pred_target",
            target_kind="dense",
            spatial_weight_arg="weight",
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor = None):
        self.calls.append(
            {
                "pred_shape": tuple(pred.shape),
                "target_shape": tuple(target.shape),
                "weight": None if weight is None else weight.detach().clone(),
                "target": target.detach().clone(),
            }
        )
        loss = (pred - target).abs()
        if weight is not None:
            loss = loss * weight
        return loss.mean()


class NoWeightSpyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.call_count = 0

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        self.call_count += 1
        return (pred - target).abs().mean()


class GtSegSpyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self._connectomics_loss_metadata = LossMetadata(
            name="GtSegSpyLoss",
            call_kind="pred_target",
            target_kind="dense",
            gt_seg_arg="gt_seg",
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        gt_seg: torch.Tensor = None,
    ):
        self.calls.append(
            {
                "gt_seg": gt_seg,
                "pred_shape": tuple(pred.shape),
                "target_shape": tuple(target.shape),
            }
        )
        return (pred - target).abs().mean()


class _CrossEntropySpyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.target_shapes = []
        self.targets = []

    def forward(self, input: torch.Tensor, target: torch.Tensor):
        self.target_shapes.append(tuple(target.shape))
        self.targets.append(target.detach().clone())
        # Keep a differentiable scalar tied to the input.
        return input.mean() * 0.0


CrossEntropyLossWrapperSpy = type("CrossEntropyLossWrapper", (_CrossEntropySpyBase,), {})


class MaskPredOnlySpyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, pred: torch.Tensor, mask: torch.Tensor = None):
        self.calls.append(
            {
                "pred_shape": tuple(pred.shape),
                "mask_shape": None if mask is None else tuple(mask.shape),
                "mask": None if mask is None else mask.detach().clone(),
            }
        )
        loss = pred.abs()
        if mask is not None:
            loss = loss * mask
        return loss.mean()


class MaskPredPredSpyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, pred1: torch.Tensor, pred2: torch.Tensor, mask: torch.Tensor = None):
        self.calls.append(
            {
                "pred1_shape": tuple(pred1.shape),
                "pred2_shape": tuple(pred2.shape),
                "mask_shape": None if mask is None else tuple(mask.shape),
                "mask": None if mask is None else mask.detach().clone(),
            }
        )
        loss = (pred1 - pred2).abs()
        if mask is not None:
            loss = loss * mask
        return loss.mean()


def _expected_pos_weight(target: torch.Tensor) -> torch.Tensor:
    valid = torch.ones_like(target, dtype=torch.bool)
    pos = (target > 0) & valid
    neg = (target <= 0) & valid
    pos_count = int(torch.count_nonzero(pos).item())
    neg_count = int(torch.count_nonzero(neg).item())

    out = torch.ones_like(target)
    if pos_count == 0 or neg_count == 0:
        return out

    valid_count = float(pos_count + neg_count)
    bg_weight = valid_count / (2.0 * float(neg_count))
    fg_weight = valid_count / (2.0 * float(pos_count))
    out.fill_(bg_weight)
    out[target > 0] = fg_weight
    return out


def test_create_loss_attaches_metadata_for_supervised_and_regularization_losses():
    weighted_bce = create_loss("WeightedBCEWithLogitsLoss")
    weighted_mse = create_loss("WeightedMSELoss")
    soft_cldice = create_loss("SoftClDiceLoss")
    binary_reg = create_loss("BinaryRegularization")

    weighted_bce_meta = weighted_bce._connectomics_loss_metadata
    weighted_meta = weighted_mse._connectomics_loss_metadata
    soft_cldice_meta = soft_cldice._connectomics_loss_metadata
    reg_meta = binary_reg._connectomics_loss_metadata

    assert weighted_bce_meta.name == "WeightedBCEWithLogitsLoss"
    assert weighted_bce_meta.call_kind == "pred_target"
    assert weighted_bce_meta.spatial_weight_arg == "weight"

    assert weighted_meta.name == "WeightedMSELoss"
    assert weighted_meta.call_kind == "pred_target"
    assert weighted_meta.spatial_weight_arg == "weight"

    assert soft_cldice_meta.name == "SoftClDiceLoss"
    assert soft_cldice_meta.call_kind == "pred_target"
    assert soft_cldice_meta.spatial_weight_arg == "weight"

    assert reg_meta.name == "BinaryRegularization"
    assert reg_meta.call_kind == "pred_only"
    assert reg_meta.spatial_weight_arg == "mask"


def test_weighted_bce_accepts_pos_weight_constructor_kwarg():
    loss_fn = create_loss("WeightedBCEWithLogitsLoss", pos_weight=10.0)
    assert isinstance(loss_fn, WeightedBCEWithLogitsLoss)
    assert loss_fn.pos_weight is not None
    assert torch.isclose(loss_fn.pos_weight[0], torch.tensor(10.0))


def test_weighted_bce_rejects_unknown_loss_kwargs():
    with pytest.raises(TypeError, match="Unexpected argument\\(s\\) for WeightedBCEWithLogitsLoss"):
        create_loss("WeightedBCEWithLogitsLoss", unknown_kwarg=True)


def test_soft_cldice_with_sigmoid_runs_through_orchestrator():
    loss_fn = create_loss("SoftClDiceLoss", mode="binary", num_iters=1, sigmoid=True)
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "weight": 1.0,
                },
            ]
        ),
        loss_functions=nn.ModuleList([loss_fn]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.randn(1, 1, 4, 8, 8, requires_grad=True)
    labels = (torch.rand(1, 1, 4, 8, 8) > 0.5).float()

    total_loss, loss_dict = orchestrator.compute_standard_loss(outputs, labels, stage="train")
    total_loss.backward()

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    assert outputs.grad is not None
    assert torch.all(torch.isfinite(outputs.grad))


def test_loss_orchestrator_requires_explicit_losses():
    with pytest.raises(ValueError, match="model\\.loss\\.losses is required"):
        LossOrchestrator(
            cfg=_cfg(),
            loss_functions=nn.ModuleList([NoWeightSpyLoss()]),
            loss_weights=[1.0],
            enable_nan_detection=False,
            debug_on_nan=False,
        )


def test_standard_loss_uses_pos_weight_only_for_weight_aware_losses():
    weighted_loss = WeightAwareSpyLoss()
    no_weight_loss = NoWeightSpyLoss()
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {"pred_slice": "0:1", "target_slice": "0:1", "weight": 1.0},
                {"pred_slice": "0:1", "target_slice": "0:1", "weight": 1.0},
            ]
        ),
        loss_functions=nn.ModuleList([weighted_loss, no_weight_loss]),
        loss_weights=[1.0, 1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 2, 2, 2)
    labels = torch.tensor([[[[[-1.0, 0.0], [1.0, 2.0]], [[-0.5, 0.2], [0.0, 3.0]]]]])

    total_loss, loss_dict = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    assert no_weight_loss.call_count == 1
    assert len(weighted_loss.calls) == 1
    received_weight = weighted_loss.calls[0]["weight"]
    assert received_weight is not None
    assert torch.equal(received_weight, _expected_pos_weight(labels))


def test_orchestrator_passes_gt_seg_when_metadata_declares_it():
    spy_loss = GtSegSpyLoss()
    orchestrator = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([spy_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 2, 2, 2)
    labels = torch.ones_like(outputs)
    gt_seg = torch.ones(1, 2, 2, 2, dtype=torch.int64)

    total_loss, loss_dict = orchestrator.compute_standard_loss(
        outputs,
        labels,
        stage="train",
        gt_seg=gt_seg,
    )

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    assert len(spy_loss.calls) == 1
    assert spy_loss.calls[0]["gt_seg"] is gt_seg


def test_orchestrator_does_not_pass_gt_seg_in_deep_supervision():
    spy_loss = GtSegSpyLoss()
    orchestrator = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0, "apply_deep_supervision": True}]),
        loss_functions=nn.ModuleList([spy_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = {
        "output": torch.zeros(1, 1, 2, 2, 2),
        "ds_1": torch.zeros(1, 1, 2, 2, 2),
    }
    labels = torch.ones(1, 1, 2, 2, 2)
    gt_seg = torch.ones(1, 2, 2, 2, dtype=torch.int64)

    total_loss, loss_dict = orchestrator.compute_deep_supervision_loss(
        outputs,
        labels,
        stage="train",
        gt_seg=gt_seg,
    )

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    assert len(spy_loss.calls) == 2
    assert all(call["gt_seg"] is None for call in spy_loss.calls)


def test_pred_target_defaults_to_all_channels_when_slices_omitted():
    weighted_loss = WeightAwareSpyLoss()
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "weight": 1.0,
                },
            ]
        ),
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 2, 2, 2, 2)
    labels = torch.randn(1, 2, 2, 2, 2)

    total_loss, loss_dict = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    assert len(weighted_loss.calls) == 1
    assert weighted_loss.calls[0]["pred_shape"] == tuple(outputs.shape)
    assert weighted_loss.calls[0]["target_shape"] == tuple(labels.shape)


def test_standard_loss_supports_negative_channel_slice_bounds():
    head_loss = WeightAwareSpyLoss()
    aux_loss = WeightAwareSpyLoss()
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "pred_slice": "0:-1",
                    "target_slice": "0:-1",
                    "weight": 1.0,
                },
                {
                    "pred_slice": "-1:",
                    "target_slice": "-1:",
                    "weight": 1.0,
                },
            ]
        ),
        loss_functions=nn.ModuleList([head_loss, aux_loss]),
        loss_weights=[1.0, 1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 6, 2, 2, 2)
    labels = torch.randn(1, 6, 2, 2, 2)
    total_loss, loss_dict = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    assert head_loss.calls[0]["pred_shape"] == (1, 5, 2, 2, 2)
    assert head_loss.calls[0]["target_shape"] == (1, 5, 2, 2, 2)
    assert aux_loss.calls[0]["pred_shape"] == (1, 1, 2, 2, 2)
    assert aux_loss.calls[0]["target_shape"] == (1, 1, 2, 2, 2)


def test_standard_loss_supports_affinity_mode_deepem():
    weighted_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "weight": 1.0,
            },
        ]
    )
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["1-0-0", "0-1-0", "0-0-1"],
                "affinity_mode": "deepem",
            },
        }
    ]
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 3, 5, 5, 5)
    labels = torch.randn(1, 3, 5, 5, 5)
    target_mask = torch.ones_like(labels, dtype=torch.bool)
    target_mask[:, 0, 0, :, :] = False
    target_mask[:, 1, :, 0, :] = False
    target_mask[:, 2, :, :, 0] = False

    total_loss, loss_dict = orchestrator.compute_standard_loss(
        outputs, labels, stage="train", target_mask=target_mask
    )

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    # The explicit target mask is passed through as the spatial loss weight.
    assert weighted_loss.calls[0]["pred_shape"] == (1, 3, 5, 5, 5)
    assert weighted_loss.calls[0]["target_shape"] == (1, 3, 5, 5, 5)
    weight = weighted_loss.calls[0]["weight"]
    assert weight is not None
    # Channel 0 (offset 1-0-0): valid region is z >= 1, so first z-slice is masked
    assert weight[0, 0, 0, :, :].sum() == 0  # z=0 masked for channel 0
    assert weight[0, 0, 1, :, :].sum() > 0  # z=1 valid for channel 0
    # Channel 1 (offset 0-1-0): valid region is y >= 1
    assert weight[0, 1, :, 0, :].sum() == 0  # y=0 masked for channel 1
    assert weight[0, 1, :, 1, :].sum() > 0  # y=1 valid for channel 1
    # Channel 2 (offset 0-0-1): valid region is x >= 1
    assert weight[0, 2, :, :, 0].sum() == 0  # x=0 masked for channel 2
    assert weight[0, 2, :, :, 1].sum() > 0  # x=1 valid for channel 2


def test_standard_loss_supports_affinity_mode_banis():
    weighted_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "weight": 1.0,
            },
        ]
    )
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["1-0-0", "0-1-0", "0-0-1"],
                "affinity_mode": "banis",
            },
        }
    ]
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 3, 5, 5, 5)
    labels = torch.randn(1, 3, 5, 5, 5)
    target_mask = torch.ones_like(labels, dtype=torch.bool)
    target_mask[:, 0, -1, :, :] = False
    target_mask[:, 1, :, -1, :] = False
    target_mask[:, 2, :, :, -1] = False

    total_loss, loss_dict = orchestrator.compute_standard_loss(
        outputs, labels, stage="train", target_mask=target_mask
    )

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    weight = weighted_loss.calls[0]["weight"]
    assert weight is not None
    # BANIS/source-index mode masks the trailing side for positive offsets.
    assert weight[0, 0, -1, :, :].sum() == 0
    assert weight[0, 0, -2, :, :].sum() > 0
    assert weight[0, 1, :, -1, :].sum() == 0
    assert weight[0, 1, :, -2, :].sum() > 0
    assert weight[0, 2, :, :, -1].sum() == 0
    assert weight[0, 2, :, :, -2].sum() > 0


def test_affinity_loss_requires_explicit_target_mask():
    cfg = _cfg(
        losses=[
            {
                "weight": 1.0,
            },
        ]
    )
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["0-0-1"],
                "affinity_mode": "banis",
            },
        }
    ]
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([WeightAwareSpyLoss()]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 1, 1, 5)
    labels = torch.zeros_like(outputs)

    with pytest.raises(ValueError, match="Affinity loss requires an explicit label_mask"):
        orchestrator.compute_standard_loss(outputs, labels, stage="train")


def test_banis_affinity_loss_skips_via_explicit_target_mask():
    weighted_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "weight": 1.0,
            },
        ]
    )
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["0-0-1"],
                "affinity_mode": "banis",
            },
        }
    ]
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 1, 1, 5)
    # Targets are now bool-valued (no -1 sentinel); the validity mask is
    # passed explicitly via ``target_mask`` (mirrors the dataloader's
    # ``label_mask`` key emitted alongside ``label`` for affinity tasks).
    labels = torch.tensor([[[[[1.0, 0.0, 0.0, 0.0, 0.0]]]]])
    target_mask = torch.tensor([[[[[True, False, False, True, False]]]]])

    total_loss, _ = orchestrator.compute_standard_loss(
        outputs, labels, stage="train", target_mask=target_mask
    )

    assert torch.isfinite(total_loss)
    received = weighted_loss.calls[0]
    assert torch.equal(
        received["weight"],
        torch.tensor([[[[[1.0, 0.0, 0.0, 1.0, 0.0]]]]]),
    )
    assert torch.equal(
        received["target"],
        torch.tensor([[[[[1.0, 0.0, 0.0, 0.0, 0.0]]]]]),
    )


def test_banis_affinity_explicit_target_mask_does_not_apply_extra_border_crop():
    weighted_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "weight": 1.0,
            },
        ]
    )
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["0-0-2"],
                "affinity_mode": "banis",
            },
        }
    ]
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 1, 1, 4)
    labels = torch.ones_like(outputs)
    target_mask = torch.ones_like(outputs, dtype=torch.bool)

    total_loss, _ = orchestrator.compute_standard_loss(
        outputs, labels, stage="train", target_mask=target_mask
    )

    assert torch.isfinite(total_loss)
    received = weighted_loss.calls[0]
    assert torch.equal(received["weight"], torch.ones_like(outputs))


def test_affinity_target_mask_applies_to_deep_supervision_scales():
    weighted_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "weight": 1.0,
                "apply_deep_supervision": True,
            },
        ]
    )
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["0-0-1"],
                "affinity_mode": "banis",
            },
        }
    ]
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = {
        "output": torch.zeros(1, 1, 1, 1, 4),
        "ds_1": torch.zeros(1, 1, 1, 1, 2),
    }
    labels = torch.zeros(1, 1, 1, 1, 4)
    target_mask = torch.tensor([[[[[True, True, False, False]]]]])

    total_loss, _ = orchestrator.compute_deep_supervision_loss(
        outputs, labels, stage="train", target_mask=target_mask
    )

    assert torch.isfinite(total_loss)
    assert len(weighted_loss.calls) == 2
    assert torch.equal(
        weighted_loss.calls[0]["weight"],
        torch.tensor([[[[[1.0, 1.0, 0.0, 0.0]]]]]),
    )
    assert torch.equal(
        weighted_loss.calls[1]["weight"],
        torch.tensor([[[[[1.0, 0.0]]]]]),
    )


def test_mixed_stack_affinity_term_requires_and_applies_full_stack_target_mask():
    weighted_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "weight": 1.0,
            },
        ]
    )
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["0-0-1"],
                "affinity_mode": "banis",
            },
        },
        {"name": "binary"},
    ]
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 2, 1, 1, 4)
    labels = torch.zeros_like(outputs)

    with pytest.raises(ValueError, match="Affinity loss requires an explicit label_mask"):
        orchestrator.compute_standard_loss(outputs, labels, stage="train")

    target_mask = torch.ones_like(outputs, dtype=torch.bool)
    target_mask[:, 0, :, :, -1] = False
    total_loss, _ = orchestrator.compute_standard_loss(
        outputs, labels, stage="train", target_mask=target_mask
    )

    assert torch.isfinite(total_loss)
    assert torch.equal(
        weighted_loss.calls[0]["weight"],
        torch.tensor(
            [
                [
                    [[[1.0, 1.0, 1.0, 0.0]]],
                    [[[1.0, 1.0, 1.0, 1.0]]],
                ]
            ]
        ),
    )


def test_standard_loss_supports_batched_affinity_mode_with_weighted_bce():
    cfg = _cfg(
        losses=[
            {
                "weight": 1.0,
            },
        ]
    )
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["1-0-0", "0-1-0", "0-0-1"],
                "affinity_mode": "deepem",
            },
        }
    ]
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([WeightedBCEWithLogitsLoss(reduction="mean")]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(4, 3, 5, 5, 5)
    labels = torch.zeros(4, 3, 5, 5, 5)
    target_mask = torch.ones_like(labels, dtype=torch.bool)

    total_loss, loss_dict = orchestrator.compute_standard_loss(
        outputs, labels, stage="train", target_mask=target_mask
    )

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    assert torch.isclose(total_loss, torch.log(torch.tensor(2.0)))


def test_standard_loss_rejects_invalid_runtime_negative_channel_slice():
    weighted_loss = WeightAwareSpyLoss()
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "pred_slice": "0:-2",
                    "target_slice": "0:-2",
                    "weight": 1.0,
                },
            ]
        ),
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 2, 2, 2, 2)
    labels = torch.zeros(1, 2, 2, 2, 2)

    with pytest.raises(ValueError, match="Invalid channel slice"):
        orchestrator.compute_standard_loss(outputs, labels, stage="train")


def test_standard_loss_supports_constant_pos_weight_from_config():
    weighted_loss = WeightAwareSpyLoss()
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "pred_slice": "0:1",
                    "target_slice": "0:1",
                    "weight": 1.0,
                    "pos_weight": 3.5,
                },
            ]
        ),
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 1, 2, 3)
    labels = torch.tensor([[[[[-1.0, -1.0, -1.0], [0.0, 1.0, 2.0]]]]])
    orchestrator.compute_standard_loss(outputs, labels, stage="train")

    received_weight = weighted_loss.calls[0]["weight"]
    expected = torch.ones_like(labels)
    expected[labels > 0] = 3.5
    assert torch.equal(received_weight, expected)


def test_weighted_bce_defaults_to_unweighted_pos_weight_when_omitted():
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "pred_slice": "0:1",
                    "target_slice": "0:1",
                    "weight": 1.0,
                },
            ]
        ),
        loss_functions=nn.ModuleList([WeightedBCEWithLogitsLoss(reduction="mean")]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.tensor([[[[[0.0, 0.0], [0.0, 0.0]]]]])
    labels = torch.tensor([[[[[0.0, 1.0], [0.0, 1.0]]]]])
    total_loss, _ = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    # With pos_weight defaulting to 1, this matches standard BCE mean.
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        outputs, labels, reduction="mean"
    )
    assert torch.isclose(total_loss, expected)


def test_weighted_bce_supports_constant_pos_weight_from_config():
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "pred_slice": "0:1",
                    "target_slice": "0:1",
                    "weight": 1.0,
                    "pos_weight": 3.5,
                },
            ]
        ),
        loss_functions=nn.ModuleList([WeightedBCEWithLogitsLoss(reduction="mean")]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.tensor([[[[[0.0, 0.0], [0.0, 0.0]]]]])
    labels = torch.tensor([[[[[0.0, 1.0], [0.0, 1.0]]]]])
    total_loss, _ = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        outputs,
        labels,
        pos_weight=torch.tensor([3.5]),
        reduction="mean",
    )
    assert torch.isclose(total_loss, expected)


def test_weighted_bce_supports_auto_pos_weight_from_batch_with_mask():
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "pred_slice": "0:1",
                    "target_slice": "0:1",
                    "weight": 1.0,
                    "pos_weight": "auto",
                },
            ]
        ),
        loss_functions=nn.ModuleList([WeightedBCEWithLogitsLoss(reduction="mean")]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 1, 1, 4)
    labels = torch.tensor([[[[[0.0, 0.0, 0.0, 1.0]]]]])
    mask = torch.tensor([[[[[1.0, 1.0, 0.0, 1.0]]]]])  # valid: neg=2, pos=1 => auto=2.0
    total_loss, _ = orchestrator.compute_standard_loss(outputs, labels, stage="train", mask=mask)

    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        outputs,
        labels,
        pos_weight=torch.tensor([2.0]),
        reduction="none",
    )
    expected = expected[mask > 0].mean()
    assert torch.isclose(total_loss, expected)


def test_weighted_bce_auto_pos_weight_is_capped_at_ten():
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "pred_slice": "0:1",
                    "target_slice": "0:1",
                    "weight": 1.0,
                    "pos_weight": "auto",
                },
            ]
        ),
        loss_functions=nn.ModuleList([WeightedBCEWithLogitsLoss(reduction="mean")]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 1, 1, 32)
    labels = torch.zeros(1, 1, 1, 1, 32)
    labels[..., -1] = 1.0  # 31 negatives, 1 positive -> uncapped auto would be 31.0
    total_loss, _ = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        outputs,
        labels,
        pos_weight=torch.tensor([10.0]),
        reduction="mean",
    )
    assert torch.isclose(total_loss, expected)


def test_standard_loss_supports_auto_pos_weight_and_respects_mask():
    weighted_loss = WeightAwareSpyLoss()
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "pred_slice": "0:1",
                    "target_slice": "0:1",
                    "weight": 1.0,
                    "pos_weight": "auto",
                },
            ]
        ),
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 1, 2, 3)
    labels = torch.tensor([[[[[-1.0, -1.0, -1.0], [0.0, 1.0, 2.0]]]]])
    mask = torch.tensor([[[[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]]]])
    orchestrator.compute_standard_loss(outputs, labels, stage="train", mask=mask)

    # Valid voxels by mask: negatives=3 (<=0), positives=1.
    # Auto weights are normalized so mean(weight | valid)=1.
    received_weight = weighted_loss.calls[0]["weight"]
    expected = torch.tensor([[[[[2.0 / 3.0, 2.0 / 3.0, 0.0], [2.0 / 3.0, 2.0, 0.0]]]]])
    assert torch.allclose(received_weight, expected)

    valid = mask > 0
    assert torch.isclose(received_weight[valid].mean(), torch.tensor(1.0))


def test_standard_loss_auto_pos_weight_caps_max_weight_at_ten():
    weighted_loss = WeightAwareSpyLoss()
    orchestrator = LossOrchestrator(
        cfg=_cfg(
            losses=[
                {
                    "pred_slice": "0:1",
                    "target_slice": "0:1",
                    "weight": 1.0,
                    "pos_weight": "auto",
                },
            ]
        ),
        loss_functions=nn.ModuleList([weighted_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.zeros(1, 1, 1, 1, 32)
    labels = torch.zeros(1, 1, 1, 1, 32)
    labels[..., -1] = 1.0  # 31 negatives, 1 positive -> uncapped fg_weight would be 16.0

    orchestrator.compute_standard_loss(outputs, labels, stage="train")
    received_weight = weighted_loss.calls[0]["weight"]

    assert received_weight is not None
    assert torch.isclose(received_weight.max(), torch.tensor(10.0))
    assert torch.isclose(received_weight[..., -1], torch.tensor([[[[10.0]]]]))


def test_invalid_pos_weight_raises_value_error():
    with pytest.raises(ValueError, match="pos_weight must be a positive number or 'auto'"):
        LossOrchestrator(
            cfg=_cfg(
                losses=[
                    {
                        "pred_slice": "0:1",
                        "target_slice": "0:1",
                        "weight": 1.0,
                        "pos_weight": "invalid",
                    },
                ]
            ),
            loss_functions=nn.ModuleList([WeightAwareSpyLoss()]),
            loss_weights=[1.0],
            enable_nan_detection=False,
            debug_on_nan=False,
        )


def test_weighted_mse_mean_uses_only_positive_weight_voxels():
    loss_fn = WeightedMSELoss(reduction="mean", tanh=False)
    pred = torch.tensor([[[[[0.0, 0.0]]]]])
    target = torch.tensor([[[[[1.0, 3.0]]]]])
    weight = torch.tensor([[[[[2.0, 0.0]]]]])
    loss = loss_fn(pred, target, weight=weight)
    # Weighted errors = [2*(1^2), 0*(3^2)] = [2, 0]; mean over valid weights only -> 2.
    assert torch.isclose(loss, torch.tensor(2.0))


def test_weighted_mse_returns_zero_when_no_valid_weights():
    loss_fn = WeightedMSELoss(reduction="mean", tanh=False)
    pred = torch.tensor([[[[[0.0, 0.0]]]]])
    target = torch.tensor([[[[[1.0, 3.0]]]]])
    weight = torch.zeros_like(target)
    loss = loss_fn(pred, target, weight=weight)
    assert torch.isclose(loss, torch.tensor(0.0))


def test_weighted_bce_mean_uses_only_positive_weight_voxels():
    loss_fn = WeightedBCEWithLogitsLoss(reduction="mean")
    pred = torch.tensor([[[[[0.0, 0.0]]]]])
    target = torch.tensor([[[[[1.0, 0.0]]]]])
    weight = torch.tensor([[[[[2.0, 0.0]]]]])

    loss = loss_fn(pred, target, weight=weight)

    expected = 2.0 * torch.log(torch.tensor(2.0))
    assert torch.isclose(loss, expected)


def test_weighted_bce_returns_zero_when_no_valid_weights():
    loss_fn = WeightedBCEWithLogitsLoss(reduction="mean")
    pred = torch.tensor([[[[[0.0, 0.0]]]]])
    target = torch.tensor([[[[[1.0, 0.0]]]]])
    weight = torch.zeros_like(target)

    loss = loss_fn(pred, target, weight=weight)

    assert torch.isclose(loss, torch.tensor(0.0))


def test_weighted_bce_mean_supports_broadcast_batchless_weight_mask():
    loss_fn = WeightedBCEWithLogitsLoss(reduction="mean")
    pred = torch.zeros(4, 1, 1, 1, 2)
    target = torch.tensor([[[[[1.0, 0.0]]]]]).expand_as(pred)
    weight = torch.tensor([[[[[2.0, 0.0]]]]])

    loss = loss_fn(pred, target, weight=weight)

    expected = 2.0 * torch.log(torch.tensor(2.0))
    assert torch.isclose(loss, expected)


def test_multitask_single_scale_routes_class_index_and_dense_targets():
    ce_loss = CrossEntropyLossWrapperSpy()
    reg_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "pred_slice": "0:3",
                "target_slice": "0:1",
                "target_kind": "class_index",
                "weight": 1.0,
            },
            {
                "pred_slice": "3:4",
                "target_slice": "1:2",
                "weight": 1.0,
            },
        ]
    )
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([ce_loss, reg_loss]),
        loss_weights=[1.0, 1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.randn(1, 4, 4, 4, 4)
    class_labels = torch.randint(0, 3, (1, 1, 4, 4, 4)).float()
    dense_labels = torch.randn(1, 1, 4, 4, 4)
    labels = torch.cat([class_labels, dense_labels], dim=1)

    total_loss, loss_dict = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    assert torch.isfinite(total_loss)
    assert "train_loss_term_0_weighted" in loss_dict
    assert "train_loss_term_1_weighted" in loss_dict
    assert ce_loss.target_shapes == [(1, 1, 4, 4, 4)]
    assert len(reg_loss.calls) == 1
    assert reg_loss.calls[0]["weight"] is not None


def test_multitask_named_heads_route_pred_target_terms():
    affinity_loss = WeightAwareSpyLoss()
    sdt_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "pred_head": "affinity",
                "target_slice": "0:9",
                "weight": 1.0,
            },
            {
                "pred_head": "sdt",
                "target_slice": "9:10",
                "weight": 1.0,
            },
        ],
        heads={
            "affinity": SimpleNamespace(out_channels=9, num_blocks=1),
            "sdt": SimpleNamespace(out_channels=1, num_blocks=0),
        },
        primary_head="affinity",
    )
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([affinity_loss, sdt_loss]),
        loss_weights=[1.0, 1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = {
        "output": {
            "affinity": torch.randn(1, 9, 4, 4, 4),
            "sdt": torch.randn(1, 1, 4, 4, 4),
        }
    }
    labels = torch.randn(1, 10, 4, 4, 4)

    total_loss, loss_dict = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    assert torch.isfinite(total_loss)
    assert "train_loss_total" in loss_dict
    assert affinity_loss.calls[0]["pred_shape"] == (1, 9, 4, 4, 4)
    assert affinity_loss.calls[0]["target_shape"] == (1, 9, 4, 4, 4)
    assert sdt_loss.calls[0]["pred_shape"] == (1, 1, 4, 4, 4)
    assert sdt_loss.calls[0]["target_shape"] == (1, 1, 4, 4, 4)


def test_multitask_named_heads_default_to_primary_head_when_pred_head_omitted():
    primary_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "target_slice": "9:10",
                "weight": 1.0,
            },
        ],
        heads={
            "affinity": SimpleNamespace(out_channels=9, num_blocks=1),
            "sdt": SimpleNamespace(out_channels=1, num_blocks=0),
        },
        primary_head="sdt",
    )
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([primary_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = {
        "output": {
            "affinity": torch.randn(1, 9, 4, 4, 4),
            "sdt": torch.randn(1, 1, 4, 4, 4),
        }
    }
    labels = torch.randn(1, 10, 4, 4, 4)

    total_loss, _ = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    assert torch.isfinite(total_loss)
    assert primary_loss.calls[0]["pred_shape"] == (1, 1, 4, 4, 4)
    assert primary_loss.calls[0]["target_shape"] == (1, 1, 4, 4, 4)


def test_multitask_named_heads_default_target_slice_from_head_config():
    sdt_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "pred_head": "sdt",
                "weight": 1.0,
            },
        ],
        heads={
            "affinity": SimpleNamespace(out_channels=9, num_blocks=1, target_slice="0:9"),
            "sdt": SimpleNamespace(out_channels=1, num_blocks=0, target_slice="9:10"),
        },
        primary_head="affinity",
    )
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([sdt_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = {
        "output": {
            "affinity": torch.randn(1, 9, 4, 4, 4),
            "sdt": torch.randn(1, 1, 4, 4, 4),
        }
    }
    labels = torch.randn(1, 10, 4, 4, 4)

    total_loss, _ = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    assert torch.isfinite(total_loss)
    assert sdt_loss.calls[0]["pred_shape"] == (1, 1, 4, 4, 4)
    assert sdt_loss.calls[0]["target_shape"] == (1, 1, 4, 4, 4)


def test_multitask_named_heads_support_pred_pred_across_heads():
    pred_pred_loss = MaskPredPredSpyLoss()
    pred_pred_loss._connectomics_loss_metadata = LossMetadata(
        name="MaskPredPredSpy",
        call_kind="pred_pred",
        target_kind="none",
        spatial_weight_arg="mask",
    )
    cfg = _cfg(
        losses=[
            {
                "pred_head": "affinity",
                "pred_slice": "0:1",
                "pred2_head": "sdt",
                "pred2_slice": "0:1",
                "mask_slice": "0:1",
                "weight": 1.0,
            },
        ],
        heads={
            "affinity": SimpleNamespace(out_channels=1, num_blocks=1),
            "sdt": SimpleNamespace(out_channels=1, num_blocks=0),
        },
        primary_head="affinity",
    )
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([pred_pred_loss]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = {
        "output": {
            "affinity": torch.randn(1, 1, 4, 4, 4),
            "sdt": torch.randn(1, 1, 4, 4, 4),
        }
    }
    labels = torch.rand(1, 1, 4, 4, 4)

    total_loss, _ = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    assert torch.isfinite(total_loss)
    assert len(pred_pred_loss.calls) == 1
    assert pred_pred_loss.calls[0]["pred1_shape"] == (1, 1, 4, 4, 4)
    assert pred_pred_loss.calls[0]["pred2_shape"] == (1, 1, 4, 4, 4)
    assert pred_pred_loss.calls[0]["mask_shape"] == (1, 1, 4, 4, 4)


def test_multitask_named_heads_require_pred_head_or_primary_head():
    weight_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "target_slice": "0:1",
                "weight": 1.0,
            },
        ],
        heads={
            "affinity": SimpleNamespace(out_channels=1, num_blocks=1),
            "sdt": SimpleNamespace(out_channels=1, num_blocks=0),
        },
    )

    with pytest.raises(ValueError, match="must define pred_head or model.primary_head"):
        LossOrchestrator(
            cfg=cfg,
            loss_functions=nn.ModuleList([weight_loss]),
            loss_weights=[1.0],
            enable_nan_detection=False,
            debug_on_nan=False,
        )


def test_deep_supervision_multitask_resizes_targets_per_task_and_applies_pos_weight():
    ce_loss = CrossEntropyLossWrapperSpy()
    reg_loss = WeightAwareSpyLoss()
    cfg = _cfg(
        losses=[
            {
                "pred_slice": "0:3",
                "target_slice": "0:1",
                "target_kind": "class_index",
                "weight": 1.0,
            },
            {
                "pred_slice": "3:4",
                "target_slice": "1:2",
                "weight": 1.0,
            },
        ]
    )
    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([ce_loss, reg_loss]),
        loss_weights=[1.0, 1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    main_output = torch.randn(1, 4, 6, 6, 6)
    ds_output = torch.randn(1, 4, 3, 3, 3)
    outputs = {"output": main_output, "ds_1": ds_output}

    class_labels = torch.randint(0, 3, (1, 1, 6, 6, 6)).float()
    dense_labels = torch.randn(1, 1, 6, 6, 6)
    labels = torch.cat([class_labels, dense_labels], dim=1)

    total_loss, loss_dict = orchestrator.compute_deep_supervision_loss(
        outputs, labels, stage="train"
    )

    assert torch.isfinite(total_loss)
    assert "train_loss_scale_0" in loss_dict
    assert "train_loss_scale_1" in loss_dict

    # CE target routing should stay 1-channel at both scales.
    assert ce_loss.target_shapes == [(1, 1, 6, 6, 6), (1, 1, 3, 3, 3)]

    # Coarse-scale class labels must be nearest-resized (remain integer-valued).
    coarse_ce_target = ce_loss.targets[1]
    assert torch.allclose(coarse_ce_target, coarse_ce_target.round())

    # Regression task should receive foreground weighting on both scales (regression labels >0).
    assert len(reg_loss.calls) == 2
    assert reg_loss.calls[0]["target_shape"] == (1, 1, 6, 6, 6)
    assert reg_loss.calls[1]["target_shape"] == (1, 1, 3, 3, 3)
    assert reg_loss.calls[0]["weight"] is not None
    assert reg_loss.calls[1]["weight"] is not None


def test_explicit_loss_terms_support_pred_only_pred_pred_and_mask_dispatch():
    pred_only_loss = MaskPredOnlySpyLoss()
    pred_only_loss._connectomics_loss_metadata = LossMetadata(
        name="MaskPredOnlySpy",
        call_kind="pred_only",
        target_kind="none",
        spatial_weight_arg="mask",
    )

    pred_pred_loss = MaskPredPredSpyLoss()
    pred_pred_loss._connectomics_loss_metadata = LossMetadata(
        name="MaskPredPredSpy",
        call_kind="pred_pred",
        target_kind="none",
        spatial_weight_arg="mask",
    )

    cfg = _cfg(
        losses=[
            {
                "pred_slice": "0:1",
                "mask_slice": "0:1",
                "weight": 0.25,
            },
            {
                "pred_slice": "1:2",
                "pred2_slice": "2:3",
                "mask_slice": "1:2",
                "weight": 0.5,
            },
        ]
    )

    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([pred_only_loss, pred_pred_loss]),
        loss_weights=[0.25, 0.5],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = torch.randn(1, 3, 4, 4, 4)
    labels = torch.rand(1, 2, 4, 4, 4)

    total_loss, loss_dict = orchestrator.compute_standard_loss(outputs, labels, stage="train")

    assert torch.isfinite(total_loss)
    assert len(pred_only_loss.calls) == 1
    assert len(pred_pred_loss.calls) == 1
    assert pred_only_loss.calls[0]["mask_shape"] == (1, 1, 4, 4, 4)
    assert pred_pred_loss.calls[0]["mask_shape"] == (1, 1, 4, 4, 4)
    assert "train_loss_term_0_raw" in loss_dict
    assert "train_loss_term_1_raw" in loss_dict


def test_explicit_loss_terms_deep_supervision_resizes_masks_and_respects_main_only_terms():
    pred_only_loss = MaskPredOnlySpyLoss()
    pred_only_loss._connectomics_loss_metadata = LossMetadata(
        name="MaskPredOnlySpy",
        call_kind="pred_only",
        target_kind="none",
        spatial_weight_arg="mask",
    )

    pred_pred_loss = MaskPredPredSpyLoss()
    pred_pred_loss._connectomics_loss_metadata = LossMetadata(
        name="MaskPredPredSpy",
        call_kind="pred_pred",
        target_kind="none",
        spatial_weight_arg="mask",
    )

    cfg = _cfg(
        losses=[
            {
                "pred_slice": "0:1",
                "mask_slice": "0:1",
                "apply_deep_supervision": False,
                "weight": 1.0,
            },
            {
                "pred_slice": "1:2",
                "pred2_slice": "2:3",
                "mask_slice": "1:2",
                "weight": 1.0,
            },
        ]
    )

    orchestrator = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([pred_only_loss, pred_pred_loss]),
        loss_weights=[1.0, 1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    outputs = {
        "output": torch.randn(1, 3, 6, 6, 6),
        "ds_1": torch.randn(1, 3, 3, 3, 3),
    }
    labels = torch.rand(1, 2, 6, 6, 6)

    total_loss, loss_dict = orchestrator.compute_deep_supervision_loss(
        outputs, labels, stage="train"
    )

    assert torch.isfinite(total_loss)
    assert len(pred_only_loss.calls) == 1  # main scale only
    assert len(pred_pred_loss.calls) == 2  # main + ds_1
    assert pred_pred_loss.calls[0]["mask_shape"] == (1, 1, 6, 6, 6)
    assert pred_pred_loss.calls[1]["mask_shape"] == (1, 1, 3, 3, 3)
    assert "train_loss_scale_0_term_0_raw" in loss_dict
    assert "train_loss_scale_1_term_1_raw" in loss_dict


def test_per_channel_bce_skips_orchestrator_pos_weight_and_matches_direct():
    class _SpyPerChannelBCE(PerChannelBCEWithLogitsLoss):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._connectomics_loss_metadata = LossMetadata(
                name="PerChannelBCEWithLogitsLoss",
                call_kind="pred_target",
                target_kind="dense",
                spatial_weight_arg="weight",
            )
            self.received_weights = []

        def forward(self, input, target, weight=None):
            self.received_weights.append(weight)
            return super().forward(input, target, weight=weight)

    torch.manual_seed(0)
    # Deliberately imbalanced channels so any global pos_weight would change the loss.
    pred = torch.randn(2, 3, 4, 4, 4)
    labels = torch.zeros(2, 3, 4, 4, 4)
    labels[:, 0, :1] = 1.0  # ~25% pos
    labels[:, 1, :3] = 1.0  # ~75% pos
    labels[:, 2, 0, 0, 0] = 1.0  # sparse pos

    # Case 1: No mask -> weight passed to PerChannelBCEWithLogitsLoss must be None.
    spy = _SpyPerChannelBCE(auto_pos_weight=True, max_pos_weight=10.0)
    orch = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([spy]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    p1 = pred.clone().requires_grad_(True)
    p2 = pred.clone().requires_grad_(True)
    loss_orch, loss_dict = orch.compute_standard_loss(p1, labels, stage="train")
    loss_direct = PerChannelBCEWithLogitsLoss(auto_pos_weight=True, max_pos_weight=10.0)(
        p2, labels, weight=None
    )
    assert spy.received_weights[-1] is None
    assert torch.allclose(loss_orch, loss_direct, atol=1e-6)
    assert pytest.approx(loss_dict["train_loss_total"], abs=1e-6) == loss_direct.item()
    loss_orch.backward()
    loss_direct.backward()
    assert torch.allclose(p1.grad, p2.grad, atol=1e-6)

    # Case 2: With affinity target_mask -> passes bool mask directly and matches float mask.
    target_mask = torch.ones_like(labels, dtype=torch.bool)
    target_mask[:, 0, 0] = False
    target_mask[:, 1, :, 0] = False
    target_mask[:, 2, :, :, 0] = False
    p3 = pred.clone().requires_grad_(True)
    p4 = pred.clone().requires_grad_(True)
    loss_orch_m, _ = orch.compute_standard_loss(p3, labels, stage="train", target_mask=target_mask)
    target_zeroed = torch.where(target_mask, labels, labels.new_zeros(()))
    loss_direct_m = PerChannelBCEWithLogitsLoss(auto_pos_weight=True, max_pos_weight=10.0)(
        p4, target_zeroed, weight=target_mask.float()
    )
    assert spy.received_weights[-1] is not None
    assert spy.received_weights[-1].dtype == torch.bool
    assert torch.allclose(loss_orch_m, loss_direct_m, atol=1e-6)
    loss_orch_m.backward()
    loss_direct_m.backward()
    assert torch.allclose(p3.grad, p4.grad, atol=1e-6)


def test_scnp_loss_does_not_double_reweight_in_orchestrator():
    torch.manual_seed(7)
    pred = torch.randn(2, 3, 5, 5, 5)
    labels = torch.zeros(2, 3, 5, 5, 5)
    labels[:, 0, 1:3, 1:3, 1:3] = 1.0
    labels[:, 1, :4] = 1.0
    labels[:, 2, 0, 0, 0] = 1.0
    target_mask = torch.ones_like(labels, dtype=torch.bool)
    target_mask[:, :, -1, :, :] = False

    scnp_orch = create_loss("ScnpLoss", neighborhood_size=3, auto_pos_weight=True)
    orch = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([scnp_orch]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    p1 = pred.clone().requires_grad_(True)
    p2 = pred.clone().requires_grad_(True)
    loss_orch, _ = orch.compute_standard_loss(p1, labels, stage="train", target_mask=target_mask)
    target_zeroed = torch.where(target_mask, labels, labels.new_zeros(()))
    loss_direct = ScnpLoss(neighborhood_size=3, auto_pos_weight=True)(
        p2, target_zeroed, weight=target_mask.float()
    )
    assert torch.allclose(loss_orch, loss_direct, atol=1e-6)
    loss_orch.backward()
    loss_direct.backward()
    assert torch.allclose(p1.grad, p2.grad, atol=1e-6)


@pytest.mark.parametrize("loss_name", ["PerChannelBCEWithLogitsLoss", "ScnpLoss"])
@pytest.mark.parametrize("bad_pos_weight", ["auto", 3.5])
def test_self_balancing_bce_rejects_term_level_pos_weight(loss_name, bad_pos_weight):
    loss_fn = create_loss(loss_name)
    with pytest.raises(ValueError, match="class balancing internally"):
        LossOrchestrator(
            cfg=_cfg(losses=[{"weight": 1.0, "pos_weight": bad_pos_weight}]),
            loss_functions=nn.ModuleList([loss_fn]),
            loss_weights=[1.0],
            enable_nan_detection=False,
            debug_on_nan=False,
        )


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("case", ["full", "batch", "empty_channel", "empty"])
def test_per_channel_bce_bool_weight_matches_float_weight(reduction, case):
    torch.manual_seed(11)
    x = torch.randn(2, 3, 3, 4, 4)
    y = (torch.rand_like(x) > 0.35).float()
    mask = torch.rand_like(x) > 0.25
    if case == "batch":
        mask = mask[:1]
    elif case == "empty_channel":
        mask[:, 1] = False
    elif case == "empty":
        mask.zero_()

    a = x.clone().requires_grad_(True)
    b = x.clone().requires_grad_(True)
    loss_fn = PerChannelBCEWithLogitsLoss(auto_pos_weight=True, reduction=reduction)
    out_float = loss_fn(a, y, weight=mask.float())
    out_bool = loss_fn(b, y, weight=mask)
    assert torch.allclose(out_bool, out_float, atol=1e-6)
    out_float.sum().backward()
    out_bool.sum().backward()
    assert torch.allclose(b.grad, a.grad, atol=1e-6)


def test_match_target_to_output_clamps_unit_and_signed_ranges():
    unit = torch.tensor([[[[[0.0, 1.0, 0.0, 1.0]]]]])
    signed = torch.tensor([[[[[-1.0, 1.0, -1.0, 1.0]]]]])
    out_like = torch.zeros(1, 1, 1, 1, 2)
    r_unit = match_target_to_output(unit, out_like)
    r_signed = match_target_to_output(signed, out_like)
    assert r_unit.min() >= 0.0 and r_unit.max() <= 1.0
    assert r_signed.min() >= -1.0 and r_signed.max() <= 1.0


def test_masked_multiclass_ce_and_dice_ce_preserve_class_index_targets():
    """Regression for PR #22 P0 #1: batch mask must never expand [B,1,...] class-index targets."""
    logits_ce_u = torch.zeros(1, 3, 1, 1, 3, requires_grad=True)
    logits_ce_m = torch.zeros(1, 3, 1, 1, 3, requires_grad=True)
    labels = torch.tensor([[[[[0, 1, 2]]]]], dtype=torch.long)
    all_valid = torch.ones(1, 1, 1, 1, 3, dtype=torch.float32)

    ce_loss = create_loss("CrossEntropyLoss")
    orch_ce = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0, "target_kind": "class_index"}]),
        loss_functions=nn.ModuleList([ce_loss]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    loss_u, _ = orch_ce.compute_standard_loss(logits_ce_u, labels, stage="train")
    loss_m, _ = orch_ce.compute_standard_loss(logits_ce_m, labels, stage="train", mask=all_valid)
    assert torch.isclose(loss_m, loss_u, atol=1e-6)
    assert torch.isclose(loss_m, torch.log(torch.tensor(3.0)), atol=1e-5)
    loss_u.backward()
    loss_m.backward()
    assert logits_ce_m.grad is not None and logits_ce_u.grad is not None
    assert logits_ce_m.grad.abs().sum() > 0.0
    assert torch.allclose(logits_ce_m.grad, logits_ce_u.grad, atol=1e-6)

    # Partial mask ignores masked voxels via ignore_index
    partial = torch.tensor([[[[[1.0, 1.0, 0.0]]]]], dtype=torch.float32)
    logits_p = torch.zeros(1, 3, 1, 1, 3, requires_grad=True)
    loss_p, _ = orch_ce.compute_standard_loss(logits_p, labels, stage="train", mask=partial)
    loss_p.backward()
    assert logits_p.grad is not None
    assert torch.all(logits_p.grad[:, :, 0, 0, 2] == 0.0)
    assert logits_p.grad[:, :, 0, 0, :2].abs().sum() > 0.0

    # DiceCELoss(to_onehot_y=True) must not raise AssertionError under an all-valid batch mask
    dice_ce = create_loss("DiceCELoss", to_onehot_y=True, softmax=True)
    orch_dc = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0, "target_kind": "class_index"}]),
        loss_functions=nn.ModuleList([dice_ce]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    ld_u = torch.randn(1, 3, 2, 4, 4, requires_grad=True)
    ld_m = ld_u.detach().clone().requires_grad_(True)
    lbl_3d = torch.randint(0, 3, (1, 1, 2, 4, 4), dtype=torch.long)
    mask_3d = torch.ones(1, 1, 2, 4, 4, dtype=torch.float32)
    out_u, _ = orch_dc.compute_standard_loss(ld_u, lbl_3d, stage="train")
    out_m, _ = orch_dc.compute_standard_loss(ld_m, lbl_3d, stage="train", mask=mask_3d)
    assert torch.isclose(out_m, out_u, atol=1e-6)
    out_u.backward()
    out_m.backward()
    assert torch.allclose(ld_m.grad, ld_u.grad, atol=1e-6)


@pytest.mark.parametrize("loss_name", ["PerChannelBCEWithLogitsLoss", "ScnpLoss"])
def test_self_balancing_bce_and_scnp_support_singleton_channel_batch_mask(loss_name):
    """Regression for PR #22 P0 #2: [B,1,D,H,W] Lightning batch masks must broadcast cleanly."""
    torch.manual_seed(5)
    loss_fn = create_loss(loss_name)
    orch = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([loss_fn]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    logits = torch.randn(2, 6, 4, 6, 6, requires_grad=True)
    target = (torch.rand(2, 6, 4, 6, 6) > 0.4).float()
    batch_mask = torch.ones(2, 1, 4, 6, 6, dtype=torch.float32)
    batch_mask[:, :, 0] = 0.0

    loss, _ = orch.compute_standard_loss(logits, target, stage="train", mask=batch_mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    # Invalid masked slab must receive exact zero gradient (including SCNP neighborhood pooling)
    assert torch.all(logits.grad[:, :, 0] == 0.0)


def test_orchestrator_fp16_ds_promotion_float64_large_and_val_nan():
    """Regressions for PR #24 P1 #5: fp16 promotion, finite float64 > 1e38, and val NaN checks."""

    class _ConstLoss(nn.Module):
        def __init__(self, val: float, dtype: torch.dtype):
            super().__init__()
            self.val = val
            self.dtype = dtype

        def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return pred.mean().to(self.dtype) * 0.0 + torch.tensor(self.val, dtype=self.dtype)

    # Two finite fp16 deep-supervision scale losses of 49984 with weights [1.0, 0.5]
    # must accumulate in float32 to 74976 without overflowing fp16 max (65504).
    cfg_fp16 = _cfg(losses=[{"weight": 1.0}])
    cfg_fp16.model.loss.deep_supervision_weights = [1.0, 0.5]
    orch_fp16 = LossOrchestrator(
        cfg=cfg_fp16,
        loss_functions=nn.ModuleList([_ConstLoss(49984.0, torch.float16)]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    outputs_fp16 = {
        "output": torch.zeros(1, 1, 4, 4, 4, dtype=torch.float16, requires_grad=True),
        "ds_1": torch.zeros(1, 1, 2, 2, 2, dtype=torch.float16, requires_grad=True),
    }
    labels_fp16 = torch.zeros(1, 1, 4, 4, 4, dtype=torch.float16)
    ds_total, ds_dict = orch_fp16.compute_deep_supervision_loss(
        outputs_fp16, labels_fp16, stage="train"
    )
    assert ds_total.dtype == torch.float32
    assert torch.isclose(ds_total, torch.tensor(74976.0, dtype=torch.float32), atol=1.0)
    assert ds_dict["train_loss_total"] == pytest.approx(74976.0, abs=1.0)

    # Finite float64 loss of 1e40 (> float32 max) must NOT be misclassified as inf.
    orch_f64 = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([_ConstLoss(1e40, torch.float64)]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    p64 = torch.zeros(1, 1, 2, 2, 2, dtype=torch.float64, requires_grad=True)
    loss_f64, dict_f64 = orch_f64.compute_standard_loss(p64, torch.zeros_like(p64), stage="train")
    assert loss_f64.dtype == torch.float64 and torch.isfinite(loss_f64)
    assert dict_f64["train_loss_total"] == pytest.approx(1e40, rel=1e-6)

    # Genuine float32 overflow on weighted loss and NaN during validation must both raise.
    orch_ovf = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1e10}]),
        loss_functions=nn.ModuleList([_ConstLoss(1e30, torch.float32)]),
        loss_weights=[1e10],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    p32 = torch.zeros(1, 1, 2, 2, 2, dtype=torch.float32, requires_grad=True)
    with pytest.raises(ValueError, match="NaN/Inf"):
        orch_ovf.compute_standard_loss(p32, torch.zeros_like(p32), stage="train")

    orch_val_nan = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([_ConstLoss(float("nan"), torch.float32)]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    with pytest.raises(ValueError, match="NaN/Inf"):
        orch_val_nan.compute_standard_loss(p32, torch.zeros_like(p32), stage="val")


def test_masked_dice_ce_and_plain_bce_match_valid_only_reference():
    """Regression for PR #24 P0 #3: exact masked DiceCE and plain BCEWithLogitsLoss."""
    # DiceCELoss(softmax=True, to_onehot_y=True) with mask [1, 0, 0]
    dice_ce = create_loss("DiceCELoss", softmax=True, to_onehot_y=True)
    orch_dc = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0, "target_kind": "class_index"}]),
        loss_functions=nn.ModuleList([dice_ce]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    logits_full = torch.zeros(1, 3, 1, 1, 3, requires_grad=True)
    target_full = torch.tensor([[[[[1, 0, 0]]]]], dtype=torch.long)
    mask_100 = torch.tensor([[[[[1.0, 0.0, 0.0]]]]], dtype=torch.float32)

    logits_ref = torch.zeros(1, 3, 1, 1, 1, requires_grad=True)
    target_ref = torch.tensor([[[[[1]]]]], dtype=torch.long)
    ref_loss = dice_ce(logits_ref, target_ref)
    ref_loss.backward()

    masked_loss, _ = orch_dc.compute_standard_loss(
        logits_full, target_full, stage="train", mask=mask_100
    )
    assert torch.isclose(masked_loss, ref_loss, atol=1e-5)
    masked_loss.backward()
    assert logits_full.grad is not None and logits_ref.grad is not None
    assert torch.allclose(logits_full.grad[:, :, :, :, :1], logits_ref.grad, atol=1e-5)
    assert torch.all(logits_full.grad[:, :, :, :, 1:] == 0.0)

    # Fully masked DiceCE returns differentiable zero
    logits_zero = torch.zeros(1, 3, 1, 1, 3, requires_grad=True)
    all_invalid = torch.zeros_like(mask_100)
    zero_loss, _ = orch_dc.compute_standard_loss(
        logits_zero, target_full, stage="train", mask=all_invalid
    )
    assert float(zero_loss.item()) == 0.0
    zero_loss.backward()
    assert logits_zero.grad is not None and torch.all(logits_zero.grad == 0.0)

    # Plain nn.BCEWithLogitsLoss must normalize by valid voxels only (not full patch)
    orch_bce = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([nn.BCEWithLogitsLoss()]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    bce_logits = torch.zeros(1, 1, 1, 1, 3, requires_grad=True)
    bce_target = torch.tensor([[[[[1.0, 0.0, 0.0]]]]], dtype=torch.float32)
    bce_loss, _ = orch_bce.compute_standard_loss(
        bce_logits, bce_target, stage="train", mask=mask_100
    )
    assert torch.isclose(bce_loss, torch.log(torch.tensor(2.0)), atol=1e-6)
    bce_loss.backward()
    assert bce_logits.grad is not None
    assert torch.isclose(bce_logits.grad[0, 0, 0, 0, 0], torch.tensor(-0.5), atol=1e-6)
    assert torch.all(bce_logits.grad[0, 0, 0, 0, 1:] == 0.0)

    bce_logits_empty = torch.zeros(1, 1, 1, 1, 3, requires_grad=True)
    bce_empty, _ = orch_bce.compute_standard_loss(
        bce_logits_empty, bce_target, stage="train", mask=all_invalid
    )
    assert float(bce_empty.item()) == 0.0
    bce_empty.backward()
    assert bce_logits_empty.grad is not None and torch.all(bce_logits_empty.grad == 0.0)


def test_masked_ce_unsigned_targets_and_large_fp16_reduction():
    """Regression for PR #24 P1 #6: uint8/uint16 CE targets and 65536-site fp16 CE reduction."""
    import math

    ce = create_loss("CrossEntropyLoss")
    orch = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0, "target_kind": "class_index"}]),
        loss_functions=nn.ModuleList([ce]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    for dt in (torch.uint8, getattr(torch, "uint16", torch.uint8)):
        logits = torch.zeros(1, 3, 1, 1, 3, requires_grad=True)
        labels = torch.tensor([[[[[0, 1, 2]]]]], dtype=dt)
        mask = torch.tensor([[[[[1.0, 1.0, 0.0]]]]], dtype=torch.float32)
        loss, _ = orch.compute_standard_loss(logits, labels, stage="train", mask=mask)
        assert torch.isclose(loss, torch.log(torch.tensor(3.0)), atol=1e-5)
        loss.backward()
        assert logits.grad is not None
        assert torch.all(logits.grad[:, :, 0, 0, 2] == 0.0)
        assert logits.grad[:, :, 0, 0, :2].abs().sum() > 0.0

    # 65,536-site fp16 masked CE (denom=65535 > fp16 max 65504) must not overflow to 0 or NaN
    for num_classes in (2, 3):
        logits_fp16 = torch.zeros(
            1, num_classes, 16, 64, 64, dtype=torch.float16, requires_grad=True
        )
        labels_fp16 = torch.zeros(1, 1, 16, 64, 64, dtype=torch.long)
        mask_fp16 = torch.ones(1, 1, 16, 64, 64, dtype=torch.float32)
        mask_fp16[0, 0, 0, 0, 0] = 0.0
        loss_fp16, _ = orch.compute_standard_loss(
            logits_fp16, labels_fp16, stage="train", mask=mask_fp16
        )
        expected = math.log(num_classes)
        assert torch.isfinite(loss_fp16) and float(loss_fp16.item()) == pytest.approx(
            expected, abs=5e-3
        )
        loss_fp16.backward()
        assert logits_fp16.grad is not None and torch.isfinite(logits_fp16.grad).all()
        assert logits_fp16.grad.abs().sum() > 0.0


def test_uncertainty_and_gradnorm_weighting_with_partial_ds_tasks():
    """Regression for PR #24 P2: task weighters select parameters by active task identity on DS."""
    from connectomics.training.losses.balancing import (
        GradNormLossWeighter,
        UncertaintyLossWeighter,
    )

    class _UnitLoss(nn.Module):
        def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return pred.mean() * 0.0 + 1.0

    # 2 tasks, task 1 excluded from DS -> scale 1 loss must be 0.5 (not 1.0)
    cfg2 = _cfg(
        losses=[
            {"weight": 1.0, "apply_deep_supervision": True},
            {"weight": 1.0, "apply_deep_supervision": False},
        ],
    )
    cfg2.model.loss.deep_supervision_weights = [1.0, 1.0]
    orch2 = LossOrchestrator(
        cfg=cfg2,
        loss_functions=nn.ModuleList([_UnitLoss(), _UnitLoss()]),
        loss_weights=[1.0, 1.0],
        loss_weighter=UncertaintyLossWeighter(num_tasks=2),
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    outputs = {
        "output": torch.zeros(1, 1, 4, 4, 4, requires_grad=True),
        "ds_1": torch.zeros(1, 1, 2, 2, 2, requires_grad=True),
    }
    labels = torch.zeros(1, 1, 4, 4, 4)
    _, ld2 = orch2.compute_deep_supervision_loss(outputs, labels, stage="train")
    assert ld2["train_loss_scale_0"] == pytest.approx(1.0, abs=1e-6)
    assert ld2["train_loss_scale_1"] == pytest.approx(0.5, abs=1e-6)

    # 3 tasks with 2 active on DS must not raise a shape error for either weighter
    cfg3 = _cfg(
        losses=[
            {"weight": 1.0, "apply_deep_supervision": True},
            {"weight": 1.0, "apply_deep_supervision": False},
            {"weight": 1.0, "apply_deep_supervision": True},
        ],
    )
    cfg3.model.loss.deep_supervision_weights = [1.0, 0.5]
    for weighter in (UncertaintyLossWeighter(num_tasks=3), GradNormLossWeighter(num_tasks=3)):
        orch3 = LossOrchestrator(
            cfg=cfg3,
            loss_functions=nn.ModuleList([_UnitLoss(), _UnitLoss(), _UnitLoss()]),
            loss_weights=[1.0, 1.0, 1.0],
            loss_weighter=weighter,
            enable_nan_detection=True,
            debug_on_nan=False,
        )
        total3, ld3 = orch3.compute_deep_supervision_loss(outputs, labels, stage="train")
        assert torch.isfinite(total3)
        assert "train_loss_scale_1" in ld3


def test_direct_singleton_mask_and_scnp_masked_nan_isolation():
    """Regression for PR #24 P2: direct singleton masks and masked NaN isolation in SCNP."""
    from connectomics.models.losses.losses import ScnpLoss

    torch.manual_seed(7)
    x = torch.randn(2, 3, 4, 4, 4)
    y = (torch.rand_like(x) > 0.4).float()
    singleton_mask = torch.ones(2, 1, 4, 4, 4, dtype=torch.bool)
    singleton_mask[:, :, 0] = False
    expanded_mask = singleton_mask.expand_as(x)

    for loss_fn in (
        PerChannelBCEWithLogitsLoss(reduction="mean"),
        PerChannelBCEWithLogitsLoss(reduction="sum"),
        ScnpLoss(neighborhood_size=3, reduction="mean"),
    ):
        a = x.clone().requires_grad_(True)
        b = x.clone().requires_grad_(True)
        la = loss_fn(a, y, weight=singleton_mask)
        lb = loss_fn(b, y, weight=expanded_mask)
        assert torch.isclose(la, lb, atol=1e-6)
        la.backward()
        lb.backward()
        assert a.grad is not None and b.grad is not None
        assert torch.allclose(a.grad, b.grad, atol=1e-6)

    # Masked NaNs in SCNP must not contaminate pooling of neighboring valid voxels
    scnp = ScnpLoss(neighborhood_size=3)
    x_nan = x.clone()
    x_nan[:, :, 0] = float("nan")
    x_nan.requires_grad_(True)
    loss_nan = scnp(x_nan, y, weight=singleton_mask)
    assert torch.isfinite(loss_nan)
    loss_nan.backward()
    assert x_nan.grad is not None
    assert torch.isfinite(x_nan.grad[:, :, 1:]).all()
    assert torch.all(x_nan.grad[:, :, 0] == 0.0)


def test_match_target_to_output_preserves_large_int64_ids():
    """Regression for PR #24 P2: nearest resizing must preserve int64 IDs > 2^24."""
    big_id = 16_777_217
    lbl = torch.full((1, 1, 4, 4, 4), big_id, dtype=torch.int64)
    out = torch.zeros(1, 1, 2, 2, 2, dtype=torch.float32)
    resized = match_target_to_output(lbl, out)
    assert resized.dtype == torch.int64
    assert torch.all(resized == big_id)


def test_fable_n1_n2_n7_n8_masked_single_ch_dice_ce_tversky_soft_ce_and_mse():
    """Regressions for PR #24 Fable review N1, N2, N7, N8."""
    from connectomics.models.losses.overlap import DiceCELoss, DiceLoss, TverskyLoss

    # N1: 1-channel DiceCELoss(sigmoid=True) under a mask must not crash on loss_fn.bce
    dc1 = DiceCELoss(sigmoid=True)
    orch_dc1 = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([dc1]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    l1 = torch.tensor([[[[[0.5, -0.5, 2.0]]]]], requires_grad=True)
    t1 = torch.tensor([[[[[1.0, 0.0, 0.0]]]]])
    m1 = torch.tensor([[[[[1.0, 1.0, 0.0]]]]])
    out_dc1, _ = orch_dc1.compute_standard_loss(l1, t1, stage="train", mask=m1)
    ref_dc1 = dc1(l1[:, :, :, :, :2], t1[:, :, :, :, :2])
    assert torch.isclose(out_dc1, ref_dc1, atol=1e-5)
    out_dc1.backward()
    assert l1.grad is not None and float(l1.grad[0, 0, 0, 0, 2].item()) == 0.0

    # N2: TverskyLoss(alpha=0.3, beta=0.7) must NOT be hijacked into plain DiceLoss
    tv = TverskyLoss(sigmoid=True, alpha=0.3, beta=0.7)
    plain_dice = DiceLoss(sigmoid=True)
    orch_tv = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([tv]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    orch_pd = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([plain_dice]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    lt = torch.tensor([[[[[0.8, -0.2, 0.3, -0.9]]]]], requires_grad=True)
    tt = torch.tensor([[[[[1.0, 0.0, 0.0, 1.0]]]]])
    mt = torch.tensor([[[[[1.0, 1.0, 1.0, 0.0]]]]])
    tv_loss, _ = orch_tv.compute_standard_loss(lt, tt, stage="train", mask=mt)
    pd_loss, _ = orch_pd.compute_standard_loss(lt.detach().clone(), tt, stage="train", mask=mt)
    assert not torch.isclose(tv_loss, pd_loss, atol=1e-3)

    # N7: Soft-target DiceCE under a mask honors cross_entropy weight & label_smoothing
    w_cls = torch.tensor([1.0, 3.0, 0.5])
    dc_soft = DiceCELoss(softmax=True, weight=w_cls, label_smoothing=0.1)
    orch_soft = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([dc_soft]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    torch.manual_seed(3)
    ls = torch.randn(1, 3, 1, 1, 3, requires_grad=True)
    ts = torch.softmax(torch.randn(1, 3, 1, 1, 3), dim=1)
    ms = torch.tensor([[[[[1.0, 1.0, 0.0]]]]])
    masked_soft, _ = orch_soft.compute_standard_loss(ls, ts, stage="train", mask=ms)
    ref_soft = dc_soft(ls[:, :, :, :, :2], ts[:, :, :, :, :2])
    assert torch.isclose(masked_soft, ref_soft, atol=1e-5)

    # Hard-target multi-class DiceCE under partial AND all-zero mask (no NaN grad leak)
    dc_hard = DiceCELoss(
        to_onehot_y=True, softmax=True, weight=torch.tensor([1.0, 2.0, 0.5]), label_smoothing=0.05
    )
    orch_hard = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0, "target_kind": "class_index"}]),
        loss_functions=nn.ModuleList([dc_hard]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    lh = torch.randn(1, 3, 1, 1, 3, requires_grad=True)
    th = torch.tensor([[[[[0, 2, 1]]]]], dtype=torch.long)
    mh = torch.tensor([[[[[1.0, 1.0, 0.0]]]]])
    hard_loss, _ = orch_hard.compute_standard_loss(lh, th, stage="train", mask=mh)
    ref_hard = dc_hard(lh[:, :, :, :, :2], th[:, :, :, :, :2])
    assert torch.isclose(hard_loss, ref_hard, atol=1e-5)
    lh0 = torch.randn(1, 3, 1, 1, 2, requires_grad=True)
    zero_hard, _ = orch_hard.compute_standard_loss(
        lh0, th[:, :, :, :, :2], stage="train", mask=torch.zeros(1, 1, 1, 1, 2)
    )
    assert float(zero_hard.item()) == 0.0
    zero_hard.backward()
    assert lh0.grad is not None and torch.isfinite(lh0.grad).all() and (lh0.grad == 0).all()

    # N8: Masked MSELoss matches valid-only reference exactly (not clamp_min=-20 squared)
    orch_mse = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}]),
        loss_functions=nn.ModuleList([nn.MSELoss()]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    pm = torch.tensor([[[[[1.5, -0.5, 9.0]]]]], requires_grad=True)
    tm = torch.tensor([[[[[0.5, 0.5, -9.0]]]]])
    mm = torch.tensor([[[[[1.0, 1.0, 0.0]]]]])
    mse_val, _ = orch_mse.compute_standard_loss(pm, tm, stage="train", mask=mm)
    assert torch.isclose(mse_val, torch.tensor(1.0), atol=1e-6)
    mse_val.backward()
    assert pm.grad is not None and float(pm.grad[0, 0, 0, 0, 2].item()) == 0.0


def test_match_target_to_output_supports_2d_bool_and_int_ds_accumulator():
    """Regression for PR #22 P2: 2D bilinear, bool nearest, and int labels in deep supervision."""
    t2d = torch.linspace(0.0, 1.0, 16, dtype=torch.float32).reshape(1, 1, 4, 4)
    out2d = torch.zeros(1, 1, 2, 2, dtype=torch.float32)
    r2d = match_target_to_output(t2d, out2d)
    assert tuple(r2d.shape) == (1, 1, 2, 2) and r2d.dtype == torch.float32

    b3d = torch.tensor([[[[[True, False], [False, True]]]]], dtype=torch.bool)
    rb = match_target_to_output(b3d, torch.zeros(1, 1, 1, 1, 1))
    assert rb.dtype == torch.bool and tuple(rb.shape) == (1, 1, 1, 1, 1)

    ce = create_loss("CrossEntropyLoss")
    orch = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0, "target_kind": "class_index"}]),
        loss_functions=nn.ModuleList([ce]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    outputs = {
        "output": torch.randn(1, 3, 4, 4, 4, requires_grad=True),
        "ds_1": torch.randn(1, 3, 2, 2, 2, requires_grad=True),
    }
    int_labels = torch.randint(0, 3, (1, 1, 4, 4, 4), dtype=torch.long)
    ds_loss, _ = orch.compute_deep_supervision_loss(outputs, int_labels, stage="train")
    assert ds_loss.is_floating_point() and torch.isfinite(ds_loss)


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("kind", ["standard", "scale", "deep"])
def test_loss_scalars_deferred_on_device(monkeypatch, kind, enabled):
    from connectomics.training.losses.balancing import UncertaintyLossWeighter

    orch = LossOrchestrator(
        cfg=_cfg(losses=[{"weight": 1.0}, {"weight": 2.0}]),
        loss_functions=nn.ModuleList([nn.BCEWithLogitsLoss(), nn.BCEWithLogitsLoss()]),
        loss_weights=[1.0, 2.0],
        enable_nan_detection=enabled,
        loss_weighter=UncertaintyLossWeighter(2),
    )
    pred = torch.randn(1, 1, 2, 2, 2, requires_grad=True)
    target = torch.zeros_like(pred)

    def compute(x, sync):
        if kind == "scale":
            return orch.compute_loss_for_scale(x, target, 0, sync_scalars=sync)
        if kind == "deep":
            return orch.compute_deep_supervision_loss(
                {"output": pred, "ds_1": x}, target, sync_scalars=sync
            )
        return orch.compute_standard_loss(x, target, sync_scalars=sync)

    def unexpected(*args, **kwargs):
        pytest.fail("host extraction or check on unchecked step")

    with monkeypatch.context() as patch:
        for name in ("cpu", "item", "tolist"):
            patch.setattr(torch.Tensor, name, unexpected)
        patch.setattr(orch, "_check_loss_is_finite", unexpected)
        loss, metrics = compute(pred * float("nan"), False)
    assert loss.requires_grad
    assert all(
        v.ndim == 0 and not v.requires_grad and v.device == pred.device for v in metrics.values()
    )
    if enabled:
        flag = orch._last_step_nonfinite
        assert flag.dtype == torch.bool and flag.ndim == 0 and flag.item()
    else:
        assert orch._last_step_nonfinite is None
    transfers = []
    cpu = torch.Tensor.cpu

    def record(t):
        transfers.append(t.numel())
        return cpu(t)

    monkeypatch.setattr(torch.Tensor, "cpu", record)
    _, checked = compute(pred, True)
    assert transfers == [len(checked)]
    assert all(isinstance(v, float) for v in checked.values())
    assert orch._last_step_nonfinite is None
