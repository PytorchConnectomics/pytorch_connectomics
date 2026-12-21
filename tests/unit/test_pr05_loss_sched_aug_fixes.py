"""Unit tests for PR-05: loss, scheduler, augmentation, and erosion correctness fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from connectomics.config import load_config
from connectomics.config.pipeline.stage_resolver import resolve_default_profiles
from connectomics.config.schema.data import AugmentationConfig, MissingPartsConfig, StripeConfig
from connectomics.config.schema.root import Config
from connectomics.data.augmentation.artifact_sim import RandCutBlurd, RandMissingPartsd, RandStriped
from connectomics.data.augmentation.build_augmentations import _build_augmentations
from connectomics.data.augmentation.intensity import RandMixupd
from connectomics.data.augmentation.spatial import RandCopyPasted
from connectomics.data.processing.segment import seg_erosion_instance
from connectomics.models import build_model
from connectomics.models.losses.losses import (
    SoftClDiceLoss,
    _reduce_weighted_tensor,
    _soft_skeletonize_pool,
)
from connectomics.models.losses.regularization import ForegroundContourConsistency
from connectomics.training.losses.balancing import (
    GradNormLossWeighter,
    UncertaintyLossWeighter,
    build_loss_weighter,
)
from connectomics.training.optimization.build import build_lr_scheduler
from connectomics.training.optimization.lr_scheduler import WarmupCosineLR

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TwoTaskToyModel(nn.Module):
    """Deterministic two-task model with a shared 2D trunk and separate task heads."""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Linear(2, 2, bias=False)
        self.head_a = nn.Linear(2, 1, bias=False)
        self.head_b = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.trunk.weight.copy_(torch.tensor([[1.0, 0.5], [-0.25, 0.75]]))
            self.head_a.weight.copy_(torch.tensor([[2.0, -1.0]]))
            self.head_b.weight.copy_(torch.tensor([[-0.5, 3.0]]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.head_a(h), self.head_b(h)


def _compute_two_task_losses(
    model: _TwoTaskToyModel, x: torch.Tensor, target_a: torch.Tensor, target_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    pred_a, pred_b = model(x)
    loss_a = ((pred_a - target_a) ** 2).mean()
    loss_b = ((pred_b - target_b) ** 2).mean()
    return loss_a, loss_b


def test_gradnorm_exact_hand_computed_gradients_and_zero_leak():
    """Verify exact model & task_weights gradients and zero leak when gradnorm_lambda=0."""
    x0 = torch.tensor([[1.0, -1.0], [0.5, 2.0]])
    y0_a = torch.tensor([[0.0], [0.0]])
    y0_b = torch.tensor([[0.0], [0.0]])

    x1 = torch.tensor([[0.25, 1.5], [-1.0, 0.5]])
    y1_a = torch.tensor([[1.0], [-0.5]])
    y1_b = torch.tensor([[-2.0], [1.0]])

    alpha = 0.5
    gradnorm_lambda = 1.75
    init_task_weights = torch.tensor([1.4, 0.6])

    model = _TwoTaskToyModel()
    weighter = GradNormLossWeighter(
        num_tasks=2,
        alpha=alpha,
        gradnorm_lambda=gradnorm_lambda,
        candidate_parameters=list(model.parameters()),
    )
    with torch.no_grad():
        weighter.task_weights.copy_(init_task_weights)

    # Step 1: initialize initial_losses without stepping weights
    l0_a, l0_b = _compute_two_task_losses(model, x0, y0_a, y0_b)
    weighter.combine([l0_a, l0_b], ["a", "b"], stage="train")
    init_losses = torch.stack([l0_a.detach(), l0_b.detach()]).clamp_min(1e-12)
    assert torch.allclose(weighter.initial_losses, init_losses)
    # The shared trunk is selected from the task gradients, not the per-task heads
    assert len(weighter.shared_parameters) == 1
    assert weighter.shared_parameters[0] is model.trunk.weight

    # Step 2: compute actual gradients through weighter.combine()
    model.zero_grad()
    weighter.zero_grad()
    l1_a, l1_b = _compute_two_task_losses(model, x1, y1_a, y1_b)
    total_loss, reported_weights, _ = weighter.combine([l1_a, l1_b], ["a", "b"], stage="train")
    total_loss.backward()

    actual_trunk_grad = model.trunk.weight.grad.clone()
    actual_head_a_grad = model.head_a.weight.grad.clone()
    actual_head_b_grad = model.head_b.weight.grad.clone()
    actual_tw_grad = weighter.task_weights.grad.clone()

    # Independent hand-computed reference gradients
    ref_model = _TwoTaskToyModel()
    ref_a, ref_b = _compute_two_task_losses(ref_model, x1, y1_a, y1_b)
    g_a_trunk, g_a_ha, g_a_hb = torch.autograd.grad(
        ref_a,
        [ref_model.trunk.weight, ref_model.head_a.weight, ref_model.head_b.weight],
        retain_graph=True,
        allow_unused=True,
    )
    g_b_trunk, g_b_ha, g_b_hb = torch.autograd.grad(
        ref_b,
        [ref_model.trunk.weight, ref_model.head_a.weight, ref_model.head_b.weight],
        allow_unused=True,
    )

    tw_ref = init_task_weights.clone().requires_grad_(True)
    raw = torch.relu(tw_ref)
    w_norm = raw * (len(raw) / (raw.sum() + 1e-6))
    w_const = w_norm.detach()
    assert torch.allclose(reported_weights, w_const)

    # (a) Model parameter gradients must equal sum_i w_const[i] * dL_i/dtheta
    expected_trunk_grad = w_const[0] * g_a_trunk + w_const[1] * g_b_trunk
    expected_head_a_grad = w_const[0] * g_a_ha
    expected_head_b_grad = w_const[1] * g_b_hb
    assert torch.allclose(actual_trunk_grad, expected_trunk_grad, atol=1e-6)
    assert torch.allclose(actual_head_a_grad, expected_head_a_grad, atol=1e-6)
    assert torch.allclose(actual_head_b_grad, expected_head_b_grad, atol=1e-6)

    # (b) task_weights gradient must depend ONLY on L1(w_norm * G_const, target_const)
    # with both base gradient norms and target_grad_norms treated as constants.
    base_g_const = torch.stack([g_a_trunk.norm().detach(), g_b_trunk.norm().detach()])
    weighted_g = w_norm * base_g_const
    loss_ratios = torch.stack([ref_a.detach(), ref_b.detach()]) / init_losses
    rel_rates = loss_ratios / loss_ratios.mean()
    target_const = (weighted_g.mean().detach() * (rel_rates**alpha)).detach()
    expected_gradnorm_loss = gradnorm_lambda * F.l1_loss(weighted_g, target_const)
    (expected_tw_grad,) = torch.autograd.grad(expected_gradnorm_loss, tw_ref)
    assert torch.allclose(actual_tw_grad, expected_tw_grad, atol=1e-6)

    # (c) Disabling GradNorm penalty (gradnorm_lambda=0.0) leaves model grads intact
    # and yields exact zero task_weights gradient (no task-loss gradient leak).
    model_zero = _TwoTaskToyModel()
    weighter_zero = GradNormLossWeighter(
        num_tasks=2,
        alpha=alpha,
        gradnorm_lambda=0.0,
        shared_parameters=[model_zero.trunk.weight],
    )
    with torch.no_grad():
        weighter_zero.task_weights.copy_(init_task_weights)
    weighter_zero.initial_losses = init_losses.clone()

    lz_a, lz_b = _compute_two_task_losses(model_zero, x1, y1_a, y1_b)
    total_zero, _, _ = weighter_zero.combine([lz_a, lz_b], ["a", "b"], stage="train")
    total_zero.backward()

    assert torch.allclose(model_zero.trunk.weight.grad, expected_trunk_grad, atol=1e-6)
    assert torch.allclose(model_zero.head_a.weight.grad, expected_head_a_grad, atol=1e-6)
    assert torch.allclose(model_zero.head_b.weight.grad, expected_head_b_grad, atol=1e-6)
    assert weighter_zero.task_weights.grad is not None
    assert torch.equal(weighter_zero.task_weights.grad, torch.zeros_like(init_task_weights))


def test_gradnorm_handles_nonpositive_losses():
    """Non-positive task losses stay finite through the GradNorm objective."""
    seq = nn.Sequential(nn.Linear(4, 3, bias=True), nn.ReLU(), nn.Linear(3, 2, bias=True))
    weighter = GradNormLossWeighter(num_tasks=2, alpha=0.5, shared_parameters=[seq[2].weight])
    x = torch.randn(2, 4)
    out = seq(x)
    # Force one zero and one negative task loss to verify clamping avoids NaN in **alpha
    loss_neg = -0.5 * out[:, 0].abs().mean()
    loss_zero = (out[:, 1] * 0.0).mean()
    total, weights, _ = weighter.combine([loss_neg, loss_zero], ["neg", "zero"], stage="train")
    assert torch.isfinite(total)
    assert torch.isfinite(weights).all()
    total.backward()
    assert torch.isfinite(weighter.task_weights.grad).all()


def _tiny_registry_model_cfg(arch: str) -> Config:
    cfg = Config()
    cfg.model.arch.type = arch
    cfg.model.in_channels = 1
    cfg.model.out_channels = 2
    cfg.model.input_size = [32, 32, 32]
    cfg.model.monai.filters = (4, 8, 16, 32, 64, 4)
    cfg.model.rsunet.width = [4, 8, 16]
    cfg.model.rsunet.norm = "group"
    cfg.model.rsunet.num_groups = 2
    cfg.model.loss.loss_balancing.strategy = "gradnorm"
    return cfg


@pytest.mark.parametrize(
    ("arch", "head_prefix"),
    [("monai_basic_unet3d", "model.final_conv"), ("rsunet", "output_head")],
)
def test_gradnorm_selects_shared_trunk_not_output_head_on_registry_models(arch, head_prefix):
    """GradNorm measures gradients on a shared trunk weight, never the output head.

    The two tasks supervise different channels of one output conv, so the head
    receives a non-None gradient from both tasks but on disjoint rows.
    """
    torch.manual_seed(0)
    cfg = _tiny_registry_model_cfg(arch)
    model = build_model(cfg)
    names = {id(p): name for name, p in model.named_parameters()}
    last_weight = [name for name, p in model.named_parameters() if p.ndim >= 2][-1]
    assert last_weight.startswith(head_prefix)  # what a positional "last" pick would return

    weighter = build_loss_weighter(cfg, num_tasks=2, model=model)
    assert isinstance(weighter, GradNormLossWeighter)
    weighter.train()

    for step in range(2):
        out = model(torch.randn(2, 1, 32, 32, 32))
        loss_a = torch.sigmoid(out[:, 0]).mean()
        loss_b = (1 + step) * out[:, 1].square().mean()
        weighter.zero_grad()
        total, _, _ = weighter.combine([loss_a, loss_b], ["a", "b"], stage="train")
        total.backward()

    assert len(weighter.shared_parameters) == 1
    selected = names[id(weighter.shared_parameters[0])]
    assert not selected.startswith(head_prefix), selected
    assert weighter.task_weights.grad is not None
    assert weighter.task_weights.grad.abs().max() > 0

    # A trained weighter (initial_losses recorded) reloads into a fresh one.
    fresh = build_loss_weighter(cfg, num_tasks=2, model=model)
    fresh.load_state_dict(weighter.state_dict())
    assert torch.equal(fresh.initial_losses, weighter.initial_losses)
    assert bool(fresh.initial_losses.any())


def test_gradnorm_without_shared_parameter_warns_and_skips_update():
    """No parameter shared by every task: warn and fall back to the weighted sum."""
    model = _TwoTaskToyModel()
    weighter = GradNormLossWeighter(
        num_tasks=2, candidate_parameters=[model.head_a.weight, model.head_b.weight]
    )
    loss_a, loss_b = _compute_two_task_losses(
        model, torch.ones(2, 2), torch.zeros(2, 1), torch.zeros(2, 1)
    )
    with pytest.warns(RuntimeWarning, match="no parameter receiving gradient"):
        total, _, _ = weighter.combine([loss_a, loss_b], ["a", "b"], stage="train")
    assert weighter.shared_parameters == []
    assert torch.allclose(total, loss_a + loss_b)


def test_uncertainty_loss_weighter_clamps_extreme_log_vars():
    """Verify UncertaintyLossWeighter clamps log_vars so extreme values stay finite."""
    weighter = UncertaintyLossWeighter(num_tasks=2)
    with torch.no_grad():
        weighter.log_vars.copy_(torch.tensor([-100.0, 100.0]))
    l1 = torch.tensor(1.0, requires_grad=True)
    l2 = torch.tensor(2.0, requires_grad=True)
    total, weights, _ = weighter.combine([l1, l2], ["t1", "t2"], stage="train")
    assert torch.isfinite(total)
    assert torch.isfinite(weights).all()
    assert torch.allclose(
        weights,
        torch.tensor([float(np.exp(10.0)), float(np.exp(-10.0))], dtype=torch.float32),
        rtol=1e-5,
    )


def test_soft_cldice_loss_zero_on_identical_and_finite_under_fp16():
    """SoftClDiceLoss yields ~0.0 on identical binary inputs and avoids fp16 sum overflow."""
    loss_fn = SoftClDiceLoss(num_iters=2, smooth=1.0, sigmoid=False)

    # Identical foreground tube should produce ~0.0 loss (not capped at 1/3 by smooth=1.0)
    target = torch.zeros(1, 1, 8, 16, 16, dtype=torch.float32)
    target[:, :, 2:6, 6:10, 4:12] = 1.0
    pred = target.clone().requires_grad_(True)
    loss_exact = loss_fn(pred, target)
    assert loss_exact.item() < 1e-5

    # Large volume (>65504 voxels) under fp16/bf16 autocast must not overflow sums to inf/NaN
    large_logits = torch.full((1, 1, 16, 64, 64), 4.0, dtype=torch.float32, requires_grad=True)
    large_target = torch.ones((1, 1, 16, 64, 64), dtype=torch.float32)
    loss_fn_sig = SoftClDiceLoss(num_iters=1, smooth=1.0, sigmoid=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss_bf16 = loss_fn_sig(large_logits, large_target)
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    assert torch.isfinite(large_logits.grad).all()

    # Also test float16 tensors explicitly (cast sums in float32 prevent >65504 overflow)
    large_logits_fp16 = torch.full((1, 1, 16, 64, 64), 3.0, dtype=torch.float16, requires_grad=True)
    large_target_fp16 = torch.ones((1, 1, 16, 64, 64), dtype=torch.float16)
    try:
        loss_fp16 = loss_fn_sig(large_logits_fp16, large_target_fp16)
    except RuntimeError:
        # Some CPU PyTorch builds lack native float16 max_pool3d; verify float32-sum cast via bf16
        pytest.skip("CPU max_pool3d does not support float16 directly on this build")
    else:
        assert torch.isfinite(loss_fp16)
        loss_fp16.backward()
        assert torch.isfinite(large_logits_fp16.grad).all()


@pytest.mark.parametrize(("smooth", "shape"), [(1e-3, (8, 32, 32)), (1.0, (16, 96, 96))])
def test_soft_cldice_disjoint_prediction_gradient_raises_missed_target(smooth, shape):
    """Prediction disjoint from target: the gradient must push missed target voxels up."""
    depth, height, width = shape
    target = torch.zeros(1, 1, depth, height, width)
    target[:, :, 2 : depth - 2, 4:8, 2 : width - 2] = 1.0
    pred = torch.zeros(1, 1, depth, height, width)
    pred[:, :, 2 : depth - 2, 20:24, 2 : width - 2] = 1.0
    pred.requires_grad_(True)

    loss = SoftClDiceLoss(num_iters=2, smooth=smooth, sigmoid=False)(pred, target)
    loss.backward()

    target_skeleton = _soft_skeletonize_pool(target, 2) > 0
    assert target_skeleton.any()
    assert (pred.grad[target_skeleton] < 0).all()


def test_foreground_contour_consistency_kernel_half_size_and_fp16_constant_patch():
    """ForegroundContourConsistency supports kernel_half_size!=1 and fp16 constant patches."""
    for half_size in (0, 1, 2, 3):
        reg = ForegroundContourConsistency(kernel_half_size=half_size)
        fg = torch.zeros(1, 1, 6, 12, 12, dtype=torch.float16, requires_grad=True)
        contour = torch.zeros(1, 1, 6, 12, 12, dtype=torch.float16, requires_grad=True)
        loss = reg(fg, contour)
        assert torch.isfinite(loss)
        loss.backward()
        assert fg.grad is not None and torch.isfinite(fg.grad).all()
        assert contour.grad is not None and torch.isfinite(contour.grad).all()


def test_reduce_weighted_tensor_empty_valid_keeps_autograd_connected():
    """Empty valid weight mask keeps autograd graph connected for DDP/backprop."""
    param = torch.randn(2, 4, requires_grad=True)
    loss_tensor = (param**2).reshape(2, 4)
    zero_weight = torch.zeros_like(loss_tensor)

    reduced = _reduce_weighted_tensor(loss_tensor, reduction="mean", weight=zero_weight)
    assert reduced.item() == 0.0
    assert reduced.requires_grad
    reduced.backward()
    assert param.grad is not None
    assert torch.equal(param.grad, torch.zeros_like(param))


def test_reduce_weighted_tensor_empty_valid_ignores_nonfinite_masked_voxels():
    """Masked-out inf/NaN voxels must not turn the empty-mask reduction into NaN."""
    loss_tensor = torch.tensor([float("inf"), float("nan"), 1.0], requires_grad=True)

    reduced = _reduce_weighted_tensor(loss_tensor, reduction="mean", weight=torch.zeros(3))
    assert reduced.item() == 0.0
    # The gradient handed back to the per-voxel loss is exactly zero. (An upstream
    # op whose local derivative is itself non-finite can still produce NaN.)
    reduced.backward()
    assert torch.equal(loss_tensor.grad, torch.zeros(3))


def _warmup_cosine_cfg(**scheduler_fields) -> SimpleNamespace:
    return SimpleNamespace(
        optimization=SimpleNamespace(
            max_epochs=10,
            scheduler=SimpleNamespace(name="WarmupCosineLR", warmup_epochs=3, **scheduler_fields),
        )
    )


def test_warmup_cosine_lr_rejects_start_lr_above_base_lr():
    """A warmup_start_lr written as a factor (0.05 with lr=5e-4) fails instead of 100x LR."""
    optimizer = torch.optim.AdamW([nn.Parameter(torch.zeros(2))], lr=5e-4)
    with pytest.raises(ValueError, match="warmup_start_lr"):
        build_lr_scheduler(_warmup_cosine_cfg(warmup_start_lr=0.05), optimizer)
    with pytest.raises(ValueError, match="warmup_start_lr"):
        build_lr_scheduler(_warmup_cosine_cfg(), optimizer)

    build_lr_scheduler(_warmup_cosine_cfg(warmup_start_lr=2.5e-5), optimizer)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(2.5e-5, rel=1e-6)


def test_snemi_tutorial_warmup_start_lr_is_absolute():
    """neuron_snemi warms up from the absolute start LR of the warmup_cosine_lr profile."""
    cfg = resolve_default_profiles(
        load_config(REPO_ROOT / "tutorials/neuron_snemi/neuron_snemi.yaml"), mode="train"
    )
    lr = cfg.optimization.optimizer.lr
    scheduler_cfg = cfg.optimization.scheduler
    assert 0 < scheduler_cfg.warmup_start_lr < lr
    assert scheduler_cfg.warmup_start_lr == pytest.approx(1e-5)
    assert scheduler_cfg.params["warmup_start_lr"] == pytest.approx(1e-5)


def test_warmup_cosine_lr_start_lr_and_post_max_iters_clamp():
    """WarmupCosineLR starts at warmup_start_lr and stays flat at eta_min past max_iters."""
    param = nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([param], lr=3e-4)
    cfg = SimpleNamespace(
        optimization=SimpleNamespace(
            max_epochs=10,
            scheduler=SimpleNamespace(
                name="WarmupCosineLR",
                warmup_epochs=3,
                warmup_start_lr=1e-5,
                min_lr=1e-6,
                params={"max_iter": 10},
            ),
        )
    )
    scheduler = build_lr_scheduler(cfg, optimizer)
    assert isinstance(scheduler, WarmupCosineLR)

    # Initial LR (epoch 0) must match absolute warmup_start_lr=1e-5, not 3e-4 * 1e-5
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-5, rel=1e-6)

    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(18):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

    # Past max_iters=10, LR must stay pinned at eta_min=1e-6 (no cosine rebound)
    for epoch in range(10, len(lrs)):
        assert lrs[epoch] == pytest.approx(1e-6, abs=1e-12)


def test_build_lr_scheduler_rejects_unknown_name():
    """Unknown scheduler names raise ValueError instead of silently falling back."""
    param = nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([param], lr=1e-3)
    cfg = SimpleNamespace(
        optimization=SimpleNamespace(
            max_epochs=10,
            scheduler=SimpleNamespace(name="NotARealScheduler", params={}),
        )
    )
    with pytest.raises(ValueError, match="Unknown learning rate scheduler"):
        build_lr_scheduler(cfg, optimizer)


@pytest.mark.parametrize("channels", [1, 2])
def test_stripe_multiply_mode_and_schema_default(channels: int):
    """StripeConfig default mode='multiply' works end-to-end on 4D (C, D, H, W)."""
    stripe_cfg = StripeConfig(
        enabled=True,
        prob=1.0,
        num_stripes_range=(1, 1),
        intensity_range=(0.5, 0.5),
    )
    assert stripe_cfg.mode == "multiply"

    aug_cfg = AugmentationConfig(stripe=stripe_cfg)
    transforms = _build_augmentations(aug_cfg, keys=["image", "label"])
    stripe_transforms = [t for t in transforms if isinstance(t, RandStriped)]
    assert len(stripe_transforms) == 1
    assert stripe_transforms[0].mode == "multiply"

    img = torch.full((channels, 4, 16, 16), 0.8, dtype=torch.float32)
    out = stripe_transforms[0]({"image": img.clone()})["image"]
    assert out.shape == img.shape
    # Striped pixels should be 0.8 * 0.5 = 0.4; untouched pixels remain 0.8
    assert torch.isclose(out.min(), torch.tensor(0.4), atol=1e-5)
    assert (out == 0.8).any()


@pytest.mark.parametrize("channels", [1, 2])
def test_missing_parts_ratio_and_pixel_ranges_4d(channels: int):
    """MissingPartsConfig default uses ratio range and supports explicit pixel ranges."""
    assert MissingPartsConfig().hole_range == (0.1, 0.3)

    img = torch.ones((channels, 4, 16, 16), dtype=torch.float32)

    ratio_tf = RandMissingPartsd(keys=["image"], prob=1.0, hole_range=(0.25, 0.25))
    out_ratio = ratio_tf({"image": img.clone()})["image"]
    assert out_ratio.shape == img.shape
    # One slice, 4x4 hole across all channels -> 16 * channels zeros
    assert int((out_ratio == 0).sum().item()) == 16 * channels

    pixel_tf = RandMissingPartsd(keys=["image"], prob=1.0, hole_range=(4, 4))
    out_pixel = pixel_tf({"image": img.clone()})["image"]
    assert out_pixel.shape == img.shape
    assert int((out_pixel == 0).sum().item()) == 16 * channels


@pytest.mark.parametrize("channels", [1, 2])
def test_cutblur_4d_uses_spatial_dims_not_channel_dim(channels: int):
    """RandCutBlurd samples Z/Y/X extents from (D, H, W) on 4D (C, D, H, W) inputs."""
    tf = RandCutBlurd(
        keys=["image"],
        prob=1.0,
        length_ratio=(0.5, 0.5),
        down_ratio_range=(2.0, 2.0),
        downsample_z=False,
    )
    img = torch.rand((channels, 8, 32, 32), dtype=torch.float32)
    zl, zh, yl, yh, xl, xh, _ = tf._get_random_params(img)
    assert zh - zl == 4
    assert yh - yl == 16
    assert xh - xl == 16

    out = tf({"image": img.clone()})["image"]
    assert out.shape == img.shape
    assert not torch.equal(out, img)


@pytest.mark.parametrize("channels", [1, 2])
def test_copy_paste_4d_preserves_shape_dtype_and_pastes_object(channels: int):
    """RandCopyPasted supports 4D (C, D, H, W) image + (1, D, H, W) label cleanly."""
    img = torch.zeros((channels, 12, 32, 32), dtype=torch.float32)
    lbl = torch.zeros((1, 12, 32, 32), dtype=torch.uint8)
    # Place an off-center object in top-left quadrant so flipped/rotated copy is disjoint
    lbl[:, 2:5, 2:8, 2:8] = 1
    img[0, 2:5, 2:8, 2:8] = 0.75
    if channels == 2:
        img[1, 2:5, 2:8, 2:8] = 0.25

    tf = RandCopyPasted(
        keys=["image"],
        label_key="label",
        prob=1.0,
        max_obj_ratio=0.5,
        rotation_angles=[90, 180, 270],
        border=1,
    )
    result = tf({"image": img, "label": lbl})

    assert result["image"].shape == img.shape
    assert result["label"].shape == lbl.shape
    assert result["label"].dtype == lbl.dtype
    # Original foreground stays intact and new pasted voxels are added
    assert (result["label"][lbl > 0] == 1).all()
    assert int((result["label"] > 0).sum().item()) > int((lbl > 0).sum().item())
    # Pasted region carries non-zero signal in every image channel
    pasted = (result["label"] > 0) & (lbl == 0)
    assert pasted.any()
    for c in range(channels):
        assert (result["image"][c : c + 1][pasted] > 0).any()


def test_copy_paste_instance_labels_get_fresh_id():
    """Pasted copies of instance-ID labels get a new ID instead of merging into ID 1."""
    img = torch.zeros((1, 12, 32, 32), dtype=torch.float32)
    lbl = torch.zeros((1, 12, 32, 32), dtype=torch.int32)
    lbl[:, 2:5, 2:8, 2:8] = 500
    lbl[:, 7:10, 2:8, 10:14] = 900
    img[lbl > 0] = 0.75

    tf = RandCopyPasted(
        keys=["image"],
        label_key="label",
        prob=1.0,
        max_obj_ratio=0.5,
        rotation_angles=[90, 180, 270],
        border=1,
    )
    result = tf({"image": img, "label": lbl})["label"]

    assert result.dtype == lbl.dtype
    assert torch.equal(result[lbl > 0], lbl[lbl > 0])
    pasted = (result > 0) & (lbl == 0)
    # Foreground fraction (not the mean instance ID) gates the paste, so it happens.
    assert pasted.any()
    assert (result[pasted] == 901).all()


def test_mixup_enabled_fails_at_build_and_no_profile_enables_it():
    """Per-sample pipelines cannot mix two samples: enabling mixup must fail loudly."""
    aug_cfg = AugmentationConfig()
    aug_cfg.mixup.enabled = True
    with pytest.raises(ValueError, match="mixup"):
        _build_augmentations(aug_cfg, keys=["image", "label"])

    profiles = OmegaConf.load(
        REPO_ROOT / "connectomics/config/profiles/augmentation_profiles.yaml"
    ).augmentation_profiles
    enabled = [name for name, prof in profiles.items() if prof.get("mixup", {}).get("enabled")]
    assert enabled == []


@pytest.mark.parametrize("channels", [1, 2])
def test_mixup_4d_single_sample_never_mixes_channels(channels: int):
    """RandMixupd is a no-op on 4D (C, D, H, W) samples (including C=2 dual-view)."""
    img = torch.zeros((channels, 6, 16, 16), dtype=torch.float32)
    img[0] = 1.0
    if channels == 2:
        img[1] = 5.0

    tf = RandMixupd(keys=["image"], prob=1.0, alpha_range=(0.5, 0.5))
    out = tf({"image": img.clone()})["image"]
    assert torch.equal(out, img)

    # 5D batched input (B=4, C, D, H, W) still mixes across batch samples
    batch = torch.stack([img * (i + 1) for i in range(4)], dim=0)
    out_batch = tf({"image": batch.clone()})["image"]
    assert out_batch.shape == batch.shape


@pytest.mark.parametrize(
    "dtype,max_id",
    [
        (np.uint8, 255),
        (np.uint16, 65535),
        (np.int32, np.iinfo(np.int32).max),
        (np.int64, np.iinfo(np.int64).max),
        (np.uint64, np.iinfo(np.uint64).max),
    ],
)
def test_seg_erosion_instance_no_integer_overflow(dtype, max_id):
    """seg_erosion_instance does not overflow max_id + 1 for narrow integer dtypes."""
    seg = np.zeros((3, 9, 9), dtype=dtype)
    seg[:, 1:6, 1:6] = max_id
    seg[:, 1:6, 6:8] = 2  # Touching neighbor along x=5/6

    eroded = seg_erosion_instance(seg, tsz_h=1)
    assert eroded.dtype == dtype
    # Interior of max_id segment (away from touching boundary and background) survives
    assert eroded[1, 3, 3] == max_id
    # Touching boundary between max_id and 2 is eroded to 0
    assert eroded[1, 3, 5] == 0
    assert eroded[1, 3, 6] == 0


def test_seg_erosion_instance_preserves_negative_ignore_with_int32_max():
    """Negative ignore labels survive erosion intact even when max positive ID is int32 max."""
    seg = np.full((3, 7, 7), -1, dtype=np.int32)
    seg[:, 2:5, 2:5] = np.iinfo(np.int32).max

    eroded = seg_erosion_instance(seg, tsz_h=1)
    assert eroded.dtype == np.int32
    assert (eroded[seg < 0] == -1).all()
    assert eroded[1, 3, 3] == np.iinfo(np.int32).max
