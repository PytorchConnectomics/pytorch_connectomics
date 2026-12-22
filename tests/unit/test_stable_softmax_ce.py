"""Tests for Barron et al. (2026) softmax and cross-entropy numerical fixes."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from connectomics.models.architectures.dual_view_mednext import ReliabilityGate3d
from connectomics.models.losses import (
    LogitCrossEntropyLoss,
    SoftClDiceLoss,
    create_loss,
    get_loss_metadata,
    get_loss_metadata_for_module,
    list_available_losses,
    stable_cross_entropy,
    stable_cross_entropy_with_logits,
    stable_log_softmax,
    stable_softmax,
)
from connectomics.models.losses.losses import CrossEntropyLossWrapper
from connectomics.models.losses.overlap import DiceCELoss


@pytest.mark.parametrize(
    "shape,dim", [((6,), 0), ((4, 5), 1), ((2, 4, 3, 3), 1), ((2, 3, 2, 3, 4), 1)]
)
def test_well_conditioned_matches_pytorch_forward_and_backward(shape, dim):
    torch.manual_seed(42)
    x_ref = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    x_fix = x_ref.detach().clone().requires_grad_(True)
    upstream = torch.randn(shape, dtype=torch.float64)

    y_ref = F.log_softmax(x_ref, dim=dim)
    y_fix = stable_log_softmax(x_fix, dim=dim)
    torch.testing.assert_close(y_fix, y_ref, rtol=1e-12, atol=1e-12)
    (y_ref * upstream).sum().backward()
    (y_fix * upstream).sum().backward()
    torch.testing.assert_close(x_fix.grad, x_ref.grad, rtol=1e-12, atol=1e-12)

    x_ref2 = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    x_fix2 = x_ref2.detach().clone().requires_grad_(True)
    p_ref = F.softmax(x_ref2, dim=dim)
    p_fix = stable_softmax(x_fix2, dim=dim)
    torch.testing.assert_close(p_fix, p_ref, rtol=1e-12, atol=1e-12)
    (p_ref * upstream).sum().backward()
    (p_fix * upstream).sum().backward()
    torch.testing.assert_close(x_fix2.grad, x_ref2.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("use_weight", [False, True])
def test_stable_cross_entropy_hard_targets_matches_pytorch(
    reduction: str,
    label_smoothing: float,
    use_weight: bool,
):
    torch.manual_seed(7)
    logits_ref = torch.randn(3, 4, 2, 3, 3, dtype=torch.float64, requires_grad=True)
    logits_fix = logits_ref.detach().clone().requires_grad_(True)
    target = torch.randint(0, 4, (3, 2, 3, 3))
    target[0, 0, 0, 0] = -100
    target[2, 1, 2, 1] = -100
    weight = torch.tensor([0.5, 1.5, 2.0, 0.75], dtype=torch.float64) if use_weight else None

    loss_ref = F.cross_entropy(
        logits_ref,
        target,
        weight=weight,
        ignore_index=-100,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )
    loss_fix = stable_cross_entropy(
        logits_fix,
        target,
        weight=weight,
        ignore_index=-100,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )
    torch.testing.assert_close(loss_fix, loss_ref, rtol=1e-12, atol=1e-12)

    loss_ref.sum().backward()
    loss_fix.sum().backward()
    torch.testing.assert_close(logits_fix.grad, logits_ref.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("use_weight", [False, True])
def test_stable_cross_entropy_soft_targets_matches_pytorch(
    label_smoothing: float,
    use_weight: bool,
):
    torch.manual_seed(11)
    logits_ref = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    logits_fix = logits_ref.detach().clone().requires_grad_(True)
    probs = torch.softmax(torch.randn(2, 3, 4, 4, dtype=torch.float64), dim=1)
    weight = torch.tensor([0.8, 1.2, 2.0], dtype=torch.float64) if use_weight else None

    loss_ref = F.cross_entropy(
        logits_ref,
        probs,
        weight=weight,
        label_smoothing=label_smoothing,
    )
    loss_fix = stable_cross_entropy(
        logits_fix,
        probs,
        weight=weight,
        label_smoothing=label_smoothing,
    )
    torch.testing.assert_close(loss_fix, loss_ref, rtol=1e-12, atol=1e-12)
    loss_ref.backward()
    loss_fix.backward()
    torch.testing.assert_close(logits_fix.grad, logits_ref.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "dtype,margin,sum_tol,grad_rtol",
    [
        (torch.bfloat16, 8.0, 1e-2, 2e-2),
        (torch.bfloat16, 25.0, 1e-2, 2e-2),
        (torch.float32, 18.0, 1e-6, 1e-5),
        (torch.float32, 40.0, 1e-6, 1e-5),
        (torch.float64, 38.0, 1e-14, 1e-12),
    ],
)
def test_fixes_softmax_collapse_past_precision_cliff(
    dtype: torch.dtype,
    margin: float,
    sum_tol: float,
    grad_rtol: float,
):
    """Target gradient must stay accurate and zero-sum past the bf16/fp32/fp64 cliffs."""
    # Exact float64 oracle computed analytically via margin m = z_0 - logsumexp(z_1, z_2)
    z_oracle = torch.tensor([[margin, 0.0, -1.0]], dtype=torch.float64)
    lse_other = torch.logsumexp(z_oracle[:, 1:], dim=1, keepdim=True)
    exact_m = z_oracle[:, :1] - lse_other
    exact_g0 = -torch.sigmoid(-exact_m).item()

    # Confirm standard PyTorch collapses to 0.0 past each precision cliff
    z_std = torch.tensor([[margin, 0.0, -1.0]], dtype=dtype, requires_grad=True)
    F.cross_entropy(z_std, torch.tensor([0])).backward()
    assert z_std.grad is not None
    assert z_std.grad[0, 0].item() == 0.0

    # Fixed cross-entropy retains exact target gradient and zero-sum invariant
    z_fix = torch.tensor([[margin, 0.0, -1.0]], dtype=dtype, requires_grad=True)
    loss = stable_cross_entropy(z_fix, torch.tensor([0]))
    assert loss.item() > 0.0
    loss.backward()
    assert z_fix.grad is not None
    assert z_fix.grad[0, 0].item() < 0.0
    assert z_fix.grad[0, 0].item() == pytest.approx(exact_g0, rel=grad_rtol)
    grad64 = z_fix.grad.double()
    rel_sum = abs(grad64.sum().item()) / grad64.abs().sum().item()
    assert rel_sum <= sum_tol


@pytest.mark.parametrize(
    "dtype,margin,tol",
    [
        (torch.bfloat16, 10.0, 1e-2),
        (torch.float32, 20.0, 1e-6),
        (torch.float64, 40.0, 1e-14),
    ],
)
def test_stable_softmax_jacobian_rows_sum_to_zero_past_cliff(
    dtype: torch.dtype,
    margin: float,
    tol: float,
):
    """Every row of the softmax Jacobian must sum to zero without target collapse."""
    base = torch.tensor([margin, 0.0, -1.0, -2.0], dtype=dtype)
    for row in range(base.numel()):
        z = base.clone().detach().requires_grad_(True)
        p = stable_softmax(z, dim=0)
        p[row].backward()
        assert z.grad is not None
        assert torch.isfinite(z.grad).all()
        if row == 0:
            # Diagonal entry d(p_0)/d(z_0) = p_0 * (1 - p_0) > 0 (standard F.softmax gives 0.0)
            assert z.grad[0].item() > 0.0
        grad64 = z.grad.double()
        scale = max(grad64.abs().sum().item(), 1e-45)
        assert abs(grad64.sum().item()) / scale <= tol


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("shift", [0.0, 50.0])
@pytest.mark.parametrize("kl_divergence", [False, True])
def test_fixes_softmax_cancellation_zero_ghost_gradient(
    dtype: torch.dtype,
    shift: float,
    kl_divergence: bool,
):
    """Identical distributions (up to additive shift) must produce exact 0.0 gradient."""
    teacher = torch.tensor([[12.0, 2.0, -3.0, 0.5]], dtype=dtype)
    student = (teacher + shift).clone().detach().requires_grad_(True)

    loss = stable_cross_entropy_with_logits(
        student,
        teacher,
        dim=1,
        kl_divergence=kl_divergence,
    )
    if kl_divergence:
        assert loss.item() == 0.0
    loss.backward()
    assert student.grad is not None
    assert torch.equal(student.grad, torch.zeros_like(student.grad))


def test_fixes_softmax_cancellation_near_equal_confident_logits():
    """Near-equal confident logits retain accurate gradients where standard subtraction fails."""
    teacher64 = torch.tensor([[18.0, 1.0, -2.0]], dtype=torch.float64)
    eps64 = torch.tensor([[0.0, 1e-5, -2e-5]], dtype=torch.float64)
    student64 = (teacher64 + eps64).requires_grad_(True)
    stable_cross_entropy_with_logits(student64, teacher64, dim=1, kl_divergence=True).backward()
    assert student64.grad is not None
    ref_grad = student64.grad.clone()

    # Standard implementation suffers 100% error on class 0 (collapses to 0.0)
    teacher32 = teacher64.float()
    student32_std = (teacher64 + eps64).float().detach().requires_grad_(True)
    (-(F.softmax(teacher32, dim=1) * F.log_softmax(student32_std, dim=1)).sum()).backward()
    assert student32_std.grad is not None
    assert student32_std.grad[0, 0].item() == 0.0

    # Fixed implementation matches float64 oracle closely and stays zero-sum
    student32_fix = (teacher64 + eps64).float().detach().requires_grad_(True)
    stable_cross_entropy_with_logits(student32_fix, teacher32, dim=1, kl_divergence=True).backward()
    assert student32_fix.grad is not None
    rel_err = (
        (student32_fix.grad.double() - ref_grad).abs() / ref_grad.abs().clamp_min(1e-30)
    ).max()
    assert rel_err.item() < 5e-3
    assert abs(student32_fix.grad.sum().item()) / student32_fix.grad.abs().sum().item() < 1e-6


def test_edge_cases_ties_single_class_neg_inf_and_all_ignored():
    # Single class (K=1): log_softmax=0, softmax=1, finite zero grad
    z1 = torch.tensor([[7.0], [-3.0]], dtype=torch.float32, requires_grad=True)
    lp1 = stable_log_softmax(z1, dim=1)
    p1 = stable_softmax(z1, dim=1)
    assert torch.all(lp1 == 0.0)
    assert torch.all(p1 == 1.0)
    (lp1.sum() + p1.sum()).backward()
    assert z1.grad is not None
    assert torch.all(z1.grad == 0.0)

    # Tied maxima
    z_tie = torch.tensor(
        [[20.0, 20.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    lp_tie = stable_log_softmax(z_tie, dim=1)
    torch.testing.assert_close(lp_tie, F.log_softmax(z_tie.detach(), dim=1), rtol=1e-12, atol=1e-12)
    lp_tie[:, 0].sum().backward()
    assert z_tie.grad is not None
    assert torch.isfinite(z_tie.grad).all()
    assert z_tie.grad.sum(dim=1).abs().max().item() < 1e-12

    # Non-max logits equal to -inf
    z_inf = torch.tensor(
        [[5.0, float("-inf"), float("-inf")]], dtype=torch.float32, requires_grad=True
    )
    lp_inf = stable_log_softmax(z_inf, dim=1)
    assert lp_inf[0, 0].item() == 0.0
    assert torch.isneginf(lp_inf[0, 1])
    lp_inf[0, 0].backward()
    assert z_inf.grad is not None
    assert torch.isfinite(z_inf.grad).all()

    # All-ignored hard target batch returns autograd-connected 0.0 without NaN
    z_ign = torch.randn(2, 3, 4, 4, requires_grad=True)
    t_ign = torch.full((2, 4, 4), -100, dtype=torch.long)
    loss_ign = stable_cross_entropy(z_ign, t_ign, ignore_index=-100)
    assert loss_ign.item() == 0.0
    loss_ign.backward()
    assert z_ign.grad is not None
    assert torch.all(z_ign.grad == 0.0)


def test_autograd_gradcheck_float64():
    z = torch.tensor(
        [[12.0, 0.0, -2.0], [4.0, 4.0, 1.0], [-5.0, -5.0, -5.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(
        lambda x: stable_log_softmax(x, dim=1),
        (z,),
        eps=1e-6,
        atol=1e-6,
    )
    assert torch.autograd.gradcheck(
        lambda x: stable_softmax(x, dim=1),
        (z,),
        eps=1e-6,
        atol=1e-6,
    )

    zs = torch.tensor([[2.0, -1.0, 0.5], [8.0, 7.5, -1.0]], dtype=torch.float64, requires_grad=True)
    zt = torch.tensor([[1.8, -0.7, 0.3], [8.0, 7.6, -1.2]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: stable_cross_entropy_with_logits(a, b, dim=1, kl_divergence=False),
        (zs, zt),
        eps=1e-6,
        atol=1e-6,
    )
    assert torch.autograd.gradcheck(
        lambda a, b: stable_cross_entropy_with_logits(a, b, dim=1, kl_divergence=True),
        (zs, zt),
        eps=1e-6,
        atol=1e-6,
    )


def test_wired_loss_modules_and_dual_view_fusion():
    # 1. CrossEntropyLossWrapper via registry (5D [B, 1, D, H, W] class-index + high margin)
    ce = create_loss("CrossEntropyLoss", weight=[1.0, 2.0, 1.5])
    assert isinstance(ce, CrossEntropyLossWrapper)
    assert get_loss_metadata("CrossEntropyLoss").target_kind == "class_index"
    logits_3d = torch.zeros(1, 3, 2, 2, 2, dtype=torch.float32)
    logits_3d[:, 0] = 20.0
    logits_3d[:, 1] = 0.0
    logits_3d[:, 2] = -1.0
    logits_3d.requires_grad_(True)
    target_3d = torch.zeros(1, 1, 2, 2, 2, dtype=torch.long)
    ce(logits_3d, target_3d).backward()
    assert logits_3d.grad is not None
    assert (logits_3d.grad[:, 0] < 0.0).all()

    # 2. DiceCELoss via registry keeps DiceCELoss isinstance & uses stable CE + softmax
    dice_ce = create_loss("DiceCELoss", to_onehot_y=True, softmax=True)
    assert isinstance(dice_ce, DiceCELoss)
    assert isinstance(dice_ce.cross_entropy, CrossEntropyLossWrapper)
    assert get_loss_metadata_for_module(dice_ce).name == "DiceCELoss"
    logits_dc = logits_3d.detach().clone().requires_grad_(True)
    dice_ce(logits_dc, target_3d).backward()
    assert logits_dc.grad is not None
    assert torch.isfinite(logits_dc.grad).all()
    assert (logits_dc.grad[:, 0] < 0.0).all()

    # 3. LogitCrossEntropyLoss via registry
    assert "LogitCrossEntropyLoss" in list_available_losses()
    lce = create_loss("LogitCrossEntropyLoss", temperature=2.0, kl_divergence=True)
    assert isinstance(lce, LogitCrossEntropyLoss)
    teacher = torch.tensor([[10.0, 1.0, -2.0]], dtype=torch.float32)
    student = (teacher + 5.0).clone().detach().requires_grad_(True)
    loss_lce = lce(student, teacher)
    assert loss_lce.item() == 0.0
    loss_lce.backward()
    assert student.grad is not None
    assert torch.equal(student.grad, torch.zeros_like(student.grad))

    # 4. SoftClDiceLoss(softmax=True) and ReliabilityGate3d run cleanly with stable_softmax
    cldice = SoftClDiceLoss(softmax=True, num_iters=2)
    pred_cl = torch.randn(1, 2, 5, 5, 5, requires_grad=True)
    tgt_cl = torch.randint(0, 2, (1, 1, 5, 5, 5))
    cldice(pred_cl, tgt_cl).backward()
    assert pred_cl.grad is not None
    assert torch.isfinite(pred_cl.grad).all()

    fusion = ReliabilityGate3d(channels=4)
    left = torch.randn(1, 4, 4, 4, 4, requires_grad=True)
    right = torch.randn(1, 4, 4, 4, 4, requires_grad=True)
    fused = fusion(left, right)
    fused.sum().backward()
    assert left.grad is not None and right.grad is not None
    assert torch.isfinite(left.grad).all() and torch.isfinite(right.grad).all()
