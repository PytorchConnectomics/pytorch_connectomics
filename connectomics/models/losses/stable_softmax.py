"""Numerically stable softmax, log-softmax, and cross-entropy primitives.

Implements the fixes from Barron, Gnanapragasam, and Tschannen (2026),
*"A Fix for Softmax and Cross-Entropy"* (``arXiv:2610.31642``):

1. **Softmax Collapse**: Standard max-shifted softmax/log-softmax adds tiny
   exponentials to ``1.0`` (``1 + exp(-m)``) and subtracts probabilities near
   ``1.0`` from ``1.0``, causing target-class gradients to collapse to ``0.0``
   past precision cliffs (~5.5 in ``bfloat16``, ~16.6 in ``float32``, ~36.7 in
   ``float64``) while non-target gradients remain positive (breaking zero-sum
   gradients). Isolating the single maximum logit, computing margins via
   ``logsumexp`` over the non-max logits, and formulating outputs/gradients with
   ``softplus`` and ``sigmoid(-m)`` preserves accurate, zero-sum gradients down
   to floating-point underflow.

2. **Softmax Cancellation**: Computing student and teacher probabilities
   separately and subtracting ``q - p`` causes catastrophic cancellation and
   spurious non-zero gradients even when student and teacher logits are
   identical. Formulating logit-to-logit cross-entropy and KL divergence using
   centered logit differences, ``expm1``, ``log1p``, and zero-sum projection
   eliminates ghost gradients and preserves accuracy for near-equal distributions.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_dim(dim: int, ndim: int) -> int:
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], "
            f"but got {dim})"
        )
    return dim


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """Use fp32 for internal reductions on half/bf16 (matching ATen), native for fp32/fp64."""
    if dtype in (torch.bfloat16, torch.float16):
        return torch.float32
    return dtype


def _split_max_and_margin(
    logits: torch.Tensor,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Isolate a single max logit per slice and compute its margin over remaining logits.

    Using ``argmax`` guarantees exactly one element is masked even when multiple
    classes tie at the maximum value.
    """
    num_classes = logits.shape[dim]
    if num_classes == 0:
        raise ValueError(f"Expected non-empty class dimension along dim={dim}, got size 0")

    idx = logits.argmax(dim=dim, keepdim=True)
    z_max = logits.gather(dim, idx)
    is_max = torch.zeros_like(logits, dtype=torch.bool).scatter_(dim, idx, True)

    if num_classes == 1:
        neg_inf = torch.full_like(z_max, float("-inf"))
        pos_inf = torch.full_like(z_max, float("inf"))
        return is_max, z_max, neg_inf, pos_inf, torch.zeros_like(logits)

    z_other = logits.masked_fill(is_max, float("-inf"))
    other_max = z_other.amax(dim=dim, keepdim=True)
    all_neg_inf = torch.isneginf(other_max)
    safe_other_max = torch.where(all_neg_inf, torch.zeros_like(other_max), other_max)
    other_shifted = (z_other - safe_other_max).masked_fill(is_max | all_neg_inf, float("-inf"))
    other_exp = torch.exp(other_shifted)
    other_sum = other_exp.sum(dim=dim, keepdim=True)
    lse_other = torch.where(all_neg_inf, other_max, safe_other_max + torch.log(other_sum))
    margin = z_max - lse_other
    cond_p_other = torch.where(
        is_max | all_neg_inf,
        torch.zeros_like(logits),
        other_exp / other_sum,
    )
    return is_max, z_max, lse_other, margin, cond_p_other


def _stable_log_softmax_components(
    logits: torch.Tensor,
    dim: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute collapse-free log_probs, probs, and max-split components along ``dim``."""
    is_max, z_max, lse_other, margin, cond_p_other = _split_max_and_margin(logits, dim)
    sp_neg = F.softplus(-margin)
    non_max_pos = (logits - z_max) - sp_neg
    non_max_neg = (logits - lse_other) - F.softplus(margin)
    non_max = torch.where(margin >= 0, non_max_pos, non_max_neg)
    log_probs = torch.where(is_max, -sp_neg, non_max)

    one_minus_pmax = torch.sigmoid(-margin)
    p_max = torch.sigmoid(margin)
    p_other = one_minus_pmax * cond_p_other
    probs = torch.where(is_max, p_max, p_other)
    return log_probs, probs, is_max, p_max, one_minus_pmax, p_other


class _StableLogSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, dim: int) -> torch.Tensor:
        orig_dtype = logits.dtype
        work_dtype = _compute_dtype(orig_dtype)
        z = logits if work_dtype == orig_dtype else logits.to(work_dtype)

        is_max, z_max, lse_other, margin, cond_p_other = _split_max_and_margin(z, dim)
        sp_neg = F.softplus(-margin)
        non_max_pos = (z - z_max) - sp_neg
        non_max_neg = (z - lse_other) - F.softplus(margin)
        non_max = torch.where(margin >= 0, non_max_pos, non_max_neg)
        out = torch.where(is_max, -sp_neg, non_max)
        ctx.dim = dim
        ctx.orig_dtype = orig_dtype
        ctx.work_dtype = work_dtype
        ctx.save_for_backward(is_max, margin, cond_p_other)
        return out if work_dtype == orig_dtype else out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        is_max, margin, cond_p_other = ctx.saved_tensors
        dim = ctx.dim
        orig_dtype = ctx.orig_dtype
        work_dtype = ctx.work_dtype
        g_out = grad_out if grad_out.dtype == work_dtype else grad_out.to(work_dtype)

        one_minus_pmax = torch.sigmoid(-margin)
        p_max = torch.sigmoid(margin)
        p_other = one_minus_pmax * cond_p_other
        p_other_sum = p_other.sum(dim=dim, keepdim=True)

        g_max = g_out.masked_fill(~is_max, 0).sum(dim=dim, keepdim=True)
        g_other_sum = g_out.masked_fill(is_max, 0).sum(dim=dim, keepdim=True)
        g_total = g_max + g_other_sum

        grad_other = g_out - p_other * g_total
        grad_max = p_other_sum * g_max - p_max * g_other_sum
        grad_logits = torch.where(is_max, grad_max, grad_other)
        if work_dtype != orig_dtype:
            grad_logits = grad_logits.to(orig_dtype)
        return grad_logits, None


class _StableSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, dim: int) -> torch.Tensor:
        orig_dtype = logits.dtype
        work_dtype = _compute_dtype(orig_dtype)
        z = logits if work_dtype == orig_dtype else logits.to(work_dtype)

        is_max, _z_max, _lse_other, margin, cond_p_other = _split_max_and_margin(z, dim)
        one_minus_pmax = torch.sigmoid(-margin)
        p_max = torch.sigmoid(margin)
        p_other = one_minus_pmax * cond_p_other
        out = torch.where(is_max, p_max, p_other)
        ctx.dim = dim
        ctx.orig_dtype = orig_dtype
        ctx.work_dtype = work_dtype
        ctx.save_for_backward(is_max, p_max, p_other)
        return out if work_dtype == orig_dtype else out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        is_max, p_max, p_other = ctx.saved_tensors
        dim = ctx.dim
        orig_dtype = ctx.orig_dtype
        work_dtype = ctx.work_dtype
        g_out = grad_out if grad_out.dtype == work_dtype else grad_out.to(work_dtype)

        g_max = g_out.masked_fill(~is_max, 0).sum(dim=dim, keepdim=True)
        delta = (g_out - g_max).masked_fill(is_max, 0)
        mean_delta = (p_other * delta).sum(dim=dim, keepdim=True)
        grad_other = p_other * (delta - mean_delta)
        grad_max = -p_max * mean_delta
        grad_logits = torch.where(is_max, grad_max, grad_other)
        if work_dtype != orig_dtype:
            grad_logits = grad_logits.to(orig_dtype)
        return grad_logits, None


class _StableCrossEntropyWithLogitsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        dim: int,
        kl_divergence: bool,
    ) -> torch.Tensor:
        orig_student_dtype = student_logits.dtype
        orig_teacher_dtype = teacher_logits.dtype
        work_dtype = _compute_dtype(torch.promote_types(orig_student_dtype, orig_teacher_dtype))
        z_s = student_logits if orig_student_dtype == work_dtype else student_logits.to(work_dtype)
        z_t = teacher_logits if orig_teacher_dtype == work_dtype else teacher_logits.to(work_dtype)

        log_q, q, is_max_q, q_max, one_minus_qmax, _q_other = _stable_log_softmax_components(
            z_s, dim
        )
        log_p, p, is_max_p, p_max, _one_minus_pmax, p_other = _stable_log_softmax_components(
            z_t, dim
        )

        # Center logit difference under teacher distribution p; exact 0 when z_s == z_t + c.
        delta = z_s - z_t
        delta_ref = delta.masked_fill(~is_max_p, 0).sum(dim=dim, keepdim=True)
        delta_shifted = (delta - delta_ref).masked_fill(is_max_p, 0)
        mean_delta = (p_other * delta_shifted).sum(dim=dim, keepdim=True)
        d = delta_shifted - mean_delta

        small_d = d.abs().amax(dim=dim, keepdim=True) < 1.0
        d_safe = torch.where(small_d, d, torch.zeros_like(d))
        p_expm1_d = (p * torch.expm1(d_safe)).sum(dim=dim, keepdim=True)
        kl_small = torch.log1p(p_expm1_d.clamp_min(0.0))
        s_small = d_safe - kl_small
        s_large = log_q - log_p
        s = torch.where(small_d, s_small, s_large)

        if kl_divergence:
            kl_large = (p * (log_p - log_q)).sum(dim=dim, keepdim=True)
            loss = torch.where(small_d, kl_small, kl_large).squeeze(dim)
        else:
            loss = -(p * log_q).sum(dim=dim)

        ctx.dim = dim
        ctx.kl_divergence = kl_divergence
        ctx.orig_student_dtype = orig_student_dtype
        ctx.orig_teacher_dtype = orig_teacher_dtype
        ctx.work_dtype = work_dtype
        ctx.save_for_backward(
            p,
            q,
            s,
            log_q,
            is_max_q,
            q_max,
            one_minus_qmax,
            is_max_p,
            p_max,
            p_other,
        )
        return loss if work_dtype == orig_student_dtype else loss.to(orig_student_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            p,
            q,
            s,
            log_q,
            is_max_q,
            q_max,
            one_minus_qmax,
            is_max_p,
            p_max,
            p_other,
        ) = ctx.saved_tensors
        dim = ctx.dim
        work_dtype = ctx.work_dtype
        g_out = grad_out if grad_out.dtype == work_dtype else grad_out.to(work_dtype)
        grad_out_exp = g_out.unsqueeze(dim)

        grad_student = None
        if ctx.needs_input_grad[0]:
            small_s = s.abs() < 1.0
            s_safe = torch.where(small_s, s, torch.zeros_like(s))
            u = torch.where(small_s, p * torch.expm1(s_safe), q - p)

            # Zero-sum projection without softmax collapse at the student argmax.
            u_max = u.masked_fill(~is_max_q, 0).sum(dim=dim, keepdim=True)
            u_other_sum = u.masked_fill(is_max_q, 0).sum(dim=dim, keepdim=True)
            u_total = u_max + u_other_sum
            g_other = u - q * u_total
            g_max = one_minus_qmax * u_max - q_max * u_other_sum
            grad_student = grad_out_exp * torch.where(is_max_q, g_max, g_other)
            if work_dtype != ctx.orig_student_dtype:
                grad_student = grad_student.to(ctx.orig_student_dtype)

        grad_teacher = None
        if ctx.needs_input_grad[1]:
            v = -s if ctx.kl_divergence else -log_q
            v_max = v.masked_fill(~is_max_p, 0).sum(dim=dim, keepdim=True)
            dv = (v - v_max).masked_fill(is_max_p, 0)
            mean_dv = (p_other * dv).sum(dim=dim, keepdim=True)
            gt_other = p_other * (dv - mean_dv)
            gt_max = -p_max * mean_dv
            grad_teacher = grad_out_exp * torch.where(is_max_p, gt_max, gt_other)
            if work_dtype != ctx.orig_teacher_dtype:
                grad_teacher = grad_teacher.to(ctx.orig_teacher_dtype)

        return grad_student, grad_teacher, None, None


def stable_log_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Collapse-free log-softmax along ``dim`` (Barron et al., 2026)."""
    if logits.ndim == 0:
        raise ValueError("stable_log_softmax requires a tensor with at least 1 dimension")
    norm_dim = _normalize_dim(dim, logits.ndim)
    return _StableLogSoftmaxFn.apply(logits, norm_dim)


def stable_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Collapse-free softmax along ``dim`` with exact zero-sum gradients (Barron et al., 2026)."""
    if logits.ndim == 0:
        raise ValueError("stable_softmax requires a tensor with at least 1 dimension")
    norm_dim = _normalize_dim(dim, logits.ndim)
    return _StableSoftmaxFn.apply(logits, norm_dim)


def _reduce_loss(
    per_elem: torch.Tensor,
    reduction: str,
    denom: Optional[torch.Tensor] = None,
    *,
    anchor: torch.Tensor,
) -> torch.Tensor:
    acc_dtype = torch.promote_types(per_elem.dtype, torch.float32)
    if reduction == "none":
        return per_elem
    if reduction == "sum":
        return per_elem.sum(dtype=acc_dtype).to(dtype=per_elem.dtype)
    if reduction == "mean":
        if denom is None:
            if per_elem.numel() == 0:
                return (anchor * 0.0).sum()
            return per_elem.mean(dtype=acc_dtype).to(dtype=per_elem.dtype)
        denom_f = denom.to(dtype=acc_dtype)
        if float(denom_f.item()) <= 0.0:
            return (anchor * 0.0).sum()
        return (per_elem.sum(dtype=acc_dtype) / denom_f).to(dtype=per_elem.dtype)
    raise ValueError(f"Unsupported reduction: {reduction!r}. Expected 'none', 'mean', or 'sum'.")


def stable_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    weight: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
    dim: Optional[int] = None,
) -> torch.Tensor:
    """Collapse-free cross-entropy loss matching ``F.cross_entropy`` semantics.

    Supports both hard class-index targets (shape ``logits.shape`` without class
    dim ``dim``) and soft probability targets (same shape as ``logits``), along
    with class ``weight``, ``ignore_index``, ``label_smoothing``, and ``reduction``.
    """
    if logits.ndim == 0:
        raise ValueError("stable_cross_entropy requires logits with at least 1 dimension")
    if not (0.0 <= label_smoothing <= 1.0):
        raise ValueError(f"label_smoothing must be in [0.0, 1.0], got {label_smoothing}")

    class_dim = _normalize_dim(0 if logits.ndim == 1 else 1 if dim is None else dim, logits.ndim)
    num_classes = logits.shape[class_dim]

    weight_1d: Optional[torch.Tensor] = None
    weight_broadcast: Optional[torch.Tensor] = None
    if weight is not None:
        weight_1d = torch.as_tensor(weight, device=logits.device, dtype=logits.dtype)
        if weight_1d.ndim != 1 or weight_1d.shape[0] != num_classes:
            raise ValueError(
                f"weight must be a 1D tensor of length {num_classes}, got shape "
                f"{tuple(weight_1d.shape)}"
            )
        view_shape = [1] * logits.ndim
        view_shape[class_dim] = num_classes
        weight_broadcast = weight_1d.view(*view_shape)

    log_probs = stable_log_softmax(logits, dim=class_dim)

    # Soft probability targets (same shape as logits)
    if target.ndim == logits.ndim:
        if target.shape != logits.shape:
            raise ValueError(
                f"Soft target shape {tuple(target.shape)} must match logits shape "
                f"{tuple(logits.shape)}"
            )
        probs = target.to(device=logits.device, dtype=logits.dtype)
        if label_smoothing > 0.0:
            probs = probs * (1.0 - label_smoothing) + label_smoothing / float(num_classes)
        if weight_broadcast is not None:
            per_elem = -(probs * log_probs * weight_broadcast).sum(dim=class_dim)
        else:
            per_elem = -(probs * log_probs).sum(dim=class_dim)
        return _reduce_loss(per_elem, reduction, anchor=logits)

    # Hard class-index targets (logits shape without class_dim)
    expected_target_shape = logits.shape[:class_dim] + logits.shape[class_dim + 1 :]
    if target.shape != expected_target_shape:
        raise ValueError(
            f"Hard target shape {tuple(target.shape)} does not match expected "
            f"{tuple(expected_target_shape)} for logits shape {tuple(logits.shape)} "
            f"and dim={class_dim}"
        )

    target_long = target.to(device=logits.device, dtype=torch.long)
    valid = target_long != ignore_index
    safe_target = torch.where(valid, target_long, torch.zeros_like(target_long))
    valid_mask = valid.to(dtype=logits.dtype)
    acc_dtype = torch.promote_types(logits.dtype, torch.float32)

    nll = -log_probs.gather(class_dim, safe_target.unsqueeze(class_dim)).squeeze(class_dim)

    if weight_1d is not None:
        assert weight_broadcast is not None
        sample_weight = weight_1d[safe_target] * valid_mask
        nll_weighted = nll * sample_weight
        if label_smoothing > 0.0:
            smooth_loss = -(log_probs * weight_broadcast).sum(dim=class_dim) / float(num_classes)
            smooth_loss = smooth_loss * valid_mask
            per_elem = (1.0 - label_smoothing) * nll_weighted + label_smoothing * smooth_loss
        else:
            per_elem = nll_weighted
        denom = sample_weight.sum(dtype=acc_dtype)
    else:
        nll_masked = nll * valid_mask
        if label_smoothing > 0.0:
            smooth_loss = -log_probs.mean(dim=class_dim) * valid_mask
            per_elem = (1.0 - label_smoothing) * nll_masked + label_smoothing * smooth_loss
        else:
            per_elem = nll_masked
        denom = valid_mask.sum(dtype=acc_dtype)

    return _reduce_loss(per_elem, reduction, denom=denom, anchor=logits)


def stable_cross_entropy_with_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    dim: int = 1,
    reduction: str = "mean",
    temperature: float = 1.0,
    kl_divergence: bool = False,
) -> torch.Tensor:
    """Cancellation-free soft-target cross-entropy or KL divergence from logits.

    Computes ``H(softmax(teacher/T), softmax(student/T))`` (or ``KL(...)`` when
    ``kl_divergence=True``) while avoiding softmax collapse and cancellation
    (Barron et al., 2026). Produces exact ``0.0`` student gradients whenever
    ``student_logits == teacher_logits + const``.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student_logits shape {tuple(student_logits.shape)} must match "
            f"teacher_logits shape {tuple(teacher_logits.shape)}"
        )
    if student_logits.ndim == 0:
        raise ValueError("stable_cross_entropy_with_logits requires at least 1 dimension")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    norm_dim = _normalize_dim(dim, student_logits.ndim)
    z_s = student_logits if temperature == 1.0 else student_logits / temperature
    z_t = teacher_logits if temperature == 1.0 else teacher_logits / temperature
    per_elem = _StableCrossEntropyWithLogitsFn.apply(z_s, z_t, norm_dim, bool(kl_divergence))
    return _reduce_loss(per_elem, reduction, anchor=student_logits)


class LogitCrossEntropyLoss(nn.Module):
    """Cancellation-free logit-to-logit cross-entropy / KL divergence loss module."""

    def __init__(
        self,
        *,
        dim: int = 1,
        reduction: str = "mean",
        temperature: float = 1.0,
        kl_divergence: bool = False,
        detach_target: bool = True,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(
                f"Unsupported reduction: {reduction!r}. Expected 'none', 'mean', or 'sum'."
            )
        self.dim = int(dim)
        self.reduction = reduction
        self.temperature = float(temperature)
        self.kl_divergence = bool(kl_divergence)
        self.detach_target = bool(detach_target)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        teacher = target.detach() if self.detach_target else target
        return stable_cross_entropy_with_logits(
            input,
            teacher,
            dim=self.dim,
            reduction=self.reduction,
            temperature=self.temperature,
            kl_divergence=self.kl_divergence,
        )


__all__ = [
    "LogitCrossEntropyLoss",
    "stable_cross_entropy",
    "stable_cross_entropy_with_logits",
    "stable_log_softmax",
    "stable_softmax",
]
