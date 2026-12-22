"""Per-channel class-balanced BCE loss with sync-free masked mean reduction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["PerChannelBCEWithLogitsLoss"]


class PerChannelBCEWithLogitsLoss(nn.Module):
    """BCE loss computed independently per channel with per-channel class balancing.

    Equivalent to summing C separate WeightedBCEWithLogitsLoss instances (one
    per output channel) but expressed as a single loss entry for config brevity.
    Matches the DeepEM per-edge loss structure where each affinity channel has
    its own class-balanced BCE.

    Args:
        auto_pos_weight: If True, compute per-channel pos_weight as
            min(n_neg / n_pos, max_pos_weight) from the current batch.
        max_pos_weight: Cap for auto pos_weight to avoid extreme values.
        reduction: Per-channel reduction before summing ('mean', 'sum', or 'none').
    """

    def __init__(
        self,
        auto_pos_weight: bool = True,
        max_pos_weight: float = 10.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.auto_pos_weight = auto_pos_weight
        self.max_pos_weight = max_pos_weight
        self.reduction = reduction

    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-channel BCE loss over logits ``[B, C, ...]``."""
        dims = (0, *range(2, target.ndim))
        size = target.numel() // target.shape[1]
        count_dtype = torch.int32 if size < 2**31 else torch.int64
        valid = None
        counts = None
        if weight is not None:
            mask = weight if weight.dtype == torch.bool else weight > 0
            valid = torch.broadcast_to(mask, target.shape)
            if self.auto_pos_weight or self.reduction == "mean":
                counts = valid.sum(dim=dims, dtype=count_dtype)

        pos_weight = None
        if self.auto_pos_weight:
            positive = target > 0
            if valid is not None:
                positive = positive & valid
            pos = positive.sum(dim=dims, dtype=count_dtype).float()
            neg = (counts.float() if counts is not None else float(size)) - pos
            ratio = (neg / pos.clamp_min(1)).clamp(max=self.max_pos_weight)
            pos_weight = torch.where(pos > 0, ratio, 1.0).to(input.dtype)
            pos_weight = pos_weight.view(1, -1, *([1] * (target.ndim - 2)))

        bce = F.binary_cross_entropy_with_logits(
            input, target, pos_weight=pos_weight, reduction="none"
        )
        if weight is not None and valid is not None:
            weighted = bce if weight.dtype == torch.bool else bce * weight
            bce = torch.where(valid, weighted, 0)

        if self.reduction == "none":
            return bce.sum(dim=1, keepdim=True)
        if self.reduction == "sum":
            return bce.sum()
        sums = bce.sum(dim=dims, dtype=torch.promote_types(bce.dtype, torch.float32))
        denom = counts.clamp_min(1) if counts is not None else max(size, 1)
        return (sums / denom).sum().to(bce.dtype)
