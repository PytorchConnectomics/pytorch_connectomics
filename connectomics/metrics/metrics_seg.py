"""
Segmentation metrics entrypoints.

This module re-exports numpy/scipy implementations from `segmentation_numpy`
and provides lightweight torchmetrics-compatible wrappers for online evaluation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torchmetrics

from .segmentation_numpy import (
    instance_matching,
    instance_matching_simple,
    matching_criteria,
    voi,
)

if TYPE_CHECKING:
    from .segmentation_numpy import adapted_rand as adapted_rand


def __getattr__(name: str):
    if name == "adapted_rand":
        from .segmentation_numpy import adapted_rand as _adapted_rand

        globals()["adapted_rand"] = _adapted_rand
        return _adapted_rand
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "adapted_rand",
    "instance_matching",
    "instance_matching_simple",
    "matching_criteria",
    "AdaptedRandError",
    "VariationOfInformation",
    "InstanceAccuracy",
    "InstanceAccuracySimple",
    "BinaryOverlap",
]


def _mark_updated(metric: torchmetrics.Metric) -> None:
    """Do what the torchmetrics ``update`` wrapper does, for the direct-accumulate methods.

    ``update_scores`` / ``update_counts`` bypass that wrapper, so without this a ``compute()``
    result cached before the call would be returned again afterwards.
    """
    metric._computed = None
    metric._update_count += 1


class AdaptedRandError(torchmetrics.Metric):
    """
    Torchmetrics-style wrapper around the numpy-based adapted Rand implementation.

    This wrapper lets us accumulate scores during Lightning `test_step` without
    manual numpy<->torch conversions in the training loop.

    Args:
        return_all_stats: If True, also compute and return precision and recall
        dist_sync_on_step: Whether to sync across distributed processes on each step
    """

    full_state_update: bool = False

    def __init__(
        self,
        return_all_stats: bool = False,
        dist_sync_on_step: bool = False,
        sync_on_compute: bool = True,
    ) -> None:
        super().__init__(
            dist_sync_on_step=dist_sync_on_step,
            sync_on_compute=sync_on_compute,
        )
        self.return_all_stats = return_all_stats

        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

        if return_all_stats:
            self.add_state("total_precision", default=torch.tensor(0.0), dist_reduce_fx="sum")
            self.add_state("total_recall", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        from .segmentation_numpy import adapted_rand as _adapted_rand

        # Move to CPU and numpy for the underlying implementation
        preds_np = preds.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()

        self.update_scores(*_adapted_rand(preds_np, target_np, all_stats=True))

    def update_scores(self, are: float, precision: float, recall: float) -> None:
        """Accumulate one volume's already-computed scores."""
        _mark_updated(self)
        self.total += float(are)
        if self.return_all_stats:
            self.total_precision += float(precision)
            self.total_recall += float(recall)
        self.count += 1

    def compute(self) -> torch.Tensor:
        if self.count == 0:
            if self.return_all_stats:
                return {
                    "adapted_rand_error": torch.tensor(0.0, device=self.total.device),
                    "adapted_rand_precision": torch.tensor(0.0, device=self.total.device),
                    "adapted_rand_recall": torch.tensor(0.0, device=self.total.device),
                }
            return torch.tensor(0.0, device=self.total.device)

        if self.return_all_stats:
            return {
                "adapted_rand_error": self.total / self.count,
                "adapted_rand_precision": self.total_precision / self.count,
                "adapted_rand_recall": self.total_recall / self.count,
            }
        return self.total / self.count


class VariationOfInformation(torchmetrics.Metric):
    """
    Torchmetrics-style wrapper around the numpy-based VOI implementation.

    VOI (Variation of Information) measures the information-theoretic distance
    between two clusterings. It decomposes into:
    - VOI Split (H(X|Y)): Over-segmentation error (false splits)
    - VOI Merge (H(Y|X)): Under-segmentation error (false merges)

    Lower values are better (0 = perfect match).

    This wrapper lets us accumulate scores during Lightning `test_step` without
    manual numpy<->torch conversions in the training loop.
    """

    full_state_update: bool = False

    def __init__(
        self,
        dist_sync_on_step: bool = False,
        sync_on_compute: bool = True,
    ) -> None:
        super().__init__(
            dist_sync_on_step=dist_sync_on_step,
            sync_on_compute=sync_on_compute,
        )
        self.add_state("split_total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("merge_total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        # Move to CPU and numpy for the underlying implementation
        preds_np = preds.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        self.update_scores(*voi(preds_np, target_np))

    def update_scores(self, split: float, merge: float) -> None:
        """Accumulate one volume's already-computed scores."""
        _mark_updated(self)
        self.split_total += float(split)
        self.merge_total += float(merge)
        self.count += 1

    def compute(self) -> torch.Tensor:
        """Return total VOI (split + merge)."""
        if self.count == 0:
            return torch.tensor(0.0, device=self.split_total.device)
        split_avg = self.split_total / self.count
        merge_avg = self.merge_total / self.count
        return split_avg + merge_avg

    def compute_split(self) -> torch.Tensor:
        """Return VOI split (over-segmentation error)."""
        if self.count == 0:
            return torch.tensor(0.0, device=self.split_total.device)
        return self.split_total / self.count

    def compute_merge(self) -> torch.Tensor:
        """Return VOI merge (under-segmentation error)."""
        if self.count == 0:
            return torch.tensor(0.0, device=self.merge_total.device)
        return self.merge_total / self.count


class InstanceAccuracy(torchmetrics.Metric):
    """
    Torchmetrics-style wrapper around instance_matching for instance-level accuracy.

    Instance accuracy measures the fraction of correctly detected instances:
        accuracy = TP / (TP + FP + FN)

    Where:
    - TP (True Positives): Number of GT instances correctly matched to predictions
    - FP (False Positives): Number of predicted instances not matched to GT
    - FN (False Negatives): Number of GT instances not matched to predictions

    Matching is based on IoU threshold (default 0.5).

    Higher values are better (1.0 = perfect detection).

    This wrapper lets us accumulate scores during Lightning `test_step` without
    manual numpy<->torch conversions in the training loop.
    """

    full_state_update: bool = False

    def __init__(
        self,
        thresh: float = 0.5,
        criterion: str = "iou",
        dist_sync_on_step: bool = False,
        sync_on_compute: bool = True,
    ) -> None:
        super().__init__(
            dist_sync_on_step=dist_sync_on_step,
            sync_on_compute=sync_on_compute,
        )
        self.thresh = thresh
        self.criterion = criterion
        self.add_state("tp_total", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("fp_total", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("fn_total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        # Move to CPU and numpy for the underlying implementation
        preds_np = preds.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        stats = instance_matching(target_np, preds_np, thresh=self.thresh, criterion=self.criterion)
        self.update_counts(stats["tp"], stats["fp"], stats["fn"])

    def update_counts(self, tp: int, fp: int, fn: int) -> None:
        """Accumulate one volume's already-computed match counts."""
        _mark_updated(self)
        self.tp_total += int(tp)
        self.fp_total += int(fp)
        self.fn_total += int(fn)

    def compute(self) -> torch.Tensor:
        """Return instance-level accuracy: TP / (TP + FP + FN)."""
        denom = self.tp_total + self.fp_total + self.fn_total
        if denom == 0:
            return torch.tensor(0.0, device=self.tp_total.device)
        return self.tp_total.float() / denom.float()


class InstanceAccuracySimple(torchmetrics.Metric):
    """
    Torchmetrics-style wrapper for relaxed instance-level accuracy (NO Hungarian matching).

    WARNING: This is a RELAXED metric for debugging/analysis only, NOT for benchmark ranking.
    Unlike InstanceAccuracy, this does NOT use optimal bipartite matching.

    Simple counting approach:
        - Count all (GT, Pred) pairs with IoU >= threshold as TP
        - fp = n_pred - tp
        - fn = n_true - tp
        - accuracy = tp / (tp + fp + fn)

    This metric is useful for:
    - Quick debugging and sanity checks
    - Understanding raw overlap statistics
    - Comparing with strict Hungarian-based metrics

    Higher values are better (1.0 = perfect detection).

    This wrapper lets us accumulate scores during Lightning `test_step` without
    manual numpy<->torch conversions in the training loop.
    """

    full_state_update: bool = False

    def __init__(
        self,
        thresh: float = 0.5,
        criterion: str = "iou",
        dist_sync_on_step: bool = False,
        sync_on_compute: bool = True,
    ) -> None:
        super().__init__(
            dist_sync_on_step=dist_sync_on_step,
            sync_on_compute=sync_on_compute,
        )
        self.thresh = thresh
        self.criterion = criterion
        self.add_state("tp_total", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("fp_total", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("fn_total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        # Move to CPU and numpy for the underlying implementation
        preds_np = preds.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        stats = instance_matching_simple(
            target_np, preds_np, thresh=self.thresh, criterion=self.criterion
        )
        self.update_counts(stats["tp"], stats["fp"], stats["fn"])

    def update_counts(self, tp: int, fp: int, fn: int) -> None:
        """Accumulate one volume's already-computed match counts."""
        _mark_updated(self)
        self.tp_total += int(tp)
        self.fp_total += int(fp)
        self.fn_total += int(fn)

    def compute(self) -> torch.Tensor:
        """Return relaxed instance-level accuracy: TP / (TP + FP + FN)."""
        denom = self.tp_total + self.fp_total + self.fn_total
        if denom == 0:
            return torch.tensor(0.0, device=self.tp_total.device)
        return self.tp_total.float() / denom.float()

    def compute_precision(self) -> torch.Tensor:
        """Return instance-level precision: TP / (TP + FP)."""
        denom = self.tp_total + self.fp_total
        if denom == 0:
            return torch.tensor(0.0, device=self.tp_total.device)
        return self.tp_total.float() / denom.float()

    def compute_recall(self) -> torch.Tensor:
        """Return instance-level recall: TP / (TP + FN)."""
        denom = self.tp_total + self.fn_total
        if denom == 0:
            return torch.tensor(0.0, device=self.tp_total.device)
        return self.tp_total.float() / denom.float()

    def compute_f1(self) -> torch.Tensor:
        """Return instance-level F1: 2*TP / (2*TP + FP + FN)."""
        denom = 2 * self.tp_total + self.fp_total + self.fn_total
        if denom == 0:
            return torch.tensor(0.0, device=self.tp_total.device)
        return (2 * self.tp_total).float() / denom.float()


class BinaryOverlap(torchmetrics.Metric):
    """Jaccard, Dice or accuracy of binary masks, accumulated from voxel counts.

    Test-time evaluation counts TP/FP/FN/TN per volume in numpy and passes the counts here,
    so the aggregate is pooled over all voxels (as torchmetrics' binary metrics do) without
    the volumes ever becoming tensors.
    """

    full_state_update: bool = False

    def __init__(
        self,
        kind: str,
        dist_sync_on_step: bool = False,
        sync_on_compute: bool = True,
    ) -> None:
        super().__init__(
            dist_sync_on_step=dist_sync_on_step,
            sync_on_compute=sync_on_compute,
        )
        if kind not in ("jaccard", "dice", "accuracy"):
            raise ValueError(f"Unknown binary overlap metric: {kind!r}")
        self.kind = kind
        for name in ("tp_total", "fp_total", "fn_total", "tn_total"):
            self.add_state(name, default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        preds = preds.bool()
        target = target.bool()
        self.update_counts(
            int((preds & target).sum()),
            int((preds & ~target).sum()),
            int((~preds & target).sum()),
            int((~preds & ~target).sum()),
        )

    def update_counts(self, tp: int, fp: int, fn: int, tn: int) -> None:
        """Accumulate one volume's already-computed voxel counts."""
        _mark_updated(self)
        self.tp_total += int(tp)
        self.fp_total += int(fp)
        self.fn_total += int(fn)
        self.tn_total += int(tn)

    def compute(self) -> torch.Tensor:
        tp, fp, fn, tn = self.tp_total, self.fp_total, self.fn_total, self.tn_total
        if self.kind == "jaccard":
            numerator, denominator = tp, tp + fp + fn
        elif self.kind == "dice":
            numerator, denominator = 2 * tp, 2 * tp + fp + fn
        else:
            numerator, denominator = tp + tn, tp + fp + fn + tn
        if denominator == 0:
            return torch.tensor(0.0, device=tp.device)
        return numerator.float() / denominator.float()
