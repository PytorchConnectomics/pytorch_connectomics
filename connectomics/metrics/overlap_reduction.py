"""Additive sufficient statistics for the PyTC Rand and VOI conventions."""

from __future__ import annotations

import numpy as np

from .segmentation_numpy import _gt_seg_counts


def overlap_rows(seg: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Rows are (kind, truth ID, prediction ID, count). Exclude truth background."""
    truth, pred, counts, _ = _gt_seg_counts(seg, gt)
    keep = truth != 0
    joint: np.ndarray = np.zeros((int(keep.sum()), 4), dtype=np.uint64)
    joint[:, 1] = truth[keep]
    joint[:, 2] = pred[keep]
    joint[:, 3] = counts[keep]
    truth_rows = joint.copy()
    truth_rows[:, 0] = 1
    truth_rows[:, 2] = 0
    pred_rows = joint.copy()
    pred_rows[:, 0] = 2
    pred_rows[:, 1] = 0
    return combine_rows(np.concatenate((joint, truth_rows, pred_rows)))


def combine_rows(rows: np.ndarray) -> np.ndarray:
    if not len(rows):
        return rows
    ordered = rows[np.lexsort(rows[:, :3].T)]
    changes = np.any(ordered[1:, :3] != ordered[:-1, :3], axis=1)
    starts = np.r_[0, np.flatnonzero(changes) + 1]
    result = ordered[starts]
    result[:, 3] = np.add.reduceat(ordered[:, 3], starts)
    return result


def overlap_statistics(rows: np.ndarray) -> np.ndarray:
    """Each key must be fully reduced before squaring or taking its logarithm."""
    kind, _, pred, counts = rows.T
    n = counts.astype(np.float64)
    entropy = np.bincount(kind.astype(int), weights=n * np.log2(n), minlength=3)
    # PyTC Rand treats predicted background as singletons with a 1/N weight.
    square = np.bincount(
        kind.astype(int), weights=np.where((kind == 1) | (pred != 0), n * n, 0), minlength=3
    )
    return np.r_[entropy, square, n[kind == 1].sum(), n[(kind == 2) & (pred == 0)].sum()]


def overlap_scores(stats: np.ndarray, voxels: int) -> dict[str, float]:
    joint, truth, pred, ab, a, b, foreground, missing = stats
    if not foreground:
        raise ValueError("Cannot evaluate a volume with no foreground truth labels.")
    adjustment = missing / voxels
    precision = (ab + adjustment) / (b + adjustment)
    recall = (ab + adjustment) / a
    return {
        "adapted_rand_error": float(1 - 2 * precision * recall / (precision + recall)),
        "adapted_rand_precision": float(precision),
        "adapted_rand_recall": float(recall),
        "voi_split": float((truth - joint) / foreground),
        "voi_merge": float((pred - joint) / foreground),
    }
