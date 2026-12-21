"""Oracle transformations used to report attainable segmentation ceilings."""

from __future__ import annotations

import numpy as np

from .segmentation_numpy import _gt_seg_counts

__all__ = ["oracle_merge_segmentation"]

# Voxels relabeled at once: bounds the scratch memory whatever the volume size.
_RELABEL_PIECE_VOXELS = 1 << 21


def oracle_merge_segmentation(seg: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Relabel each predicted fragment to its majority-overlap ground-truth ID.

    Works from the (gt, seg) voxel-count table and relabels in slabs along axis 0, so
    the uint32 result is the only volume-sized array and sparse IDs cost nothing.
    """
    seg = np.asarray(seg)
    gt = np.asarray(gt)
    if seg.shape != gt.shape:
        raise ValueError(f"prediction/ground-truth shape mismatch: {seg.shape} vs {gt.shape}")

    gt_ids, pred_ids, counts, _ = _gt_seg_counts(seg, gt)
    fragments = np.unique(pred_ids)

    # Per fragment, the ground-truth ID with the largest overlap (the smallest on a tie).
    overlap = (gt_ids != 0) & (pred_ids != 0)
    order = np.lexsort((gt_ids[overlap], -counts[overlap], pred_ids[overlap]))
    matched, first = np.unique(pred_ids[overlap][order], return_index=True)
    matched_gt = gt_ids[overlap][order][first]

    # A fragment on background only gets a fresh ID above the ground truth: one more for
    # every unmatched integer up to its own ID, as when filling a dense lookup table.
    unmatched_below = fragments.astype(np.uint64) - np.searchsorted(matched, fragments).astype(
        np.uint64
    )
    new_ids = (unmatched_below + np.uint64(int(gt_ids.max()) + 1)).astype(np.uint32)
    new_ids[np.searchsorted(fragments, matched)] = matched_gt.astype(np.uint32)
    new_ids[fragments == 0] = 0

    result = np.empty(seg.shape, np.uint32)
    slab_depth = max(1, _RELABEL_PIECE_VOXELS // max(1, seg[0].size))
    for z in range(0, seg.shape[0], slab_depth):
        result[z : z + slab_depth] = new_ids[np.searchsorted(fragments, seg[z : z + slab_depth])]
    return result
