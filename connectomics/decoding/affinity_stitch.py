"""Seam equivalence rules shared by local and object-store affinity CC."""

import numpy as np

from ..utils.union_find import UnionFind


def union_face_pairs(
    uf: UnionFind,
    src_face: np.ndarray,
    dst_face: np.ndarray,
    seam_affinity: np.ndarray,
    *,
    min_contact: int,
) -> int:
    mask = seam_affinity & (src_face > 0) & (dst_face > 0) & (src_face != dst_face)
    if not mask.any():
        return 0
    pairs = np.stack([src_face[mask].ravel(), dst_face[mask].ravel()], axis=1).astype(
        np.uint64, copy=False
    )
    if pairs.size == 0:
        return 0
    unique_pairs, counts = np.unique(pairs, axis=0, return_counts=True)
    kept = unique_pairs[counts >= int(min_contact)]
    for a, b in kept:
        uf.union(int(a), int(b))
    return int(len(kept))


def globalize(labels: np.ndarray, offset: int) -> np.ndarray:
    """Shift chunk-local ids to global ids; background stays 0."""
    labels = labels.astype(np.uint64)
    labels[labels > 0] += np.uint64(offset)
    return labels
