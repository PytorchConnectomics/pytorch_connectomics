"""Shared label-overlap helpers for segmentation metrics/decoding."""

from __future__ import annotations

import numpy as np

_MAX_DENSE_BYTES = 32 << 20
_SLAB_VOXELS = 1 << 20


def compute_label_overlap(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute overlap matrix between two non-negative integer label arrays."""
    xa = np.asarray(x)
    ya = np.asarray(y)
    if xa.size != ya.size:
        raise ValueError(
            f"Label arrays must have the same flattened shape, got {(xa.size,)} vs {(ya.size,)}"
        )
    if xa.size == 0:
        return np.zeros((0, 0), dtype=np.uint64)

    nx = 1 + int(xa.max())
    ny = 1 + int(ya.max())
    table_bytes = nx * ny * 8
    if table_bytes <= _MAX_DENSE_BYTES and int(xa.min()) >= 0 and int(ya.min()) >= 0:
        total: np.ndarray = np.zeros(nx * ny, dtype=np.int64)
        # Iterate along axis 0 when shapes match to avoid copying non-contiguous views.
        if xa.shape == ya.shape and xa.ndim >= 2:
            plane = max(1, xa.size // xa.shape[0])
            step = max(1, _SLAB_VOXELS // plane)
            for i in range(0, xa.shape[0], step):
                xs = xa[i : i + step].reshape(-1).astype(np.int64, copy=False)
                ys = ya[i : i + step].reshape(-1).astype(np.int64, copy=False)
                total += np.bincount(xs * ny + ys, minlength=nx * ny)
        else:
            x_flat = xa.reshape(-1)
            y_flat = ya.reshape(-1)
            for i in range(0, x_flat.size, _SLAB_VOXELS):
                xs = x_flat[i : i + _SLAB_VOXELS].astype(np.int64, copy=False)
                ys = y_flat[i : i + _SLAB_VOXELS].astype(np.int64, copy=False)
                total += np.bincount(xs * ny + ys, minlength=nx * ny)
        return total.view(np.uint64).reshape(nx, ny)

    overlap: np.ndarray = np.zeros((nx, ny), dtype=np.uint64)
    np.add.at(overlap, (xa.ravel(), ya.ravel()), 1)
    return overlap


__all__ = ["compute_label_overlap"]
