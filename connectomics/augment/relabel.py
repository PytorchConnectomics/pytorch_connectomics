"""CPU patch-local label relabeling and GPU image normalization.

Designed so DataLoader workers do almost zero work:
1. Crop raw image + integer label (+ optional mask) from RAM or Zarr.
2. Call ``relabel_patch_local`` on CPU if label IDs may exceed float32's exact
   integer range (2^24 = 16,777,216) — e.g. 64-bit MICrONS IDs.
3. Transfer compact tensors (e.g. uint8 image + int32 label) to GPU and run
   ``normalize_image_gpu`` + GPU augmentations + GPU target generation.
"""

from __future__ import annotations

import math

import numpy as np
import torch

# Maximum integer represented exactly in IEEE-754 float32 (2^24).
FLOAT32_EXACT_INT_MAX = 16_777_216

# Canonical sqrt_aligned_u8_v1 / u10_v1 codec constants (connectomics/data/normalization/codec.py).
_ALIGNED_CODEC_KNEE = 0.25
_ALIGNED_CODEC_R_MAX = 32.0
_ALIGNED_SQRT_KNEE = math.sqrt(_ALIGNED_CODEC_KNEE)
_ALIGNED_SQRT_SPAN = math.sqrt(_ALIGNED_CODEC_R_MAX + _ALIGNED_CODEC_KNEE) - _ALIGNED_SQRT_KNEE


def relabel_patch_local(
    seg: np.ndarray,
    *,
    max_exact_id: int = FLOAT32_EXACT_INT_MAX,
) -> np.ndarray:
    """Remap positive segment IDs in a single patch into ``int32`` ``[1..K]``.

    Semantics preserved identically:
    - ``0`` stays ``0`` (background)
    - ``< 0`` (e.g. ``-1`` unlabeled/ignore sentinel) stays ``-1``
    - Every distinct positive instance ID maps bijectively to a distinct ID in
      ``1..K`` (with ``K <= seg.size``).

    Fast-path: if ``seg`` is already an integer array whose values lie in
    ``[-1, max_exact_id]``, no relabeling is performed and only a cheap view or
    ``int32`` cast is returned.
    """
    arr = np.asarray(seg)
    if arr.size == 0:
        return arr.astype(np.int32, copy=False)

    if np.issubdtype(arr.dtype, np.unsignedinteger):
        hi = int(arr.max())
        if hi <= max_exact_id:
            return arr.astype(np.int32, copy=False)
        pos = arr > 0
        if not np.any(pos):
            return np.zeros(arr.shape, dtype=np.int32)
        uniq, inv = np.unique(arr[pos], return_inverse=True)
        out_dtype = np.int32 if len(uniq) <= max_exact_id else np.int64
        out = np.zeros(arr.shape, dtype=out_dtype)
        out[pos] = (inv + 1).astype(out_dtype, copy=False)
        return out

    if np.issubdtype(arr.dtype, np.integer):
        lo = int(arr.min())
        hi = int(arr.max())
        if lo >= -1 and hi <= max_exact_id:
            return arr.astype(np.int32, copy=False)
        pos = arr > 0
        if not np.any(pos):
            out = np.zeros(arr.shape, dtype=np.int32)
            if lo < 0:
                out[arr < 0] = -1
            return out
        uniq, inv = np.unique(arr[pos], return_inverse=True)
        out_dtype = np.int32 if len(uniq) <= max_exact_id else np.int64
        out = np.zeros(arr.shape, dtype=out_dtype)
        if lo < 0:
            out[arr < 0] = -1
        out[pos] = (inv + 1).astype(out_dtype, copy=False)
        return out

    raise TypeError(f"relabel_patch_local expects an integer array, got dtype={arr.dtype}")


def normalize_image_gpu(
    image: torch.Tensor,
    mode: str = "0-1",
    *,
    clip_percentile_low: float = 0.0,
    clip_percentile_high: float = 1.0,
    channelwise: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Normalize a ``(B, C, D, H, W)`` image tensor on GPU (or CPU) to float32.

    Supports all standard PyTC ``data.image_transform.normalize`` modes:
    - ``"none"``: cast to float32 only
    - ``"0-1"``: min-max scale to ``[0, 1]`` (or divide by 255 for uint8 / 65535 for uint16 when no clipping)
    - ``"normal"`` / ``"zscore"``: zero-mean unit-std per sample (or per channel)
    - ``"divide-K"``: divide by ``float(K)`` (e.g. ``"divide-255"``)
    - ``"aligned-u8"`` / ``"aligned-u10"``: decode fixed sqrt aligned codes into ``[0, 1]``
    """
    norm_mode = str(mode or "none").strip().lower()

    if norm_mode == "none":
        return image.float()

    if norm_mode in ("aligned-u8", "aligned-u10"):
        levels = 255.0 if norm_mode == "aligned-u8" else 1023.0
        # Exact canonical sqrt_aligned_{u8,u10}_v1 decode_model_input formula:
        # root = sqrt(A) + code * (sqrt(R_MAX + A) - sqrt(A)) / levels
        # r / R_MAX = clip((root^2 - A) / R_MAX, 0, 1)
        root = _ALIGNED_SQRT_KNEE + image.float() * (_ALIGNED_SQRT_SPAN / levels)
        return ((root * root - _ALIGNED_CODEC_KNEE) / _ALIGNED_CODEC_R_MAX).clamp(0.0, 1.0)

    x = image.float()
    reduce_dims = (2, 3, 4) if channelwise else (1, 2, 3, 4)

    if clip_percentile_low > 0.0 or clip_percentile_high < 1.0:
        flat = x.flatten(2) if channelwise else x.flatten(1)
        lo_q = torch.quantile(flat, clip_percentile_low, dim=-1, keepdim=True)
        hi_q = torch.quantile(flat, clip_percentile_high, dim=-1, keepdim=True)
        view_shape = (x.shape[0], x.shape[1], 1, 1, 1) if channelwise else (x.shape[0], 1, 1, 1, 1)
        x = x.clamp(min=lo_q.view(view_shape), max=hi_q.view(view_shape))

    if norm_mode.startswith("divide-"):
        denom = float(norm_mode.split("-", 1)[1])
        if denom <= 0:
            raise ValueError(f"Invalid divide-K normalization mode: {mode!r}")
        return x / denom

    if norm_mode == "0-1":
        # Match canonical PyTC min-max normalization regardless of input dtype.
        # Constant inputs (hi - lo < eps) are preserved unchanged, matching canonical behavior.
        lo = x.amin(dim=reduce_dims, keepdim=True)
        hi = x.amax(dim=reduce_dims, keepdim=True)
        span = hi - lo
        nonconst = span >= eps
        return torch.where(nonconst, (x - lo) / span.clamp_min(eps), x)

    if norm_mode in ("normal", "zscore"):
        mean = x.mean(dim=reduce_dims, keepdim=True)
        std = x.std(dim=reduce_dims, keepdim=True, unbiased=False)
        nonconst = std >= eps
        return torch.where(nonconst, (x - mean) / std.clamp_min(eps), x)

    raise ValueError(f"Unsupported GPU normalization mode: {mode!r}")


__all__ = [
    "FLOAT32_EXACT_INT_MAX",
    "normalize_image_gpu",
    "relabel_patch_local",
]
