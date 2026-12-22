"""Euclidean and signed distance transforms backed by C++ multi-threaded ``edt``."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import cc3d
import fastremap
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from skimage.filters import gaussian
from skimage.morphology import ball, disk
from skimage.morphology import erosion as _binary_erosion

from .bbox_processor import BBoxInstanceProcessor, BBoxProcessorConfig
from .quantize import energy_quantize

try:
    import edt as _cpp_edt
except ImportError:
    _cpp_edt = None

try:
    import fill_voids as _fill_voids
except ImportError:
    _fill_voids = None

__all__ = [
    "edt_semantic",
    "edt_instance",
    "distance_transform",
    "smooth_edge",
    "signed_distance_transform",
]


def _fast_edt(
    mask: np.ndarray,
    resolution: Sequence[float],
    *,
    black_border: bool = False,
    parallel: int = 0,
) -> np.ndarray:
    """Compute exact 2D/3D EDT using C++ ``edt.edt`` when available, else SciPy."""
    aniso = tuple(float(r) for r in resolution[: mask.ndim])
    if _cpp_edt is not None and mask.ndim in (2, 3) and mask.size > 0:
        arr = np.ascontiguousarray(mask.view(np.uint8) if mask.dtype == np.bool_ else mask)
        if black_border or not (arr != 0).all():
            return _cpp_edt.edt(arr, anisotropy=aniso, black_border=black_border, parallel=parallel)
    return distance_transform_edt(mask, sampling=aniso).astype(np.float32)


def _has_potential_enclosed_hole(label: np.ndarray) -> bool:
    """Return True if any 0-component or non-zero 4/6-component could be enclosed.

    When False, every component of ``label != A`` reaches the volume border for every
    instance ``A``, so ``binary_fill_holes(label == A) == (label == A)`` identically.
    """
    bg = label == 0
    conn = 4 if label.ndim == 2 else 6
    if label.ndim == 2:
        border_slices: tuple[tuple[slice, ...], ...] = (
            (slice(0, 1), slice(None)),
            (slice(-1, None), slice(None)),
            (slice(None), slice(0, 1)),
            (slice(None), slice(-1, None)),
        )
    else:
        border_slices = (
            (slice(0, 1), slice(None), slice(None)),
            (slice(-1, None), slice(None), slice(None)),
            (slice(None), slice(0, 1), slice(None)),
            (slice(None), slice(-1, None), slice(None)),
            (slice(None), slice(None), slice(0, 1)),
            (slice(None), slice(None), slice(-1, None)),
        )

    if bg.any():
        bg_cc = cc3d.connected_components(bg, connectivity=conn)
        n_bg = int(bg_cc.max())
        if n_bg == 1:
            if not any(bg[s].any() for s in border_slices):
                return True
        else:
            seen_bg: set[int] = set()
            for s in border_slices:
                seen_bg.update(int(v) for v in fastremap.unique(bg_cc[s]) if v > 0)
            if len(seen_bg) < n_bg:
                return True

    fg_cc = cc3d.connected_components(label, connectivity=conn)
    n_fg = int(fg_cc.max())
    if n_fg == 0:
        return False
    touches: np.ndarray = np.zeros(n_fg + 1, dtype=bool)
    touches[0] = True
    for s in border_slices:
        touches[fg_cc[s]] = True
    if bg.any():
        for ax in range(label.ndim):
            sl0 = [slice(None)] * label.ndim
            sl1 = [slice(None)] * label.ndim
            sl0[ax], sl1[ax] = slice(None, -1), slice(1, None)
            t0, t1 = tuple(sl0), tuple(sl1)
            touches[fg_cc[t1][bg[t0]]] = True
            touches[fg_cc[t0][bg[t1]]] = True
    return not bool(touches.all())


def _edt_semantic_single(
    label: np.ndarray,
    resolution: Sequence[float],
    alpha_fore: float,
    alpha_back: float,
) -> np.ndarray:
    fg = label != 0
    if fg.all():
        return np.full(label.shape, np.tanh(np.float32(5.0)), dtype=np.float32)
    if not fg.any():
        return np.full(label.shape, np.tanh(np.float32(-5.0)), dtype=np.float32)

    if _cpp_edt is not None and label.ndim in (2, 3):
        # Single-pass 2-label EDT: label 1 = background, label 2 = foreground.
        # Distance from label 2 to != 2 is exact foreground EDT; from label 1 to != 1
        # is exact background EDT.
        two = np.ascontiguousarray(fg).view(np.uint8) + np.uint8(1)
        aniso = tuple(float(r) for r in resolution[: label.ndim])
        dist = _cpp_edt.edt(two, anisotropy=aniso, black_border=False, parallel=0)
        scale = np.array(
            [np.float32(-1.0 / alpha_back), np.float32(1.0 / alpha_fore)], dtype=np.float32
        )
        dist *= scale[np.ascontiguousarray(fg).view(np.uint8)]
        np.tanh(dist, out=dist)
        return dist

    fore_edt = _fast_edt(fg, resolution, black_border=False) / np.float32(alpha_fore)
    back_edt = _fast_edt(~fg, resolution, black_border=False) / np.float32(alpha_back)
    return np.tanh(fore_edt - back_edt)


def edt_semantic(
    label: np.ndarray,
    mode: str = "2d",
    alpha_fore: float = 8.0,
    alpha_back: float = 50.0,
    resolution: Tuple[float, ...] | None = None,
):
    """Euclidean distance transform (DT or EDT) for binary semantic mask."""
    if mode not in ("2d", "3d"):
        raise ValueError(f"mode must be '2d' or '3d', got {mode!r}")
    do_2d = label.ndim == 2

    if resolution is None:
        resolution = (1.0, 1.0) if (mode == "2d" or do_2d) else (1.0, 1.0, 1.0)
    elif mode == "2d" and not do_2d and len(resolution) == 3:
        resolution = resolution[-2:]

    if mode == "3d" or do_2d:
        return _edt_semantic_single(label, resolution, alpha_fore, alpha_back)

    out = np.empty(label.shape, dtype=np.float32)
    for i in range(label.shape[0]):
        out[i] = _edt_semantic_single(label[i], resolution, alpha_fore, alpha_back)
    return out


def edt_instance(
    label: np.ndarray,
    mode: str = "2d",
    quantize: bool = False,
    resolution: Tuple[float, ...] = (1.0, 1.0, 1.0),
    padding: bool = False,
    erosion: int = 0,
    bg_value: float = -1.0,
):
    if mode not in ("2d", "3d"):
        raise ValueError(f"mode must be '2d' or '3d', got {mode!r}")
    if mode == "3d":
        vol_distance = distance_transform(
            label, resolution=resolution, padding=padding, erosion=erosion, bg_value=bg_value
        )
        return energy_quantize(vol_distance) if quantize else vol_distance

    vol_distance = np.full(label.shape, bg_value, dtype=np.float32)
    res_2d = resolution[-2:] if len(resolution) >= 2 else (1.0, 1.0)
    for i in range(label.shape[0]):
        vol_distance[i] = distance_transform(
            label[i],
            bg_value=bg_value,
            padding=padding,
            resolution=res_2d,
            erosion=erosion,
        )
    return energy_quantize(vol_distance) if quantize else vol_distance


def _multilabel_distance_transform(
    arr: np.ndarray,
    res: Tuple[float, ...],
    *,
    relabel: bool,
    padding: bool,
    bg_value: float,
    eps: float,
) -> Optional[np.ndarray]:
    if _cpp_edt is None or arr.ndim not in (2, 3):
        return None
    if (not padding) and (not (arr == 0).any()) and (arr.min() == arr.max()):
        return None
    if _has_potential_enclosed_hole(arr):
        return None

    if relabel:
        work = cc3d.connected_components(arr, connectivity=8 if arr.ndim == 2 else 26)
    else:
        has_neg = arr.dtype.kind == "i" and int(arr.min()) < 0
        clean = np.where(arr > 0, arr, 0) if has_neg else arr
        if int(clean.max()) > max(clean.size, 65536):
            work, _ = fastremap.renumber(clean, preserve_zero=True, in_place=False)
        else:
            work = np.ascontiguousarray(clean)

    n_labels = int(work.max())
    if n_labels == 0:
        return np.full(arr.shape, bg_value, dtype=np.float32)
    if not padding and n_labels == 1 and not (work == 0).any():
        return None

    dist = _cpp_edt.edt(work, anisotropy=res, black_border=padding, parallel=0)
    st = cc3d.statistics(work)
    bb = st["bounding_boxes"]
    vc = st["voxel_counts"]
    max_per: np.ndarray = np.zeros(len(bb), dtype=np.float32)
    for lbl_id in range(1, len(bb)):
        if vc[lbl_id]:
            sl = bb[lbl_id]
            max_per[lbl_id] = dist[sl].max(where=(work[sl] == lbl_id), initial=0.0)
    valid_lbl = max_per >= eps
    valid_lbl[0] = False
    inv_max: np.ndarray = np.zeros(len(bb), dtype=np.float32)
    inv_max[valid_lbl] = np.float32(1.0) / (max_per[valid_lbl] + np.float32(eps))
    dist *= inv_max[work]
    if bg_value != 0.0:
        if (valid_lbl[1:] | (vc[1:] == 0)).all():
            dist[work == 0] = np.float32(bg_value)
        else:
            dist[~valid_lbl[work]] = np.float32(bg_value)
    return dist


def distance_transform(
    label: np.ndarray,
    bg_value: float = -1.0,
    relabel: bool = True,
    padding: bool = False,
    resolution: Tuple[float, ...] = (1.0, 1.0),
    erosion: int = 0,
):
    """Normalized per-instance Euclidean distance transform (2D or 3D).

    Uses single-pass C++ multi-label ``edt.edt`` when ``erosion == 0`` and no
    enclosed background holes are present, falling back to per-instance bbox
    hole-filling/erosion otherwise.
    """
    eps = 1e-6
    arr = np.asarray(label)
    if arr.dtype == np.bool_:
        arr = arr.view(np.uint8)
    if arr.size == 0 or not (arr > 0).any():
        return np.full(arr.shape, bg_value, dtype=np.float32)

    if len(resolution) < arr.ndim:
        resolution = tuple(resolution) + (1.0,) * (arr.ndim - len(resolution))
    res = tuple(float(r) for r in resolution[: arr.ndim])

    if erosion == 0:
        fast = _multilabel_distance_transform(
            arr, res, relabel=relabel, padding=padding, bg_value=bg_value, eps=eps
        )
        if fast is not None:
            return fast

    config = BBoxProcessorConfig(
        bg_value=bg_value,
        relabel=relabel,
        padding=padding,
        pad_size=2,
        bbox_relax=1,
        combine_mode="max",
    )
    footprint = (disk(erosion) if arr.ndim == 2 else ball(erosion)) if erosion > 0 else None

    def compute_instance_edt(
        label_crop: np.ndarray, instance_id: int, bbox: Tuple[slice, ...], context: Dict
    ) -> Optional[np.ndarray]:
        raw_mask = label_crop == instance_id
        mask = (
            _fill_voids.fill(raw_mask, in_place=False)
            if (_fill_voids is not None and raw_mask.ndim in (2, 3))
            else binary_fill_holes(raw_mask)
        )
        if context["footprint"] is not None:
            mask = _binary_erosion(mask, context["footprint"]).astype(bool, copy=False)
        if not mask.any():
            return None
        boundary_edt = _fast_edt(mask, context["resolution"], black_border=False, parallel=1)
        edt_max = float(boundary_edt.max())
        if edt_max < eps:
            return None
        energy = boundary_edt / np.float32(edt_max + eps)
        return energy * mask

    return BBoxInstanceProcessor(config).process(
        arr, compute_instance_edt, resolution=res, footprint=footprint
    )


def smooth_edge(binary, smooth_sigma: float = 2.0, smooth_threshold: float = 0.5):
    """Smooth the object contour."""
    for _ in range(2):
        binary = gaussian(binary, sigma=smooth_sigma, preserve_range=True)
        binary = (binary > smooth_threshold).astype(np.uint8)
    return binary


def signed_distance_transform(
    label: np.ndarray,
    resolution: Tuple[float, ...] = (1.0, 1.0, 1.0),
    alpha: float = 8.0,
) -> np.ndarray:
    """Compute smooth signed distance transform in [-1, 1] using C++ ``edt``."""
    if label.ndim == 2:
        resolution = resolution[-2:] if len(resolution) > 2 else resolution
    elif label.ndim == 3:
        resolution = resolution if len(resolution) == 3 else (1.0, 1.0, 1.0)

    fg = label > 0
    if not fg.any():
        return -np.ones(label.shape, dtype=np.float32)
    bg = label == 0
    if not bg.any():
        return np.ones(label.shape, dtype=np.float32)

    has_neg = label.dtype.kind == "i" and int(label.min()) < 0
    if _cpp_edt is not None and label.ndim in (2, 3) and not has_neg:
        two = np.ascontiguousarray(fg).view(np.uint8) + np.uint8(1)
        aniso = tuple(float(r) for r in resolution[: label.ndim])
        dist = _cpp_edt.edt(two, anisotropy=aniso, black_border=False, parallel=0)
        dist *= np.float32(1.0 / alpha)
        dist[~fg] = -dist[~fg]
        np.tanh(dist, out=dist)
        return dist

    foreground_edt = _fast_edt(fg, resolution, black_border=False)
    background_edt = _fast_edt(bg, resolution, black_border=False)
    sdt = np.where(fg, foreground_edt, -background_edt)
    return np.tanh(sdt / np.float32(alpha)).astype(np.float32)
