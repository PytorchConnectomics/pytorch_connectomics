"""Coarse axon / dendrite / glia calls for instance segments from physical geometry.

Every measurement is one vectorized pass over the label volume when ``edt`` is
available for isotropic or exact-rational spacings, so cost follows the volume
size rather than segment count or bounding boxes (the pure-SciPy non-dyadic
anisotropic fallback accelerates boundary and disconnected sparse segments and
otherwise scales with connected-component bounding boxes):

* a multi-label distance transform that leaves the volume faces open, so a
  neurite leaving the volume keeps its true radius;
* medial ("core") voxels of that transform, whose distance values are the local
  caliber: ``r_med_nm``, ``r_p90_nm`` and ``r_cv``;
* face counts for membrane area and for the area clipped by the volume faces;
* second moments for the equivalent box ``l1 >= l2 >= l3``.

The rules are deliberately conservative. Only segments that are big or long
enough are judged, and anything ambiguous is ``"abstain"``. A ``"glia"`` call
marks a segment as protected from correction; geometry alone cannot certify glia
identity, so callers holding an annotation should override ``cell_type`` with
``dataclasses.replace`` before running corrections.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from scipy import ndimage

__all__ = [
    "CELL_TYPES",
    "MorphCellTypeConfig",
    "SegmentMorphology",
    "classify_segments",
]

CELL_TYPES = ("axon", "dendrite", "glia", "abstain")

# Largest label for which a dense lookup table replaces sorting the volume.
_DENSE_ID_LIMIT = 1 << 24
# Voxels per z-slab while detecting core voxels (bounds temporary memory).
_SLAB_VOXELS = 1 << 24
# Local physical-ball (radius 3 * spacing.max()) covariance middle eigenvalue
# (in units of spacing.max()^2) distinguishing a 2D medial surface (~1.5-2.1)
# from a 1D medial curve, including wide anisotropic plateaus (<= 0.8).
_SHEET_RADIUS_NORM = 3.0
_SHEET_MIN_EIGVAL = 1.0
# Inter-decile range of a normal distribution in standard deviations.
_DECILE_SIGMAS = 2.563


def _check_int(name: str, value: Any, low: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {low}, got {value!r}")
    iv = int(value)
    if iv < low:
        raise ValueError(f"{name} must be an integer >= {low}, got {value!r}")
    return iv


def _check_real(name: str, value: Any, low: float = 0.0, high: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    if isinstance(value, np.floating) and value.dtype.newbyteorder("=") not in (
        np.float16,
        np.float32,
        np.float64,
    ):
        raise TypeError(
            f"{name} must have float16, float32, or float64 precision, got {value.dtype}"
        )
    try:
        fv = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    if fv < low or (high is not None and fv > high):
        bounds = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be in {bounds}, got {value!r}")
    return fv


def _sorted_prod3(spacing: np.ndarray) -> float:
    """Product of 3 spacings in sorted order, bit-identical across all axis permutations."""
    s0, s1, s2 = sorted(float(v) for v in spacing)
    return (s0 * s1) * s2


def _norm3_rows(arr: np.ndarray) -> np.ndarray:
    """Row-wise 3D Euclidean norm bit-identical across all 48 signed axis permutations."""
    sq = np.sort(np.asarray(arr, dtype=np.float64) ** 2, axis=1)
    return np.sqrt((sq[:, 0] + sq[:, 1]) + sq[:, 2])


def _norm3_vec(vec: np.ndarray) -> float:
    """3D Euclidean norm via Shewchuk summation, bit-identical across all 48 symmetries."""
    v = np.asarray(vec, dtype=np.float64)
    return math.sqrt(math.fsum((v * v).tolist()))


def _canonicalize_cov3(cov: np.ndarray) -> np.ndarray:
    """Canonicalize an ``(N, 3, 3)`` symmetric batch via signed permutations ``P M P^T``."""
    n = cov.shape[0]
    if n == 0:
        return cov
    out = cov.copy()
    a_abs = np.abs(out)
    neg_prod = (out[:, 0, 1] * out[:, 0, 2] * out[:, 1, 2]) < 0.0
    best_t: np.ndarray | None = None
    for p0, p1, p2 in (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    ):
        cand = np.stack(
            (
                out[:, p0, p0],
                out[:, p1, p1],
                out[:, p2, p2],
                a_abs[:, p0, p1],
                a_abs[:, p0, p2],
                np.where(neg_prod, -a_abs[:, p1, p2], a_abs[:, p1, p2]),
            ),
            axis=1,
        )
        if best_t is None:
            best_t = cand
        else:
            better = np.zeros(n, dtype=bool)
            tied = np.ones(n, dtype=bool)
            for col in range(6):
                gt = cand[:, col] > best_t[:, col]
                lt = cand[:, col] < best_t[:, col]
                better |= tied & gt
                tied &= ~(gt | lt)
            best_t = np.where(better[:, None], cand, best_t)
    assert best_t is not None
    out[:, 0, 0], out[:, 1, 1], out[:, 2, 2] = best_t[:, 0], best_t[:, 1], best_t[:, 2]
    out[:, 0, 1] = out[:, 1, 0] = best_t[:, 3]
    out[:, 0, 2] = out[:, 2, 0] = best_t[:, 4]
    out[:, 1, 2] = out[:, 2, 1] = best_t[:, 5]
    return out


def _volumes_um3(vol: _Volume) -> np.ndarray:
    """Segment volumes in um^3 shared by classification and error correction."""
    return (vol.counts * _sorted_prod3(vol.spacing)) / 1e9


@dataclass(frozen=True)
class MorphCellTypeConfig:
    """Eligibility and class thresholds in physical units.

    Caliber defaults follow cortical neuropil: unmyelinated axon shafts are
    roughly 0.1-0.25 um across and dendritic shafts 0.4 um or more, so the band
    between ``axon_max_radius_nm`` and ``dendrite_min_radius_nm`` abstains.
    """

    # Eligibility: big enough OR long enough.
    min_voxels: int = 100_000
    min_volume_um3: float | None = None  # replaces min_voxels when set
    min_extent_um: float = 2.0
    min_extent_voxels: int = 5_000
    min_core_voxels: int = 10
    # Heavily clipped stubs: mostly cut surface and short.
    border_stub_min_fraction: float = 0.3
    border_stub_max_extent_um: float = 3.0
    # Glia: medial surface, broad thin slab, or far more volume than one cable.
    glia_min_sheet_fraction: float = 0.5
    glia_min_flatness: float = 3.0
    glia_max_slab_elongation: float = 3.0
    glia_min_slab_fill: float = 0.5
    glia_max_slab_radius_nm: float = 100.0
    glia_min_tube_ratio: float = 6.0
    # Axon: thin, uniform-caliber cable(s).
    axon_max_radius_nm: float = 125.0
    axon_max_radius_cv: float = 0.4
    axon_min_aspect: float = 8.0
    axon_max_tube_ratio: float = 3.0
    axon_max_sheet_fraction: float = 0.2
    # Dendrite: thick shaft; caliber variation, taper and spines are allowed.
    dendrite_min_radius_nm: float = 200.0
    dendrite_min_aspect: float = 2.0
    dendrite_max_tube_ratio: float = 4.0

    def __post_init__(self) -> None:
        for name in ("min_voxels", "min_extent_voxels", "min_core_voxels"):
            object.__setattr__(self, name, _check_int(name, getattr(self, name), 1))
        for name in (
            "min_extent_um",
            "border_stub_max_extent_um",
            "glia_min_flatness",
            "glia_max_slab_elongation",
            "glia_min_slab_fill",
            "glia_max_slab_radius_nm",
            "glia_min_tube_ratio",
            "axon_max_radius_nm",
            "axon_max_radius_cv",
            "axon_min_aspect",
            "axon_max_tube_ratio",
            "dendrite_min_radius_nm",
            "dendrite_min_aspect",
            "dendrite_max_tube_ratio",
        ):
            object.__setattr__(self, name, _check_real(name, getattr(self, name), 0.0))
        if self.min_volume_um3 is not None:
            object.__setattr__(
                self, "min_volume_um3", _check_real("min_volume_um3", self.min_volume_um3, 0.0)
            )
        for name in (
            "border_stub_min_fraction",
            "glia_min_sheet_fraction",
            "axon_max_sheet_fraction",
        ):
            object.__setattr__(self, name, _check_real(name, getattr(self, name), 0.0, 1.0))
        if not 0 < self.axon_max_radius_nm <= self.dendrite_min_radius_nm:
            raise ValueError("Need 0 < axon_max_radius_nm <= dendrite_min_radius_nm")


@dataclass(frozen=True)
class SegmentMorphology:
    """Geometry and class of one segment; ``to_dict`` is JSON-serializable.

    ``extent_um`` is the physical bounding-box diagonal. ``l1_um >= l2_um >=
    l3_um`` are the sides of the box with the segment's second moments.
    ``r_*`` describe the distance-to-membrane at core voxels, i.e. local caliber;
    ``r_cv`` is the inter-decile spread over the median. ``sheet_fraction`` is the
    share of core voxels on a medial surface. ``tube_ratio`` divides the volume by
    one tube of the median caliber spanning the extent: about 1 for a single
    neurite, 2 for two crossing ones, far more for sheets and sponges. ``aspect``
    is the extent in calibers. Radius-derived fields are ``None`` without a core.
    """

    label: int
    cell_type: str
    reason: str
    eligible: bool
    voxels: int
    volume_um3: float
    extent_um: float
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    border_faces: int
    border_surface_fraction: float
    surface_um2: float
    svr_um_inv: float
    sphericity: float
    l1_um: float
    l2_um: float
    l3_um: float
    elongation: float
    flatness: float
    fill: float
    core_voxels: int
    r_med_nm: float | None
    r_p90_nm: float | None
    r_cv: float | None
    sheet_fraction: float | None
    tube_ratio: float | None
    aspect: float | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key, value in data.items():
            if isinstance(value, float):
                data[key] = round(value, 6 if key in ("volume_um3", "surface_um2") else 4)
        return data


@dataclass
class _Volume:
    """Shared intermediate state: compact labels plus the distance transform."""

    compact: np.ndarray  # int32, 0 = background, 1..n = segments
    ids: np.ndarray  # original label of each compact index; ids[0] == 0
    counts: np.ndarray
    objects: list
    spacing: np.ndarray  # nm, ZYX
    dist: np.ndarray | None = None  # float32 nm to the nearest other label

    @property
    def distance(self) -> np.ndarray:
        if self.dist is None:
            raise RuntimeError("The distance transform has not been computed")
        return self.dist


# --------------------------------------------------------------------- labels


_MIN_RESOLUTION_NM = 1e-6
_MAX_RESOLUTION_NM = 1e9
_MAX_ANISOTROPY_RATIO = 100.0


def _as_resolution(resolution: Any) -> np.ndarray:
    if isinstance(resolution, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            f"resolution must be a 3-sequence of positive real numbers, got {type(resolution).__name__}"
        )
    if isinstance(resolution, np.ndarray):
        if resolution.ndim != 1 or resolution.shape != (3,):
            raise ValueError(
                f"resolution must hold three finite positive values (nm, ZYX), got shape {resolution.shape}"
            )
        if (
            resolution.dtype == bool
            or not np.issubdtype(resolution.dtype, np.number)
            or np.issubdtype(resolution.dtype, np.complexfloating)
        ):
            raise TypeError(f"resolution must hold real numbers, got dtype {resolution.dtype}")
        items = [resolution[0], resolution[1], resolution[2]]
    elif isinstance(resolution, Sequence):
        if len(resolution) != 3:
            raise ValueError(
                f"resolution must hold three finite positive values (nm, ZYX), got length {len(resolution)}"
            )
        items = list(resolution)
    else:
        raise TypeError(
            f"resolution must be a 3-sequence of positive real numbers, got {type(resolution).__name__}"
        )
    values: list[float] = []
    for i, val in enumerate(items):
        fv = _check_real(f"resolution[{i}]", val, 0.0)
        if fv <= 0.0:
            raise ValueError(
                f"resolution must hold three finite positive values (nm, ZYX), got {resolution!r}"
            )
        if not (_MIN_RESOLUTION_NM <= fv <= _MAX_RESOLUTION_NM):
            raise ValueError(
                f"resolution values must lie in [{_MIN_RESOLUTION_NM:g}, {_MAX_RESOLUTION_NM:g}] nm, "
                f"got {resolution!r}"
            )
        values.append(fv)
    if Fraction(max(values)) > Fraction(min(values)) * int(_MAX_ANISOTROPY_RATIO):
        raise ValueError(
            f"resolution anisotropy ratio max/min must not exceed {_MAX_ANISOTROPY_RATIO:g}, "
            f"got {resolution!r}"
        )
    return np.asarray(values, dtype=np.float64)


def _compact_labels(seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map arbitrary non-negative integer labels to ``0..n`` without a dense table.

    Returns the compact ``int32`` volume and the original label per compact index.
    Small label ranges use a lookup table; large or sparse identifiers (for
    example 64-bit agglomeration IDs) are sorted once instead.
    """
    seg = np.asarray(seg)
    if seg.ndim != 3:
        raise ValueError(f"seg must be a 3D label volume, got shape {seg.shape}")
    if seg.dtype == bool or not np.issubdtype(seg.dtype, np.integer):
        raise TypeError(f"seg must hold integer labels, got dtype {seg.dtype}")
    if seg.size == 0:
        raise ValueError("seg is empty")
    if np.issubdtype(seg.dtype, np.signedinteger) and int(seg.min()) < 0:
        raise ValueError("seg labels must be non-negative")
    top = int(seg.max())
    if top <= _DENSE_ID_LIMIT:
        present: np.ndarray = np.zeros(top + 1, dtype=bool)
        present[seg.reshape(-1)] = True
        present[0] = True
        ids = np.flatnonzero(present)
        table: np.ndarray = np.zeros(top + 1, dtype=np.int32)
        table[ids] = np.arange(ids.size, dtype=np.int32)
        return np.ascontiguousarray(table[seg], dtype=np.int32), ids.astype(seg.dtype)
    if seg.dtype.isnative:
        try:
            import fastremap

            ids = np.asarray(fastremap.unique(seg))
        except ImportError:
            ids = np.unique(seg)
    else:
        ids = np.unique(seg)
    if ids[0] != 0:
        ids = np.concatenate([np.zeros(1, dtype=ids.dtype), ids])
    if ids.size > np.iinfo(np.int32).max:
        raise ValueError("Too many labels")
    return np.ascontiguousarray(np.searchsorted(ids, seg), dtype=np.int32), ids.astype(seg.dtype)


def _load_volume(seg: np.ndarray, resolution) -> _Volume:
    spacing = _as_resolution(resolution)
    compact, ids = _compact_labels(seg)
    counts = np.bincount(compact.reshape(-1), minlength=ids.size)
    objects = ndimage.find_objects(compact, max_label=ids.size - 1)
    return _Volume(compact=compact, ids=ids, counts=counts, objects=objects, spacing=spacing)


def _axis_slice(axis: int, start: int | None, stop: int | None) -> tuple[slice, ...]:
    index = [slice(None)] * 3
    index[axis] = slice(start, stop)
    return tuple(index)


# ----------------------------------------------------------- distance to wall


def _exact_edt_scale(
    spacing: np.ndarray, shape: tuple[int, ...]
) -> tuple[tuple[float, float, float], float] | None:
    """Return ``(integer_ratios, unit_sq_nm2)`` when exact integer squared EDT matches SciPy bit-for-bit.

    For any isotropic spacing with ``sum(d**2) <= 2**24``, unit-grid integer
    ``edt.edtsq`` scaled by ``s**2`` matches the isotropic SciPy fallback
    bit-for-bit in a single O(V) pass (even for non-dyadic spacings like 10.1).
    For anisotropic spacings, uses the exact binary-rational GCD ``g = m / 2^e``
    so ``spacing[i] == ints[i] * g`` with zero rounding error; requiring
    ``max_sq <= 2**24`` and ``max_sq * m**2 <= 2**53`` guarantees exact float32
    ``edt.edtsq`` and bit-exact float64 squared distances before ``sqrt``.
    """
    if float(spacing[0]) == float(spacing[1]) == float(spacing[2]):
        max_sq = sum(int(d) * int(d) for d in shape)
        iso_sq = float(spacing[0]) * float(spacing[0])
        if (
            max_sq <= (1 << 24)
            and math.isfinite(iso_sq)
            and iso_sq > 0.0
            and math.isfinite(max_sq * iso_sq)
        ):
            return (1.0, 1.0, 1.0), iso_sq
        return None
    sp_f = [Fraction(float(s)) for s in spacing]
    g = sp_f[0]
    for frac in sp_f[1:]:
        g = Fraction(
            math.gcd(g.numerator, frac.numerator), math.lcm(g.denominator, frac.denominator)
        )
    ints = [int(frac / g) for frac in sp_f]
    max_sq = sum((d * r) ** 2 for d, r in zip(shape, ints))
    if max_sq > (1 << 24):
        return None
    m = g.numerator
    if max_sq * m * m > (1 << 53):
        return None
    unit = float(g)
    unit_sq = unit * unit
    if Fraction(unit) != g or not (
        math.isfinite(unit_sq) and unit_sq > 0.0 and math.isfinite(max_sq * unit_sq)
    ):
        return None
    return (float(ints[0]), float(ints[1]), float(ints[2])), unit_sq


def _label_distance(vol: _Volume, needed: np.ndarray) -> np.ndarray:
    """Distance (nm) from each voxel to the nearest voxel of another label.

    Volume faces are open: they are not walls, so a neurite that leaves the
    volume keeps its radius. ``needed`` marks the compact labels whose values
    must be valid; the fast exact-integer ``edt`` path fills every label
    regardless and matches the SciPy float64 fallback bit-for-bit.
    """
    cap = np.float32(_norm3_vec(np.asarray(vol.compact.shape) * vol.spacing))
    exact = _exact_edt_scale(vol.spacing, vol.compact.shape)
    if exact is None:
        return _label_distance_scipy(vol, needed, cap, exact=None)
    try:
        import edt
    except ImportError:
        return _label_distance_scipy(vol, needed, cap, exact=exact)
    ratios, unit_sq = exact
    dist = edt.edtsq(
        vol.compact,
        anisotropy=ratios,
        black_border=False,
        parallel=min(8, os.cpu_count() or 1),
    )
    depth, plane = dist.shape[0], dist.shape[1] * dist.shape[2]
    step = max(1, _SLAB_VOXELS // max(plane, 1))
    for z0 in range(0, depth, step):
        z1 = min(depth, z0 + step)
        slab = np.sqrt(dist[z0:z1].astype(np.float64) * unit_sq)
        dist[z0:z1] = np.minimum(slab, cap)
    return dist


def _canon_spacing_perm(spacing: np.ndarray) -> tuple[int, int, int]:
    """Canonical axis permutation placing any equal-spacing pair first for SciPy EDT."""
    s = [float(v) for v in spacing]
    if s[0] == s[1] != s[2]:
        return (0, 1, 2)
    if s[0] == s[2] != s[1]:
        return (0, 2, 1)
    if s[1] == s[2] != s[0]:
        return (1, 2, 0)
    p = sorted(range(3), key=lambda k: s[k])
    return (p[0], p[1], p[2])


def _split_6conn_flats(flats: np.ndarray, shape: tuple[int, int, int]) -> list[np.ndarray]:
    """Partition flat voxel indices of one label into 6-connected components."""
    m = flats.size
    if m <= 1:
        return [flats] if m else []
    nz, ny, nx = shape
    pos = {int(f): i for i, f in enumerate(flats.tolist())}
    visited = bytearray(m)
    stride_y = nx
    stride_z = ny * nx
    comps: list[np.ndarray] = []
    for start in range(m):
        if visited[start]:
            continue
        visited[start] = 1
        stack = [start]
        comp_idx = [start]
        while stack:
            cur = stack.pop()
            f = int(flats[cur])
            x = f % nx
            rem = f // nx
            y = rem % ny
            z = rem // ny
            if x > 0:
                nb = pos.get(f - 1)
                if nb is not None and not visited[nb]:
                    visited[nb] = 1
                    stack.append(nb)
                    comp_idx.append(nb)
            if x + 1 < nx:
                nb = pos.get(f + 1)
                if nb is not None and not visited[nb]:
                    visited[nb] = 1
                    stack.append(nb)
                    comp_idx.append(nb)
            if y > 0:
                nb = pos.get(f - stride_y)
                if nb is not None and not visited[nb]:
                    visited[nb] = 1
                    stack.append(nb)
                    comp_idx.append(nb)
            if y + 1 < ny:
                nb = pos.get(f + stride_y)
                if nb is not None and not visited[nb]:
                    visited[nb] = 1
                    stack.append(nb)
                    comp_idx.append(nb)
            if z > 0:
                nb = pos.get(f - stride_z)
                if nb is not None and not visited[nb]:
                    visited[nb] = 1
                    stack.append(nb)
                    comp_idx.append(nb)
            if z + 1 < nz:
                nb = pos.get(f + stride_z)
                if nb is not None and not visited[nb]:
                    visited[nb] = 1
                    stack.append(nb)
                    comp_idx.append(nb)
        comps.append(flats[np.asarray(comp_idx, dtype=np.int64)])
    return comps


def _edt_mask_box(
    mask: np.ndarray,
    spacing: np.ndarray,
    cap: np.float32,
    *,
    iso: bool,
    iso_sq: float,
    exact: tuple[tuple[float, float, float], float] | None,
    perm: tuple[int, int, int],
    inv_perm: tuple[int, int, int],
    sp_p: tuple[float, float, float],
) -> np.ndarray:
    """Open-face EDT values on ``mask``'s True voxels, bit-invariant across all 48 symmetries."""
    if mask.all():
        return np.full(int(mask.sum()), cap, dtype=np.float32)
    if iso:
        # Isotropic spacing (even non-dyadic or giant shapes where exact is None):
        # run SciPy EDT on exact unit integer grid and scale exact int64 squared
        # offsets so distances are bit-identical across all 48 cube symmetries.
        padded = np.pad(mask, 1, mode="edge")
        inds = ndimage.distance_transform_edt(padded, return_distances=False, return_indices=True)
        mz, my, mx = np.nonzero(mask)
        dz = np.abs((mz + 1) - inds[0, 1:-1, 1:-1, 1:-1][mask]).astype(np.int64)
        dy = np.abs((my + 1) - inds[1, 1:-1, 1:-1, 1:-1][mask]).astype(np.int64)
        dx = np.abs((mx + 1) - inds[2, 1:-1, 1:-1, 1:-1][mask]).astype(np.int64)
        d_sq = dz * dz + dy * dy + dx * dx
        vals = np.sqrt(d_sq.astype(np.float64) * iso_sq)
        return np.minimum(vals, cap).astype(np.float32, copy=False)
    if exact is not None:
        # Exact rational spacing: reconstruct integer squared distances so
        # fallback matches fast `edt` bit-for-bit across all 48 symmetries.
        padded = np.pad(mask, 1, mode="edge")
        inds = ndimage.distance_transform_edt(
            padded, sampling=spacing, return_distances=False, return_indices=True
        )
        mz, my, mx = np.nonzero(mask)
        dz = np.abs((mz + 1) - inds[0, 1:-1, 1:-1, 1:-1][mask]).astype(np.float64)
        dy = np.abs((my + 1) - inds[1, 1:-1, 1:-1, 1:-1][mask]).astype(np.float64)
        dx = np.abs((mx + 1) - inds[2, 1:-1, 1:-1, 1:-1][mask]).astype(np.float64)
        ratios, unit_sq = exact
        d_sq = (dz * ratios[0]) ** 2 + (dy * ratios[1]) ** 2 + (dx * ratios[2]) ** 2
        vals = np.sqrt(d_sq * unit_sq)
        return np.minimum(vals, cap).astype(np.float32, copy=False)
    # Non-dyadic anisotropic spacing: transpose into canonical spacing order
    # (equal pair first, distinct axis last) so SciPy's internal Maurer sweep
    # evaluates identical float64 distance sums under all 48 symmetries.
    padded_p = np.pad(np.transpose(mask, perm), 1, mode="edge")
    vals_p = ndimage.distance_transform_edt(padded_p, sampling=sp_p)[1:-1, 1:-1, 1:-1]
    vals = np.transpose(vals_p, inv_perm)
    return np.minimum(vals[mask], cap).astype(np.float32, copy=False)


def _label_distance_scipy(
    vol: _Volume,
    needed: np.ndarray,
    cap: np.float32,
    exact: tuple[tuple[float, float, float], float] | None = None,
) -> np.ndarray:
    """Per-label fallback: exact and 48-symmetry bit-invariant via canonical axis order.

    Resolves all min-axis boundary voxels in one O(V) pass and splits sparse
    disconnected labels into tight per-component boxes so sparse interleaved
    segmentations avoid quadratic bounding-box EDT work.
    """
    dist = np.zeros(vol.compact.shape, dtype=np.float32)
    shape = vol.compact.shape
    spacing = vol.spacing
    perm = _canon_spacing_perm(spacing)
    inv_arr = np.argsort(perm)
    inv_perm: tuple[int, int, int] = (int(inv_arr[0]), int(inv_arr[1]), int(inv_arr[2]))
    sp_p: tuple[float, float, float] = (
        float(spacing[perm[0]]),
        float(spacing[perm[1]]),
        float(spacing[perm[2]]),
    )
    iso = float(spacing[0]) == float(spacing[1]) == float(spacing[2])
    iso_sq = float(spacing[0]) * float(spacing[0])

    # Stage 1: any foreground voxel touching a different label along a
    # minimum-spacing axis has exact distance spacing.min() (clamped by cap).
    c = vol.compact
    s_min = float(spacing.min())
    at_min_wall = np.zeros(shape, dtype=bool)
    for a in range(3):
        if float(spacing[a]) == s_min and shape[a] > 1:
            diff = c[_axis_slice(a, 0, -1)] != c[_axis_slice(a, 1, None)]
            at_min_wall[_axis_slice(a, 0, -1)] |= diff
            at_min_wall[_axis_slice(a, 1, None)] |= diff
    need_clean = needed.copy()
    need_clean[0] = False
    min_wall_needed = at_min_wall & need_clean[c]
    if min_wall_needed.any():
        dist[min_wall_needed] = np.float32(min(math.sqrt(s_min * s_min), float(cap)))
    rem_counts = np.bincount(c[~at_min_wall], minlength=need_clean.size)
    still_needed = need_clean & (rem_counts > 0)

    # Stage 2: run tight EDT on dense labels directly and split sparse
    # disconnected labels into 6-connected components in one O(V) pass.
    sparse_needed = np.zeros_like(still_needed)
    for label in np.flatnonzero(still_needed):
        box = vol.objects[label - 1]
        if box is None:
            continue
        box_vol = (
            (box[0].stop - box[0].start)
            * (box[1].stop - box[1].start)
            * (box[2].stop - box[2].start)
        )
        if box_vol > 8 * int(vol.counts[label]):
            sparse_needed[label] = True
            continue
        grown = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1)) for s, n in zip(box, shape))
        mask = c[grown] == label
        dist[grown][mask] = _edt_mask_box(
            mask,
            spacing,
            cap,
            iso=iso,
            iso_sq=iso_sq,
            exact=exact,
            perm=perm,
            inv_perm=inv_perm,
            sp_p=sp_p,
        )

    if sparse_needed.any():
        c_flat = c.reshape(-1)
        at_wall_flat = at_min_wall.reshape(-1)
        sp_flat = np.flatnonzero(sparse_needed[c_flat])
        sp_labs = c_flat[sp_flat]
        order = np.argsort(sp_labs, kind="stable")
        sp_flat = sp_flat[order]
        sp_labs = sp_labs[order]
        cuts: np.ndarray = np.flatnonzero(np.diff(sp_labs)) + 1
        starts = np.concatenate(([0], cuts))
        stops = np.concatenate((cuts, [sp_flat.size]))
        for s0, s1 in zip(starts.tolist(), stops.tolist()):
            for comp_flats in _split_6conn_flats(sp_flat[s0:s1], shape):
                if at_wall_flat[comp_flats].all():
                    continue
                cz, cy, cx = np.unravel_index(comp_flats, shape)
                z0, z1 = max(0, int(cz.min()) - 1), min(shape[0], int(cz.max()) + 2)
                y0, y1 = max(0, int(cy.min()) - 1), min(shape[1], int(cy.max()) + 2)
                x0, x1 = max(0, int(cx.min()) - 1), min(shape[2], int(cx.max()) + 2)
                grown_c = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
                mask_c = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=bool)
                mask_c[cz - z0, cy - y0, cx - x0] = True
                dist[grown_c][mask_c] = _edt_mask_box(
                    mask_c,
                    spacing,
                    cap,
                    iso=iso,
                    iso_sq=iso_sq,
                    exact=exact,
                    perm=perm,
                    inv_perm=inv_perm,
                    sp_p=sp_p,
                )
    return dist


# ---------------------------------------------------------------- core voxels


def _is_plane_max(
    values: np.ndarray, labels: np.ndarray, a0: int, h0: int, a1: int, h1: int
) -> np.ndarray:
    """True where each voxel is ``>=`` every same-label neighbour in the ``(a0, a1)`` window."""
    ok = np.ones(values.shape, dtype=bool)
    n0, n1 = values.shape[a0], values.shape[a1]
    for d0 in range(0, h0 + 1):
        if d0 >= n0:
            continue
        d1_start = 1 if d0 == 0 else -h1
        for d1 in range(d1_start, h1 + 1):
            if abs(d1) >= n1:
                continue
            s_a = [slice(None)] * 3
            s_b = [slice(None)] * 3
            if d0 > 0:
                s_a[a0], s_b[a0] = slice(None, -d0), slice(d0, None)
            if d1 > 0:
                s_a[a1], s_b[a1] = slice(None, -d1), slice(d1, None)
            elif d1 < 0:
                s_a[a1], s_b[a1] = slice(-d1, None), slice(None, d1)
            ta, tb = tuple(s_a), tuple(s_b)
            same = labels[ta] == labels[tb]
            va, vb = values[ta], values[tb]
            ok[ta] &= ~same | (va >= vb)
            ok[tb] &= ~same | (vb >= va)
    return ok


def _exact_ball_weights(
    s0_nm: float, s1_nm: float, sf_nm: float, r_norm: float, cell_nm: float
) -> tuple[int, int, int, int]:
    """Exact integer squared weights ``(w0, w1, wf, r2)`` for physical-ball membership.

    ``w0 * d0**2 + w1 * d1**2 + wf * df**2 <= r2`` holds iff the exact real
    squared distance ``(d0*s0)**2 + (d1*s1)**2 + (df*sf)**2 <= (r_norm*cell_nm)**2``,
    making neighborhood membership bit-exact and 48-symmetry invariant.
    """
    fracs = (
        Fraction(s0_nm),
        Fraction(s1_nm),
        Fraction(sf_nm),
        Fraction(r_norm) * Fraction(cell_nm),
    )
    shifts = [int(f.denominator).bit_length() - 1 for f in fracs]
    exp = max(2 * e for e in shifts)
    w = [(f.numerator * f.numerator) << (exp - 2 * e) for f, e in zip(fracs, shifts)]
    return w[0], w[1], w[2], w[3]


def _sheet_flags_chunk(
    zyx_rel: np.ndarray,
    lab_local: np.ndarray,
    sp: np.ndarray,
    r_norm: float,
) -> np.ndarray:
    """Exact fine-voxel physical-ball covariance flags for one overflow-safe label chunk.

    Accumulates all local neighborhood moments in exact integer arithmetic
    relative to each voxel itself (using exact mod-2^64 ring prefix sums along
    the finest axis), eliminating floating-point cancellation and guaranteeing
    zero coupling to distant same-label islands or unrelated labels.
    """
    n = zyx_rel.shape[0]
    cell_nm = float(sp.max())
    fast_ax = int(np.argmin(sp))
    other = [k for k in range(3) if k != fast_ax]
    a0, a1 = other[0], other[1]

    c0, c1, cf = zyx_rel[:, a0], zyx_rel[:, a1], zyx_rel[:, fast_ax]
    order = np.lexsort((cf, c1, c0, lab_local))
    labs_s = lab_local[order]
    zyx_s = zyx_rel[order]
    c0_s, c1_s, cf_s = zyx_s[:, a0], zyx_s[:, a1], zyx_s[:, fast_ax]

    row_change = np.empty(n, dtype=bool)
    row_change[0] = True
    row_change[1:] = (labs_s[1:] != labs_s[:-1]) | (c0_s[1:] != c0_s[:-1]) | (c1_s[1:] != c1_s[:-1])
    row_starts = np.flatnonzero(row_change)
    row_stops = np.empty_like(row_starts)
    row_stops[:-1] = row_starts[1:]
    row_stops[-1] = n
    n_rows = row_starts.size
    row_of_vox: np.ndarray = np.repeat(np.arange(n_rows, dtype=np.int64), row_stops - row_starts)

    r_lab = labs_s[row_starts].astype(np.int64)
    r_c0 = c0_s[row_starts].astype(np.int64)
    r_c1 = c1_s[row_starts].astype(np.int64)

    s0_nm, s1_nm, sf_nm = float(sp[a0]), float(sp[a1]), float(sp[fast_ax])
    w0, w1, wf, r2_exact = _exact_ball_weights(s0_nm, s1_nm, sf_nm, r_norm, cell_nm)
    span0 = int(r_c0.max() - r_c0.min())
    span1 = int(r_c1.max() - r_c1.min())
    span_f = int(cf_s.max() - cf_s.min())
    r0_max = min(math.isqrt(r2_exact // w0), span0)
    r1_max = min(math.isqrt(r2_exact // w1), span1)
    df_global = min(math.isqrt(r2_exact // wf), span_f)

    h0 = int(r_c0.max()) + 1 + 2 * r0_max
    h1 = int(r_c1.max()) + 1 + 2 * r1_max
    stride_row = h0 * h1
    use_struct_row = (int(r_lab.max()) + 1) * stride_row >= (1 << 62)
    if use_struct_row:
        row_dtype = np.dtype([("l", np.int64), ("c0", np.int64), ("c1", np.int64)])
        row_keys: np.ndarray = np.empty(n_rows, dtype=row_dtype)
        row_keys["l"] = r_lab
        row_keys["c0"] = r_c0
        row_keys["c1"] = r_c1
        q_row: np.ndarray = np.empty(n_rows, dtype=row_dtype)
        q_row["l"] = r_lab
    else:
        row_keys = r_lab * stride_row + (r_c0 + r0_max) * h1 + (r_c1 + r1_max)

    # Exact mod-2^64 prefix sums of cf and cf^2 so shifted sums
    # sum(cf_j - cf_i) and sum((cf_j - cf_i)^2) are exact integers with zero
    # rounding and zero overflow regardless of prior rows or coordinate magnitude.
    cf_u64 = cf_s.astype(np.uint64)
    p_f = np.empty(n + 1, dtype=np.uint64)
    p_f[0] = np.uint64(0)
    p_ff = np.empty(n + 1, dtype=np.uint64)
    p_ff[0] = np.uint64(0)
    with np.errstate(over="ignore"):
        np.cumsum(cf_u64, out=p_f[1:])
        np.cumsum(cf_u64 * cf_u64, out=p_ff[1:])

    stride_f = int(cf_s.max()) + 1 + 2 * df_global + 2
    use_struct_vox = n_rows * stride_f >= (1 << 62)
    if use_struct_vox:
        vox_dtype = np.dtype([("r", np.int64), ("f", np.int64)])
        vox_key = np.empty(n, dtype=vox_dtype)
        vox_key["r"] = row_of_vox
        vox_key["f"] = cf_s
    else:
        vox_key = row_of_vox * stride_f + (cf_s + df_global + 1)

    wt = np.zeros(n, dtype=np.int64)
    s0 = np.zeros(n, dtype=np.int64)
    s1 = np.zeros(n, dtype=np.int64)
    sf = np.zeros(n, dtype=np.int64)
    s00 = np.zeros(n, dtype=np.int64)
    s11 = np.zeros(n, dtype=np.int64)
    sff = np.zeros(n, dtype=np.int64)
    s01 = np.zeros(n, dtype=np.int64)
    s0f = np.zeros(n, dtype=np.int64)
    s1f = np.zeros(n, dtype=np.int64)
    i64_max = np.int64(np.iinfo(np.int64).max)

    for d0 in range(-r0_max, r0_max + 1):
        rem0 = r2_exact - w0 * d0 * d0
        d1_lim = min(math.isqrt(rem0 // w1), span1)
        for d1 in range(-d1_lim, d1_lim + 1):
            rem = rem0 - w1 * d1 * d1
            df = min(math.isqrt(rem // wf), span_f)
            if use_struct_row:
                if d0 > 0:
                    q_row["c0"] = np.where(
                        r_c0 <= i64_max - d0,
                        np.minimum(r_c0, i64_max - d0) + d0,
                        np.int64(-1),
                    )
                else:
                    q_row["c0"] = r_c0 + d0
                if d1 > 0:
                    q_row["c1"] = np.where(
                        r_c1 <= i64_max - d1,
                        np.minimum(r_c1, i64_max - d1) + d1,
                        np.int64(-1),
                    )
                else:
                    q_row["c1"] = r_c1 + d1
                q = q_row
            else:
                q = row_keys + (d0 * h1 + d1)
            pos: np.ndarray = np.asarray(np.searchsorted(row_keys, q))
            hit = (pos < n_rows) & (row_keys[np.minimum(pos, n_rows - 1)] == q)
            if not hit.any():
                continue
            v_idx = np.flatnonzero(hit[row_of_vox])
            nbr_row = pos[row_of_vox[v_idx]]
            if use_struct_vox:
                cf_v = cf_s[v_idx]
                q_lo: np.ndarray = np.empty(v_idx.size, dtype=vox_dtype)
                q_lo["r"] = nbr_row
                q_lo["f"] = cf_v - df
                q_hi: np.ndarray = np.empty(v_idx.size, dtype=vox_dtype)
                q_hi["r"] = nbr_row
                # Saturate upper bound at int64 max so cf_v + df never wraps.
                q_hi["f"] = np.minimum(cf_v, i64_max - df) + df
                lo = np.searchsorted(vox_key, q_lo, side="left")
                hi = np.searchsorted(vox_key, q_hi, side="right")
            else:
                base = nbr_row * stride_f + (cf_s[v_idx] + df_global + 1)
                lo = np.searchsorted(vox_key, base - df, side="left")
                hi = np.searchsorted(vox_key, base + df, side="right")
            cnt = hi - lo
            cnt_u: np.ndarray = np.asarray(cnt, dtype=np.uint64)
            ci = cf_u64[v_idx]
            with np.errstate(over="ignore"):
                df_sum_u = p_f[hi] - p_f[lo]
                dff_sum_u = p_ff[hi] - p_ff[lo]
                sum_dx = (df_sum_u - cnt_u * ci).view(np.int64)
                sum_dx2 = (dff_sum_u - np.uint64(2) * ci * df_sum_u + cnt_u * ci * ci).view(
                    np.int64
                )
            wt[v_idx] += cnt
            if d0:
                s0[v_idx] += cnt * d0
                s00[v_idx] += cnt * (d0 * d0)
                s0f[v_idx] += d0 * sum_dx
            if d1:
                s1[v_idx] += cnt * d1
                s11[v_idx] += cnt * (d1 * d1)
                s1f[v_idx] += d1 * sum_dx
            if d0 and d1:
                s01[v_idx] += cnt * (d0 * d1)
            sf[v_idx] += sum_dx
            sff[v_idx] += sum_dx2

    # Build exact centered covariance in nm^2 from integer moments (W * S_ab - S_a * S_b) / W^2.
    inv_w2 = 1.0 / (wt.astype(np.float64) ** 2)
    cov: np.ndarray = np.zeros((n, 3, 3), dtype=np.float64)
    cov[:, 0, 0] = (wt * s00 - s0 * s0) * inv_w2 * (s0_nm * s0_nm)
    cov[:, 1, 1] = (wt * s11 - s1 * s1) * inv_w2 * (s1_nm * s1_nm)
    cov[:, 2, 2] = (wt * sff - sf * sf) * inv_w2 * (sf_nm * sf_nm)
    cov[:, 0, 1] = cov[:, 1, 0] = (wt * s01 - s0 * s1) * inv_w2 * (s0_nm * s1_nm)
    cov[:, 0, 2] = cov[:, 2, 0] = (wt * s0f - s0 * sf) * inv_w2 * (s0_nm * sf_nm)
    cov[:, 1, 2] = cov[:, 2, 1] = (wt * s1f - s1 * sf) * inv_w2 * (s1_nm * sf_nm)
    lambda2 = np.linalg.eigvalsh(_canonicalize_cov3(cov))[:, 1]
    threshold_nm2 = _SHEET_MIN_EIGVAL * (cell_nm * cell_nm) * (1.0 - 1e-12)
    flags = np.empty(n, dtype=bool)
    flags[order] = lambda2 >= threshold_nm2
    return flags


def _sheet_flags(
    zyx: np.ndarray,
    labels: np.ndarray,
    shape: tuple[int, ...],
    spacing: np.ndarray,
) -> np.ndarray:
    """Return whether each core voxel lies on a 2D medial surface.

    Evaluates exact fine-voxel physical-ball covariance (radius
    ``_SHEET_RADIUS_NORM * spacing.max()``) per label using 1D prefix sums along
    the finest axis. Because ball membership is evaluated at exact voxel
    resolution globally across the volume, sheetness is invariant to grid
    translation, distant same-label islands, anisotropy, and internal z-slabs.
    """
    n = zyx.shape[0]
    if n == 0:
        return np.empty(0, dtype=bool)
    sp = np.asarray(spacing, dtype=np.float64)
    r_norm = _SHEET_RADIUS_NORM
    fast_ax = int(np.argmin(sp))
    other = [k for k in range(3) if k != fast_ax]
    a0, a1 = other[0], other[1]

    _, lab_idx = np.unique(labels, return_inverse=True)
    n_labs = int(lab_idx.max()) + 1
    lab_min: np.ndarray = np.full((n_labs, 3), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(lab_min, lab_idx, zyx)
    zyx_rel = zyx - lab_min[lab_idx]

    w0, w1, wf, r2_exact = _exact_ball_weights(
        float(sp[a0]), float(sp[a1]), float(sp[fast_ax]), r_norm, float(sp.max())
    )
    r0_max = min(math.isqrt(r2_exact // w0), int(zyx_rel[:, a0].max()))
    r1_max = min(math.isqrt(r2_exact // w1), int(zyx_rel[:, a1].max()))
    df_global = min(math.isqrt(r2_exact // wf), int(zyx_rel[:, fast_ax].max()))
    h0 = int(zyx_rel[:, a0].max()) + 1 + 2 * r0_max
    h1 = int(zyx_rel[:, a1].max()) + 1 + 2 * r1_max
    stride_row = h0 * h1
    stride_f = int(zyx_rel[:, fast_ax].max()) + 1 + 2 * df_global + 2
    # Chunk labels if packed int64 keys for row_keys or vox_key could approach 2^62.
    max_labs_row = max(1, ((1 << 62) - 1) // stride_row - 1)
    if n_labs <= max_labs_row and n * stride_f < (1 << 62):
        return _sheet_flags_chunk(zyx_rel, lab_idx, sp, r_norm)

    out = np.zeros(n, dtype=bool)
    for start in range(0, n_labs, max_labs_row):
        stop = min(n_labs, start + max_labs_row)
        sel = (lab_idx >= start) & (lab_idx < stop)
        if sel.any():
            out[sel] = _sheet_flags_chunk(zyx_rel[sel], lab_idx[sel] - start, sp, r_norm)
    return out


def _core_voxels(vol: _Volume) -> tuple[np.ndarray, np.ndarray]:
    """Flat indices of medial voxels and whether each lies on a medial surface.

    A voxel is a core voxel when its distance value is the maximum among
    same-label neighbours in at least two of the three axis planes: every plane
    crossing a tube peaks on its centreline, and a sheet peaks on its
    mid-surface. Two guards keep jagged membranes from seeding cores: fine axes
    use a five-voxel window, and a core must lie deeper than two fine voxels.
    Same-label membership is enforced across the full 2D window on every plane
    so neighbouring segments never suppress or alter a segment's core voxels.
    """
    dist, compact, spacing = vol.distance, vol.compact, vol.spacing
    fine = spacing.min()
    floor = 2.0 * fine
    floor_f32 = np.float32(floor)
    half = [2 if s < 2 * fine else 1 for s in spacing]
    depth, plane = dist.shape[0], dist.shape[1] * dist.shape[2]
    halo = half[0] + 1
    step = max(1, _SLAB_VOXELS // plane)
    indices = []
    for z0 in range(0, depth, step):
        z1 = min(depth, z0 + step)
        a, b = max(0, z0 - halo), min(depth, z1 + halo)
        e, lab = dist[a:b], compact[a:b]
        votes: np.ndarray = _is_plane_max(e, lab, 0, half[0], 1, half[1]).astype(np.uint8)
        votes += _is_plane_max(e, lab, 0, half[0], 2, half[2])
        votes += _is_plane_max(e, lab, 1, half[1], 2, half[2])
        core = (votes >= 2) & (e > floor_f32)
        del votes
        inner = slice(z0 - a, z1 - a)
        indices.append(np.flatnonzero(core[inner]) + z0 * plane)
    flat = np.concatenate(indices) if indices else np.empty(0, dtype=np.int64)
    if flat.size == 0:
        return flat, np.empty(0, dtype=bool)
    zyx = np.stack(np.unravel_index(flat, compact.shape), axis=1)
    labels = compact.reshape(-1)[flat]
    return flat, _sheet_flags(zyx, labels, compact.shape, spacing)


def _radius_stats(vol: _Volume) -> dict[str, np.ndarray]:
    """Per-label caliber statistics over core voxels (NaN where there is none)."""
    n = vol.ids.size
    index, on_sheet = _core_voxels(vol)
    label = vol.compact.reshape(-1)[index]
    radius = vol.distance.reshape(-1)[index]
    order = np.lexsort((radius, label))
    label, radius = label[order], radius[order]
    start = np.asarray(np.searchsorted(label, np.arange(n + 1)))
    count = np.diff(start)
    has = count > 0

    def quantile(q: float) -> np.ndarray:
        out = np.full(n, np.nan)
        position = start[:-1] + np.floor(q * (count - 1)).astype(np.int64)
        out[has] = radius[position[has]]
        return out

    median = quantile(0.5)
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = (quantile(0.9) - quantile(0.1)) / (_DECILE_SIGMAS * median)
        sheet = np.bincount(label, weights=on_sheet[order], minlength=n) / count
    return {
        "core_voxels": count,
        "r_med": median,
        "r_p90": quantile(0.9),
        "r_cv": spread,
        "sheet_fraction": sheet,
    }


# ------------------------------------------------------------ surface, moments


def _surface_areas(vol: _Volume) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Membrane area, area clipped by volume faces (nm^2) and touched face count."""
    n = vol.ids.size
    dz, dy, dx = vol.spacing
    face_area = (dy * dx, dz * dx, dz * dy)
    mem_terms: np.ndarray = np.zeros((n, 3), dtype=np.float64)
    clip_terms: np.ndarray = np.zeros((n, 3), dtype=np.float64)
    faces: np.ndarray = np.zeros(n, dtype=np.int64)
    for axis in range(3):
        low = vol.compact[_axis_slice(axis, None, -1)]
        high = vol.compact[_axis_slice(axis, 1, None)]
        differs = low != high
        pairs = np.bincount(low[differs], minlength=n) + np.bincount(high[differs], minlength=n)
        mem_terms[:, axis] = face_area[axis] * pairs
        axis_clipped: np.ndarray = np.zeros(n, dtype=np.int64)
        for side in (slice(0, 1), slice(-1, None)):
            index = [slice(None)] * 3
            index[axis] = side
            touching = np.bincount(vol.compact[tuple(index)].reshape(-1), minlength=n)
            axis_clipped += touching
            faces += touching > 0
        clip_terms[:, axis] = face_area[axis] * axis_clipped
    mem_terms.sort(axis=1)
    clip_terms.sort(axis=1)
    membrane = (mem_terms[:, 0] + mem_terms[:, 1]) + mem_terms[:, 2]
    clipped = (clip_terms[:, 0] + clip_terms[:, 1]) + clip_terms[:, 2]
    return membrane, clipped, faces


def _box_sides(vol: _Volume) -> np.ndarray:
    """Sides (nm, descending) of the box sharing each label's exact second moments.

    Moments are accumulated over every voxel relative to each label's own
    bounding-box origin, so results are invariant to volume padding, label
    translation, and total volume size.
    """
    n = vol.ids.size
    depth, height, width = vol.compact.shape
    z0f: np.ndarray = np.zeros(n, dtype=np.float64)
    y0f: np.ndarray = np.zeros(n, dtype=np.float64)
    x0f: np.ndarray = np.zeros(n, dtype=np.float64)
    for index, box in enumerate(vol.objects, start=1):
        if box is not None:
            # Anchor at the exact half-integer bounding-box centre so axis
            # reflections merely negate centred coordinates without changing
            # floating-point summation magnitudes.
            z0f[index] = 0.5 * (box[0].start + box[0].stop - 1)
            y0f[index] = 0.5 * (box[1].start + box[1].stop - 1)
            x0f[index] = 0.5 * (box[2].start + box[2].stop - 1)
    y_grid: np.ndarray = np.repeat(np.arange(height, dtype=np.float64), width)
    x_grid = np.tile(np.arange(width, dtype=np.float64), height)
    sums: np.ndarray = np.zeros((10, n), dtype=np.float64)  # n, z, y, x, zz, yy, xx, zy, zx, yx
    for z in range(depth):
        plane = vol.compact[z].reshape(-1)
        nz = np.flatnonzero(plane)
        if nz.size == 0:
            continue
        if nz.size * 2 < plane.size:
            labels = plane[nz]
            ry = y_grid[nz] - y0f[labels]
            rx = x_grid[nz] - x0f[labels]
        else:
            labels = plane
            ry = y_grid - y0f[labels]
            rx = x_grid - x0f[labels]
        if nz.size * 4 < n:
            # Sparse plane: accumulate only over labels present on this plane so
            # moment work stays O(V) instead of Theta(Z * L).
            uniq, inv = np.unique(labels, return_inverse=True)
            k = uniq.size
            count = np.bincount(inv, minlength=k).astype(np.float64)
            sy = np.bincount(inv, weights=ry, minlength=k)
            sx = np.bincount(inv, weights=rx, minlength=k)
            syy = np.bincount(inv, weights=ry * ry, minlength=k)
            sxx = np.bincount(inv, weights=rx * rx, minlength=k)
            syx = np.bincount(inv, weights=ry * rx, minlength=k)
            rz = float(z) - z0f[uniq]
            sums[0, uniq] += count
            sums[1, uniq] += rz * count
            sums[2, uniq] += sy
            sums[3, uniq] += sx
            sums[4, uniq] += (rz * rz) * count
            sums[5, uniq] += syy
            sums[6, uniq] += sxx
            sums[7, uniq] += rz * sy
            sums[8, uniq] += rz * sx
            sums[9, uniq] += syx
        else:
            count = np.bincount(labels, minlength=n).astype(np.float64)
            sy = np.bincount(labels, weights=ry, minlength=n)
            sx = np.bincount(labels, weights=rx, minlength=n)
            syy = np.bincount(labels, weights=ry * ry, minlength=n)
            sxx = np.bincount(labels, weights=rx * rx, minlength=n)
            syx = np.bincount(labels, weights=ry * rx, minlength=n)
            rz = float(z) - z0f
            sums[0] += count
            sums[1] += rz * count
            sums[2] += sy
            sums[3] += sx
            sums[4] += (rz * rz) * count
            sums[5] += syy
            sums[6] += sxx
            sums[7] += rz * sy
            sums[8] += rz * sx
            sums[9] += syx
    count = np.maximum(sums[0], 1.0)
    mean = sums[1:4] / count
    second = sums[4:] / count
    scale = np.outer(vol.spacing, vol.spacing)
    cov: np.ndarray = np.zeros((n, 3, 3), dtype=np.float64)
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        cov[:, i, j] = cov[:, j, i] = (second[k] - mean[i] * mean[j]) * scale[i, j]
    # A voxel is a box, not a point: add its own variance so a one-voxel-thick
    # slab measures one voxel thick. By Weyl's inequality, every eigenvalue of
    # cov is mathematically >= min(spacing)^2 / 12.
    cov[:, range(3), range(3)] += vol.spacing**2 / 12.0
    min_eig = float(vol.spacing.min()) ** 2 / 12.0
    # Canonicalize both axis permutations and off-diagonal signs via signed
    # permutations P M P^T so eigvalsh receives identical bit patterns under
    # all 48 cube symmetries.
    eigenvalues = np.clip(np.linalg.eigvalsh(_canonicalize_cov3(cov)), min_eig, None)[:, ::-1]
    return np.sqrt(12.0 * eigenvalues)


# -------------------------------------------------------------------- decision


def _decide(f: dict[str, Any], cfg: MorphCellTypeConfig) -> tuple[str, str]:
    """Return ``(cell_type, reason)`` for one segment's measurements."""
    if cfg.min_volume_um3 is None:
        big = f["voxels"] >= cfg.min_voxels
    else:
        big = f["volume_um3"] >= cfg.min_volume_um3
    long = f["extent_um"] >= cfg.min_extent_um and f["voxels"] >= cfg.min_extent_voxels
    if not (big or long):
        return "abstain", "too_small"
    if (
        f["border_surface_fraction"] >= cfg.border_stub_min_fraction
        and f["extent_um"] < cfg.border_stub_max_extent_um
    ):
        return "abstain", "border_truncated_stub"
    if f["core_voxels"] < cfg.min_core_voxels:
        return "abstain", "no_measurable_core"

    radius, ratio, sheet = f["r_med_nm"], f["tube_ratio"], f["sheet_fraction"]
    if sheet >= cfg.glia_min_sheet_fraction:
        return "glia", "medial_surface"
    if (
        f["flatness"] >= cfg.glia_min_flatness
        and f["elongation"] <= cfg.glia_max_slab_elongation
        and f["fill"] >= cfg.glia_min_slab_fill
        and radius <= cfg.glia_max_slab_radius_nm
    ):
        return "glia", "broad_thin_slab"
    if ratio >= cfg.glia_min_tube_ratio:
        return "glia", "volume_exceeds_cable"

    if radius <= cfg.axon_max_radius_nm:
        if f["r_cv"] > cfg.axon_max_radius_cv:
            return "abstain", "thin_irregular_caliber"
        if sheet > cfg.axon_max_sheet_fraction or ratio > cfg.axon_max_tube_ratio:
            return "abstain", "thin_not_cable_like"
        if f["aspect"] < cfg.axon_min_aspect:
            return "abstain", "thin_too_short"
        return "axon", "thin_uniform_cable"
    if radius >= cfg.dendrite_min_radius_nm:
        if ratio > cfg.dendrite_max_tube_ratio:
            return "abstain", "thick_not_cable_like"
        if f["aspect"] < cfg.dendrite_min_aspect:
            return "abstain", "thick_too_short"
        return "dendrite", "thick_shaft"
    return "abstain", "intermediate_caliber"


def _measure(vol: _Volume, config: MorphCellTypeConfig) -> dict[int, SegmentMorphology]:
    """Measure and classify every label of a loaded volume (fills ``vol.dist``)."""
    n = vol.ids.size
    spacing = vol.spacing
    voxel_nm3 = _sorted_prod3(spacing)
    volume_nm3 = vol.counts * voxel_nm3
    volume_um3 = _volumes_um3(vol)
    boxes: np.ndarray = np.zeros((n, 3, 2), dtype=np.int64)
    for label in range(1, n):
        box = vol.objects[label - 1]
        if box is not None:
            boxes[label] = [(s.start, s.stop) for s in box]
    extent_nm = _norm3_rows((boxes[:, :, 1] - boxes[:, :, 0]) * spacing)

    # Compute distances for every nonzero label so edt and the SciPy fallback
    # produce identical features on small/orphan segments as well as eligible ones.
    needed = vol.counts > 0
    needed[0] = False
    if vol.dist is None:
        vol.dist = _label_distance(vol, needed)
    stats = _radius_stats(vol)
    membrane, clipped, faces = _surface_areas(vol)
    sides = _box_sides(vol)

    records: dict[int, SegmentMorphology] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        total_surface = membrane + clipped
        border_fraction = np.where(total_surface > 0, clipped / total_surface, 0.0)
        sphericity = np.pi ** (1 / 3) * (6 * volume_nm3) ** (2 / 3) / membrane
        tube_ratio = volume_nm3 / (np.pi * stats["r_med"] ** 2 * extent_nm)
        aspect = extent_nm / (2 * stats["r_med"])
        fill = volume_nm3 / np.prod(sides, axis=1)

    def number(value: Any) -> float | None:
        return float(value) if np.isfinite(value) else None

    def finite(value: Any) -> float:
        return float(value) if np.isfinite(value) else 0.0

    for label in range(1, n):
        if vol.counts[label] == 0:
            continue
        l1, l2, l3 = (float(s) / 1e3 for s in sides[label])
        features: dict[str, Any] = {
            "voxels": int(vol.counts[label]),
            "volume_um3": finite(volume_um3[label]),
            "extent_um": finite(extent_nm[label] / 1e3),
            "bbox": tuple((int(a), int(b)) for a, b in boxes[label]),
            "border_faces": int(faces[label]),
            "border_surface_fraction": finite(border_fraction[label]),
            "surface_um2": finite(membrane[label] / 1e6),
            "svr_um_inv": finite(
                membrane[label] / volume_nm3[label] * 1e3 if volume_nm3[label] > 0.0 else 0.0
            ),
            "sphericity": finite(sphericity[label]),
            "l1_um": finite(l1),
            "l2_um": finite(l2),
            "l3_um": finite(l3),
            "elongation": finite(l1 / l2 if l2 > 0.0 else 0.0),
            "flatness": finite(l2 / l3 if l3 > 0.0 else 0.0),
            "fill": finite(fill[label]),
            "core_voxels": int(stats["core_voxels"][label]),
            "r_med_nm": number(stats["r_med"][label]),
            "r_p90_nm": number(stats["r_p90"][label]),
            "r_cv": number(stats["r_cv"][label]),
            "sheet_fraction": number(stats["sheet_fraction"][label]),
            "tube_ratio": number(tube_ratio[label]),
            "aspect": number(aspect[label]),
        }
        cell_type, reason = _decide(features, config)
        records[int(vol.ids[label])] = SegmentMorphology(
            label=int(vol.ids[label]),
            cell_type=cell_type,
            reason=reason,
            eligible=reason != "too_small",
            **features,
        )
    return records


def classify_segments(
    seg: np.ndarray,
    resolution: tuple[float, float, float] = (30.0, 6.0, 6.0),
    config: MorphCellTypeConfig | None = None,
) -> dict[int, SegmentMorphology]:
    """Classify every segment as ``axon``, ``dendrite``, ``glia`` or ``abstain``.

    Args:
        seg: 3D integer instance segmentation in ZYX order; 0 is background.
            Labels may be large or non-contiguous. The array is not modified.
        resolution: Voxel size in nm, ZYX.
        config: Eligibility and class thresholds.

    Returns:
        ``{label: SegmentMorphology}`` for every label present. Segments that are
        neither big nor long enough, clipped stubs, and ambiguous shapes are
        ``"abstain"`` with the cause in ``reason``.
    """
    if config is None:
        config = MorphCellTypeConfig()
    elif not isinstance(config, MorphCellTypeConfig):
        raise TypeError(f"config must be a MorphCellTypeConfig, got {type(config).__name__}")
    return _measure(_load_volume(seg, resolution), config)
