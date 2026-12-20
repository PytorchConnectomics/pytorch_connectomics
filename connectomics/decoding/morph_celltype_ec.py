"""Class-specific error correction on top of the morphological cell-type calls.

Each class gets only the edit that suits it, and every edit needs positive
evidence; anything ambiguous is counted as an abstention instead:

* ``axon``: cut a false merge where two tubes touch through a pinch, and rejoin
  a false split where two tube ends face each other across a small gap.
* ``dendrite``: absorb a small orphan (for example a detached spine head) whose
  contact is dominated by one dendrite. Dendrites are never cut, so spine necks
  are safe, and two dendrites are never merged.
* ``glia`` is protected: never cut, never a merge target, never bridged across.

The input is never modified and untouched segments keep their labels. A cut
keeps the original label on its largest piece and gives new labels, above the
largest existing one, to the others; a merge keeps the larger segment's label.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import math
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from .morph_celltype import (
    CELL_TYPES,
    MorphCellTypeConfig,
    SegmentMorphology,
    _axis_slice,
    _canon_spacing_perm,
    _canonicalize_cov3,
    _check_int,
    _check_real,
    _label_distance,
    _load_volume,
    _measure,
    _norm3_rows,
    _norm3_vec,
    _split_6conn_flats,
    _Volume,
    _volumes_um3,
)

__all__ = [
    "CellTypeECConfig",
    "CellTypeECReport",
    "correct_by_cell_type",
    "decode_cell_type_correction",
]

logger = logging.getLogger(__name__)

# Voxels gathered per pass while turning segments into sparse voxel lists.
_CLOUD_BATCH_VOXELS = 1 << 24


@dataclass(frozen=True)
class CellTypeECConfig:
    """Thresholds for the three corrections; lengths are physical."""

    morphology: MorphCellTypeConfig = field(default_factory=MorphCellTypeConfig)

    # Axon false-merge cut. Cores are the voxels deeper than a fraction of the
    # segment's median caliber; a pinch disconnects them.
    enable_axon_cut: bool = True
    cut_core_radius_fraction: float = 0.6
    cut_min_core_voxels: int = 30
    cut_min_side_voxels: int = 2_000
    cut_min_side_extent_um: float = 0.5
    cut_max_neck_ratio: float = 0.7  # neck radius / thinner side's local radius
    cut_max_interface_ratio: float = 1.0  # interface area / thinner side's cross-section
    cut_tangent_radius_um: float = 0.4  # neighbourhood for the local tube direction
    cut_continuation_max_angle_deg: float = 35.0
    cut_low_affinity: float = 0.2  # at or below: a boundary is confirmed
    cut_veto_affinity: float = 0.9  # at or above: the bridge is confidently one cell
    cut_max_voxels: int = 5_000_000

    # Axon false-split merge between facing tube ends.
    enable_axon_split_merge: bool = True
    split_max_gap_um: float = 0.15
    split_tip_length_um: float = 0.4
    split_max_angle_deg: float = 30.0
    split_max_radius_ratio: float = 1.6
    split_min_affinity: float = 0.5

    # Dendrite orphan (spine head) reconnection.
    enable_dendrite_orphan_merge: bool = True
    orphan_min_voxels: int = 200
    orphan_max_voxels: int = 150_000
    orphan_volume_range_um3: tuple[float, float] | None = None  # replaces the voxel range
    orphan_max_border_faces: int = 1
    orphan_max_extent_um: float = 1.2
    orphan_max_elongation: float = 2.0
    orphan_max_flatness: float = 2.5
    orphan_min_fill: float = 0.85
    orphan_max_aspect: float = 3.6
    orphan_max_contact_extent_um: float = 0.4
    orphan_max_contact_patches: int = 1
    orphan_min_contact_dominance: float = 0.6
    orphan_min_contact_area_um2: float = 0.002
    orphan_min_affinity: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.morphology, MorphCellTypeConfig):
            raise TypeError(
                f"morphology must be a MorphCellTypeConfig, got {type(self.morphology).__name__}"
            )
        for name in ("enable_axon_cut", "enable_axon_split_merge", "enable_dendrite_orphan_merge"):
            val = getattr(self, name)
            if not isinstance(val, (bool, np.bool_)):
                raise TypeError(f"{name} must be a bool, got {val!r}")
            object.__setattr__(self, name, bool(val))
        for name in (
            "cut_low_affinity",
            "cut_veto_affinity",
            "split_min_affinity",
            "orphan_min_affinity",
            "orphan_min_contact_dominance",
        ):
            object.__setattr__(self, name, _check_real(name, getattr(self, name), 0.0, 1.0))
        if self.cut_low_affinity > self.cut_veto_affinity:
            raise ValueError(
                f"Need cut_low_affinity <= cut_veto_affinity, got "
                f"{self.cut_low_affinity!r} > {self.cut_veto_affinity!r}"
            )
        core_frac = _check_real("cut_core_radius_fraction", self.cut_core_radius_fraction, 0.0, 1.0)
        if core_frac <= 0.0:
            raise ValueError(
                f"cut_core_radius_fraction must be > 0, got {self.cut_core_radius_fraction!r}"
            )
        object.__setattr__(self, "cut_core_radius_fraction", core_frac)
        for name in (
            "cut_min_side_extent_um",
            "cut_max_neck_ratio",
            "cut_max_interface_ratio",
            "cut_tangent_radius_um",
            "cut_continuation_max_angle_deg",
            "split_max_gap_um",
            "split_tip_length_um",
            "split_max_angle_deg",
            "split_max_radius_ratio",
            "orphan_max_extent_um",
            "orphan_max_elongation",
            "orphan_max_flatness",
            "orphan_min_fill",
            "orphan_max_aspect",
            "orphan_max_contact_extent_um",
            "orphan_min_contact_area_um2",
        ):
            object.__setattr__(self, name, _check_real(name, getattr(self, name), 0.0))
        if self.orphan_volume_range_um3 is not None:
            if not isinstance(self.orphan_volume_range_um3, Sequence) or isinstance(
                self.orphan_volume_range_um3, (str, bytes, bytearray, Mapping)
            ):
                raise TypeError(
                    "orphan_volume_range_um3 must be a (low, high) sequence, "
                    f"got {type(self.orphan_volume_range_um3).__name__}"
                )
            if len(self.orphan_volume_range_um3) != 2:
                raise ValueError("orphan_volume_range_um3 must be a (low, high) pair")
            lo = _check_real("orphan_volume_range_um3[0]", self.orphan_volume_range_um3[0], 0.0)
            hi = _check_real("orphan_volume_range_um3[1]", self.orphan_volume_range_um3[1], 0.0)
            if lo > hi:
                raise ValueError(
                    f"orphan_volume_range_um3 must satisfy low <= high, got {self.orphan_volume_range_um3!r}"
                )
            object.__setattr__(self, "orphan_volume_range_um3", (lo, hi))
        for name in (
            "cut_min_core_voxels",
            "cut_min_side_voxels",
            "cut_max_voxels",
            "orphan_min_voxels",
            "orphan_max_voxels",
            "orphan_max_contact_patches",
        ):
            object.__setattr__(self, name, _check_int(name, getattr(self, name), 1))
        object.__setattr__(
            self,
            "orphan_max_border_faces",
            _check_int("orphan_max_border_faces", self.orphan_max_border_faces, 0),
        )
        if self.orphan_max_voxels < self.orphan_min_voxels:
            raise ValueError("Need orphan_min_voxels <= orphan_max_voxels")


@dataclass
class CellTypeECReport:
    """What was edited and what was left alone; ``to_dict`` is JSON-serializable."""

    counts_by_class: dict[str, int] = field(default_factory=dict)
    cuts_applied: int = 0
    axon_merges_applied: int = 0
    dendrite_merges_applied: int = 0
    merges_applied: int = 0
    abstentions: dict[str, int] = field(default_factory=dict)
    edits: list[dict[str, Any]] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------- affinity


class _Affinity:
    """Edge lookup that hides channel order and storage convention.

    Channels 0-2 hold unit edges and, when present, channels 3-5 hold
    distance-3 edges, each triple ordered by ``axes``. With ``"destination"``
    storage the edge between ``p`` and ``p + reach`` sits at ``p + reach``; with
    ``"source"`` it sits at ``p``. The two ranges are always read separately.
    """

    def __init__(self, affinity, shape: tuple[int, ...], axes: str, storage: str) -> None:
        if axes not in ("zyx", "xyz"):
            raise ValueError(f"affinity_axes must be 'zyx' or 'xyz', got {axes!r}")
        if storage not in ("destination", "source"):
            raise ValueError(f"edge_storage must be 'destination' or 'source', got {storage!r}")
        if affinity.ndim != 4 or affinity.shape[0] not in (3, 6):
            raise ValueError(f"affinity must be (3 or 6, Z, Y, X), got shape {affinity.shape}")
        if tuple(affinity.shape[1:]) != tuple(shape):
            raise ValueError(f"affinity spatial shape {affinity.shape[1:]} != seg shape {shape}")
        is_float = affinity.dtype.newbyteorder("=") in (np.float16, np.float32, np.float64)
        is_uint8 = affinity.dtype == np.uint8
        if not (is_float or is_uint8):
            raise TypeError(
                f"affinity must have float16, float32, float64, or uint8 dtype, got {affinity.dtype}"
            )
        if is_float and affinity.size:
            lo = affinity.min()
            hi = affinity.max()
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise ValueError("affinity must contain only finite values")
            zero = affinity.dtype.type(0)
            one = affinity.dtype.type(1)
            if lo < zero or hi > one:
                raise ValueError(f"float affinity values must lie in [0, 1], got [{lo}, {hi}]")
        self.data = affinity
        self.has_long = affinity.shape[0] == 6
        self._is_uint8 = is_uint8
        self._order = (0, 1, 2) if axes == "zyx" else (2, 1, 0)
        self._at_far_end = storage == "destination"

    def _channel(self, axis: int, reach: int) -> int:
        return self._order[axis] + (0 if reach == 1 else 3)

    def at(self, axis: int, reach: int, zyx: np.ndarray) -> np.ndarray:
        """Scaled float64 edges from voxels ``zyx`` (N, 3) to ``reach`` further along ``axis``."""
        index = [zyx[:, 0], zyx[:, 1], zyx[:, 2]]
        if self._at_far_end:
            index[axis] = index[axis] + reach
        values = self.data[self._channel(axis, reach), index[0], index[1], index[2]]
        return self.scaled(values)

    def along(self, axis: int, reach: int, start: int, stop: int) -> np.ndarray:
        """View of the edges whose lower voxels span ``start:stop`` along ``axis``."""
        shift = reach if self._at_far_end else 0
        channel = self.data[self._channel(axis, reach)]
        return channel[_axis_slice(axis, start + shift, stop + shift)]

    def scaled(self, values: np.ndarray) -> np.ndarray:
        """Convert supported affinity values to float64 (``uint8`` scaled via ``value / 255.0``)."""
        arr = np.asarray(values, dtype=np.float64)
        return arr / 255.0 if self._is_uint8 else arr


def _mean_or_none(values: np.ndarray) -> float | None:
    return math.fsum(values.tolist()) / values.size if values.size else None


def _exact_mean_cmp(values: np.ndarray, threshold: float) -> int:
    """Exact sign (-1, 0, +1) of ``mean(values) - threshold`` via rational arithmetic."""
    vals = np.asarray(values, dtype=np.float64)
    approx = math.fsum(vals.tolist()) / vals.size
    if approx > threshold + 1e-6:
        return 1
    if approx < threshold - 1e-6:
        return -1
    uniq, counts = np.unique(vals, return_counts=True)
    total = sum((Fraction(float(v)) * int(c) for v, c in zip(uniq, counts)), Fraction(0))
    target = Fraction(float(threshold)) * int(vals.size)
    return 1 if total > target else (-1 if total < target else 0)


def _rounded(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


# ---------------------------------------------------------------- voxel clouds


@dataclass
class _Cloud:
    """One segment as a sparse voxel list, so cost follows voxels, not bounding boxes."""

    flat: np.ndarray  # sorted flat indices into the volume
    zyx: np.ndarray  # (N, 3) integer voxel coordinates
    radius: np.ndarray  # distance to the membrane in nm


def _clouds(vol: _Volume, labels: np.ndarray) -> Iterator[tuple[int, _Cloud]]:
    """Yield ``(compact label, cloud)`` for the requested labels.

    Labels are gathered in batches of bounded total size, each with one pass
    over the volume, so memory stays flat however many segments are requested.
    """
    compact = vol.compact.reshape(-1)
    distance = vol.distance.reshape(-1)
    filled = np.cumsum(vol.counts[labels]) // _CLOUD_BATCH_VOXELS
    batch_ends: np.ndarray = np.flatnonzero(np.diff(filled)) + 1
    for batch in np.split(labels, batch_ends):
        wanted: np.ndarray = np.zeros(vol.ids.size, dtype=bool)
        wanted[batch] = True
        flat = np.flatnonzero(wanted[compact])
        owner = compact[flat]
        order = np.argsort(owner, kind="stable")  # keeps flat indices ascending per label
        flat, owner = flat[order], owner[order]
        starts = np.asarray(np.searchsorted(owner, batch))
        stops = np.asarray(np.searchsorted(owner, batch, side="right"))
        for label, start, stop in zip(batch.tolist(), starts, stops):
            index = flat[start:stop]
            zyx = np.stack(np.unravel_index(index, vol.compact.shape), axis=1)
            yield (
                label,
                _Cloud(
                    flat=index,
                    zyx=zyx,
                    radius=distance[index].astype(np.float64),
                ),
            )


def _exact_sq_weights(spacing: np.ndarray) -> tuple[tuple[int, int, int], int]:
    """Exact integer squared-spacing weights ``(w0, w1, w2)`` over ``2**exp``."""
    fracs = [Fraction(float(s)) for s in spacing]
    shifts = [int(f.denominator).bit_length() - 1 for f in fracs]
    exp = max(2 * e for e in shifts)
    weights = tuple((f.numerator * f.numerator) << (exp - 2 * e) for f, e in zip(fracs, shifts))
    return (weights[0], weights[1], weights[2]), exp


def _betti1_cubical(zyx: np.ndarray, max_box_voxels: int = 8_000_000) -> int | None:
    """Exact 1st Betti number (independent 3D tunnels/loops) of a 26-connected voxel complex.

    Uses the 3D Euler-Poincaré identity ``b1 = b0 + b2 - (V0 - E1 + F2 - C3)``
    with 26-connected foreground and 6-connected background on the padded
    bounding box. Enclosed cavities (``b2``) cancel cleanly and do not count as
    tunnels; the result is exact and invariant under all 48 cube symmetries.
    Returns ``None`` if the bounding box exceeds ``max_box_voxels`` so callers
    can fail closed instead of assuming zero tunnels.
    """
    if zyx.shape[0] < 4:
        return 0
    lo = zyx.min(axis=0)
    hi = zyx.max(axis=0)
    sz = int(hi[0] - lo[0] + 3)
    sy = int(hi[1] - lo[1] + 3)
    sx = int(hi[2] - lo[2] + 3)
    if sz * sy * sx > max_box_voxels:
        return None
    m: np.ndarray = np.zeros((sz, sy, sx), dtype=bool)
    m[zyx[:, 0] - lo[0] + 1, zyx[:, 1] - lo[1] + 1, zyx[:, 2] - lo[2] + 1] = True
    c3 = int(m.sum())
    f2 = (
        int((m[:-1, :, :] | m[1:, :, :]).sum())
        + int((m[:, :-1, :] | m[:, 1:, :]).sum())
        + int((m[:, :, :-1] | m[:, :, 1:]).sum())
    )
    e1 = (
        int((m[:-1, :-1, :] | m[:-1, 1:, :] | m[1:, :-1, :] | m[1:, 1:, :]).sum())
        + int((m[:-1, :, :-1] | m[:-1, :, 1:] | m[1:, :, :-1] | m[1:, :, 1:]).sum())
        + int((m[:, :-1, :-1] | m[:, :-1, 1:] | m[:, 1:, :-1] | m[:, 1:, 1:]).sum())
    )
    v0 = int(
        (
            m[:-1, :-1, :-1]
            | m[:-1, :-1, 1:]
            | m[:-1, 1:, :-1]
            | m[:-1, 1:, 1:]
            | m[1:, :-1, :-1]
            | m[1:, :-1, 1:]
            | m[1:, 1:, :-1]
            | m[1:, 1:, 1:]
        ).sum()
    )
    chi = v0 - e1 + f2 - c3
    _, b0 = ndimage.label(m, structure=np.ones((3, 3, 3), dtype=np.int8))
    _, n_bg = ndimage.label(~m)
    return int(b0 + (n_bg - 1) - chi)


def _grid_edges(cloud: _Cloud, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """6-neighbour edges within a cloud as ``(u, v, axis)`` with ``v`` one step up."""
    steps = (shape[1] * shape[2], shape[2], 1)
    us: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    axes: list[np.ndarray] = []
    for axis in range(3):
        u = np.flatnonzero(cloud.zyx[:, axis] + 1 < shape[axis])
        target = cloud.flat[u] + steps[axis]
        v = np.minimum(np.searchsorted(cloud.flat, target), cloud.flat.size - 1)
        hit = cloud.flat[v] == target
        us.append(u[hit])
        vs.append(v[hit])
        axes.append(np.full(int(hit.sum()), axis, dtype=np.int8))
    return np.concatenate(us), np.concatenate(vs), np.concatenate(axes)


def _find(cloud: _Cloud, flat: np.ndarray) -> np.ndarray:
    """Index of each flat voxel index within the cloud, or -1 when absent."""
    at = np.minimum(np.searchsorted(cloud.flat, flat), cloud.flat.size - 1)
    return np.where(cloud.flat[at] == flat, at, -1)


# ------------------------------------------------------------- axon: false merge


def _prod_le(counts: Iterable[int], limit: int) -> bool:
    """Return whether the product of positive counts is at most ``limit`` without big ints."""
    prod = 1
    for count in counts:
        prod *= count
        if prod > limit:
            return False
    return True


def _sum3_cols(arr: np.ndarray) -> np.ndarray:
    """Sum an ``(N, 3)`` array row-wise identically across all 48 signed axis permutations."""
    s = np.sort(arr, axis=1)
    return (s[:, 0] + s[:, 2]) + s[:, 1]


def _dot3_rows(pts: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Row-wise 3D dot product bit-identical across all 48 signed axis permutations."""
    return _sum3_cols(pts * vec)


def _canonical_top_eigvec(cov: np.ndarray) -> np.ndarray:
    """Top eigenvector of a 3x3 symmetric matrix via 48-symmetry canonical form."""
    best_key: tuple[float, ...] | None = None
    best_canon = cov
    tied: list[tuple[tuple[int, ...], np.ndarray]] = []
    for perm in itertools.permutations((0, 1, 2)):
        m = cov[np.ix_(perm, perm)]
        a, b, c = float(m[0, 1]), float(m[0, 2]), float(m[1, 2])
        s0 = 1.0
        s1 = -1.0 if a < 0.0 else 1.0
        s2 = -1.0 if b < 0.0 else 1.0
        if a == 0.0 and b == 0.0:
            if c < 0.0:
                s1 = -1.0
        elif a == 0.0:
            if s2 * c < 0.0:
                s1 = -1.0
        elif b == 0.0:
            if s1 * c < 0.0:
                s2 = -1.0
        signs = np.array([s0, s1, s2], dtype=np.float64)
        canon = m * np.outer(signs, signs)
        canon[canon == 0.0] = 0.0
        key = (
            float(canon[0, 0]),
            float(canon[1, 1]),
            float(canon[2, 2]),
            float(canon[0, 1]),
            float(canon[0, 2]),
            float(canon[1, 2]),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_canon = canon
            tied = [(perm, signs)]
        elif key == best_key:
            tied.append((perm, signs))
    eig_c = np.linalg.eigh(best_canon)[1][:, -1]
    mapped: list[np.ndarray] = []
    for perm, signs in tied:
        vec_c = signs * eig_c
        out: np.ndarray = np.empty(3, dtype=np.float64)
        for idx, ax in enumerate(perm):
            out[ax] = vec_c[idx]
        mapped.append(out)
    if len(mapped) == 1:
        return mapped[0]
    ref = mapped[0]
    aligned = [ref]
    for vec in mapped[1:]:
        dot = math.fsum((vec * ref).tolist())
        if abs(dot) <= 0.99:
            return ref
        aligned.append(-vec if dot < 0.0 else vec)
    avg = np.array([math.fsum([v[k] for v in aligned]) for k in range(3)], dtype=np.float64)
    norm = math.sqrt(math.fsum((avg * avg).tolist()))
    return avg / norm if norm > 0.0 else ref


def _exact_weighted_cov(pts: np.ndarray, wt: np.ndarray | None = None) -> np.ndarray:
    """Order- and reflection-invariant 3x3 weighted scatter matrix via Shewchuk math.fsum."""
    if wt is None:
        wsum = float(pts.shape[0])
        mean = np.array([math.fsum(pts[:, k].tolist()) / wsum for k in range(3)], dtype=np.float64)
        diff = pts - mean
        cov: np.ndarray = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(i, 3):
                cov[i, j] = cov[j, i] = math.fsum((diff[:, i] * diff[:, j]).tolist())
        return cov
    wsum = math.fsum(wt.tolist())
    mean = np.array(
        [math.fsum((wt * pts[:, k]).tolist()) / wsum for k in range(3)], dtype=np.float64
    )
    diff = pts - mean
    cov = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(i, 3):
            cov[i, j] = cov[j, i] = math.fsum((wt * (diff[:, i] * diff[:, j])).tolist())
    return cov


def _local_side(offsets: np.ndarray, reach: float) -> tuple[bool, np.ndarray]:
    """Describe one side of a contact from its voxels near the contact.

    Returns whether the piece runs past the contact on both sides (the contact
    sits on its flank) and its unit direction pointing away from the contact.
    """
    axis = _canonical_top_eigvec(_exact_weighted_cov(offsets))
    along = _dot3_rows(offsets, axis)
    if math.fsum(along.tolist()) < 0.0:
        axis, along = -axis, -along
    return bool(min(-float(along.min()), float(along.max())) >= 0.5 * reach), axis


def _interface_affinity(
    aff: _Affinity, cloud: _Cloud, part: np.ndarray, u, v, axis, shape
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled float64 unit and centred distance-3 affinity samples across an interface.

    A distance-3 edge is used only when it straddles the contact symmetrically
    and both of its ends lie in the two parts being separated.
    """
    steps = (shape[1] * shape[2], shape[2], 1)
    unit, long = [], []
    for a in range(3):
        on_axis = axis == a
        if not on_axis.any():
            continue
        lower, upper = u[on_axis], v[on_axis]
        unit.append(aff.at(a, 1, cloud.zyx[lower]))
        if not aff.has_long:
            continue
        inside = (cloud.zyx[lower, a] >= 1) & (cloud.zyx[upper, a] + 1 < shape[a])
        lower, upper = lower[inside], upper[inside]
        before = _find(cloud, cloud.flat[lower] - steps[a])
        after = _find(cloud, cloud.flat[upper] + steps[a])
        ok = (before >= 0) & (after >= 0)
        ok[ok] = (part[before[ok]] == part[lower[ok]]) & (part[after[ok]] == part[upper[ok]])
        long.append(aff.at(a, 3, cloud.zyx[before[ok]]))
    unit_vals = np.concatenate(unit) if unit else np.empty(0, dtype=np.float64)
    long_vals = np.concatenate(long) if long else np.empty(0, dtype=np.float64)
    return unit_vals, long_vals


def _find_cut(
    cloud: _Cloud,
    r_med_nm: float,
    vol: _Volume,
    aff: _Affinity | None,
    cfg: CellTypeECConfig,
    abstain: Counter,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    weighted: sparse.csr_matrix | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]] | None:
    """Split one axon-class segment at pinch junctions between tubes.

    Returns the piece index of every voxel (0 keeps the label) and the evidence
    for each cut interface, or ``None`` when nothing is cut.
    """
    shape = vol.compact.shape
    spacing = vol.spacing
    n = cloud.flat.size
    u, v, axis = _grid_edges(cloud, shape) if edges is None else edges

    # Cores: connected groups of deep voxels. A pinch separates them.
    core = cloud.radius >= cfg.cut_core_radius_fraction * r_med_nm
    deep = core[u] & core[v]
    graph = sparse.coo_matrix((np.ones(int(deep.sum()), np.int8), (u[deep], v[deep])), (n, n))
    group = csgraph.connected_components(graph, directed=False)[1]
    core_index = np.flatnonzero(core)
    if core_index.size == 0:
        return None
    names, member, sizes = np.unique(group[core_index], return_inverse=True, return_counts=True)
    low = np.full((names.size, 3), np.iinfo(np.int64).max, dtype=np.int64)
    high = np.full((names.size, 3), np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(low, member, cloud.zyx[core_index])
    np.maximum.at(high, member, cloud.zyx[core_index])
    seeds = np.flatnonzero(
        (sizes >= cfg.cut_min_core_voxels)
        & (_norm3_rows((high - low) * spacing) / 1e3 >= cfg.cut_min_side_extent_um)
    )
    if seeds.size < 2:
        return None

    # Every voxel joins the core it reaches first along the segment. Edge
    # weights combine physical distance with decision-tier affinity and
    # neck-thinness penalties so equidistant necks snap symmetrically onto the
    # predicted membrane (or narrowest cross-section) under reflection.
    part_of_group = np.zeros(names.size, dtype=np.int32)
    part_of_group[seeds] = np.arange(1, seeds.size + 1)
    seed_part: np.ndarray = np.zeros(n, dtype=np.int32)
    seed_part[core_index] = part_of_group[member]
    r_scale = max(float(cloud.radius.max()), 1.0)
    r_edge = 0.5 * (cloud.radius[u] + cloud.radius[v])
    ew = spacing[axis] * (1.0 + 0.1 * (1.0 - r_edge / r_scale))
    if aff is not None:
        steps = (shape[1] * shape[2], shape[2], 1)
        for ax in range(3):
            on_ax = axis == ax
            if not on_ax.any():
                continue
            lu, lv = u[on_ax], v[on_ax]
            u_aff = aff.at(ax, 1, cloud.zyx[lu])
            hi_aff = u_aff
            lo_aff = u_aff
            if aff.has_long:
                inside = (cloud.zyx[lu, ax] >= 1) & (cloud.zyx[lv, ax] + 1 < shape[ax])
                if inside.any():
                    in_idx = np.flatnonzero(inside)
                    before = _find(cloud, cloud.flat[lu[in_idx]] - steps[ax])
                    after = _find(cloud, cloud.flat[lv[in_idx]] + steps[ax])
                    ok = (before >= 0) & (after >= 0)
                    if ok.any():
                        hi_aff = u_aff.copy()
                        lo_aff = u_aff.copy()
                        l_aff = aff.at(ax, 3, cloud.zyx[before[ok]])
                        hi_aff[in_idx[ok]] = np.maximum(u_aff[in_idx[ok]], l_aff)
                        lo_aff[in_idx[ok]] = np.minimum(u_aff[in_idx[ok]], l_aff)
            vetoed = hi_aff >= cfg.cut_veto_affinity
            confirmed = hi_aff <= cfg.cut_low_affinity
            pen = np.where(
                vetoed,
                0.25 * (1.0 - hi_aff) + 0.05 * (1.0 - lo_aff),
                np.where(
                    confirmed,
                    5.0 + 0.5 * (1.0 - hi_aff) + 0.1 * (1.0 - lo_aff),
                    2.0 + 0.5 * (1.0 - hi_aff) + 0.1 * (1.0 - lo_aff),
                ),
            )
            ew[on_ax] += spacing[ax] * pen

    if weighted is None:
        weighted = sparse.csr_matrix((spacing[axis], (u, v)), (n, n))
    n_comp_w, comp = csgraph.connected_components(weighted, directed=False)
    cloud_center = 0.5 * (cloud.zyx.min(axis=0) + cloud.zyx.max(axis=0))
    # Keep at most one detached-component KD-tree at a time so multi-component
    # volumes stay O(N) instead of retaining O(C * N) coordinates.
    det_iso = float(spacing[0]) == float(spacing[1]) == float(spacing[2])
    det_iso_sq = float(spacing[0]) * float(spacing[0])
    det_perm = _canon_spacing_perm(spacing)
    (det_w0, det_w1, det_w2), det_exp = _exact_sq_weights(spacing)
    det_denom = 1 << det_exp
    det_max_extent_nm = float(
        np.max((cloud.zyx.max(axis=0) - cloud.zyx.min(axis=0)).astype(np.float64) * spacing)
    )
    cached_comp_id = -1
    cached_ref: tuple[cKDTree, tuple[int, int, int], np.ndarray] | None = None

    def detached_ref(comp_id: int) -> tuple[cKDTree, tuple[int, int, int], np.ndarray] | None:
        nonlocal cached_comp_id, cached_ref
        if n_comp_w <= 1:
            return None
        if comp_id != cached_comp_id:
            cached_ref = None
            cached_comp_id = comp_id
            other_idx = np.flatnonzero(comp != comp_id)
            if other_idx.size:
                other_zyx = cloud.zyx[other_idx]
                other_pts = (other_zyx - cloud_center) * spacing
                other_sum = (
                    int(other_zyx[:, 0].sum()),
                    int(other_zyx[:, 1].sum()),
                    int(other_zyx[:, 2].sum()),
                )
                # Build the KD-tree on exact integer grid coordinates when
                # isotropic (zero float rounding error) or in canonical spacing
                # order when anisotropic; near-tied neighbors are then resolved
                # via exact binary-rational squared distances across all 48 symmetries.
                tree_pts = (
                    other_zyx.astype(np.float64)
                    if det_iso
                    else np.ascontiguousarray(other_pts[:, det_perm])
                )
                cached_ref = (cKDTree(tree_pts), other_sum, other_zyx)
        return cached_ref

    def detached_dists(comp_id: int, idx: np.ndarray) -> tuple[float, float, float, float, float]:
        ref = detached_ref(comp_id)
        if ref is None or idx.size == 0:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        tree, other_sum, other_zyx = ref
        zyx_i = cloud.zyx[idx]
        if det_iso:
            q_pts = zyx_i.astype(np.float64)
            _, nn = tree.query(q_pts)
            diff_zyx = (zyx_i - other_zyx[nn]).astype(np.int64)
            d_sq = (
                diff_zyx[:, 0] * diff_zyx[:, 0]
                + diff_zyx[:, 1] * diff_zyx[:, 1]
                + diff_zyx[:, 2] * diff_zyx[:, 2]
            )
            dists = np.sqrt(d_sq.astype(np.float64) * det_iso_sq)
        else:
            pts = (zyx_i - cloud_center) * spacing
            q_pts = np.ascontiguousarray(pts[:, det_perm])
            n_other = other_zyx.shape[0]
            if n_other == 1:
                nn = np.zeros(idx.size, dtype=np.int64)
            else:
                d2, nn2 = tree.query(q_pts, k=2)
                nn = np.asarray(nn2[:, 0], dtype=np.int64).copy()
                abs_tol = 1e-9 * max(det_max_extent_nm, float(spacing.max()))
                tol = np.maximum(d2[:, 0] * 1e-9, abs_tol)
                near = np.flatnonzero(d2[:, 1] <= d2[:, 0] + tol)
                if near.size:
                    cand_lists = tree.query_ball_point(q_pts[near], r=d2[near, 0] + tol[near])
                    for k_idx, i in enumerate(near.tolist()):
                        cand = cand_lists[k_idx]
                        if not cand:
                            continue
                        qz = int(zyx_i[i, 0])
                        qy = int(zyx_i[i, 1])
                        qx = int(zyx_i[i, 2])
                        best_j = int(nn[i])
                        dz0 = qz - int(other_zyx[best_j, 0])
                        dy0 = qy - int(other_zyx[best_j, 1])
                        dx0 = qx - int(other_zyx[best_j, 2])
                        best_sq = det_w0 * dz0 * dz0 + det_w1 * dy0 * dy0 + det_w2 * dx0 * dx0
                        for j in cand:
                            dz = qz - int(other_zyx[j, 0])
                            dy = qy - int(other_zyx[j, 1])
                            dx = qx - int(other_zyx[j, 2])
                            sq = det_w0 * dz * dz + det_w1 * dy * dy + det_w2 * dx * dx
                            if sq < best_sq:
                                best_sq = sq
                                best_j = int(j)
                        nn[i] = best_j
            diff_zyx = np.abs(zyx_i - other_zyx[nn])
            dists = np.fromiter(
                (
                    math.sqrt((det_w0 * dz * dz + det_w1 * dy * dy + det_w2 * dx * dx) / det_denom)
                    for dz, dy, dx in diff_zyx.tolist()
                ),
                dtype=np.float64,
                count=idx.size,
            )
        d_min_o = round(float(dists.min()), 6)
        d_q01_o = round(float(np.quantile(dists, 0.01)), 6)
        d_q10_o = round(float(np.quantile(dists, 0.10)), 6)
        d_mean_o = round(math.fsum(dists.tolist()) / dists.size, 6)
        n_i = int(idx.size)
        n_o = int(other_zyx.shape[0])
        sz = int(zyx_i[:, 0].sum()) * n_o - other_sum[0] * n_i
        sy = int(zyx_i[:, 1].sum()) * n_o - other_sum[1] * n_i
        sx = int(zyx_i[:, 2].sum()) * n_o - other_sum[2] * n_i
        cen_num = det_w0 * sz * sz + det_w1 * sy * sy + det_w2 * sx * sx
        cen_den = (n_i * n_o) ** 2 * det_denom
        d_cen_o = round(math.sqrt(cen_num / cen_den), 6)
        return (d_min_o, d_q01_o, d_q10_o, d_mean_o, d_cen_o)

    # Run exact multi-source Dijkstra from uniform virtual core hubs so no
    # artificial offset can cancel real affinity differences or hide ties.
    k_seeds = int(seeds.size)
    seed_nodes = np.flatnonzero(seed_part)
    seed_labels = seed_part[seed_nodes]
    hub_u = n + seed_labels - 1
    hub_w: np.ndarray = np.full(seed_nodes.size, 1e-3 * float(spacing.min()), dtype=np.float64)
    aug_graph = sparse.csr_matrix(
        (
            np.concatenate([ew, hub_w]),
            (np.concatenate([u, hub_u]), np.concatenate([v, seed_nodes])),
        ),
        (n + k_seeds, n + k_seeds),
    )
    d_min, _, source = csgraph.dijkstra(
        aug_graph,
        directed=False,
        indices=np.arange(n, n + k_seeds, dtype=np.int64),
        min_only=True,
        return_predecessors=True,
    )
    d_min = d_min[:n]
    part = np.where(source[:n] >= n, source[:n] - n + 1, 0).astype(np.int32)

    crossing = (part[u] != part[v]) & (part[u] > 0) & (part[v] > 0)
    if not crossing.any():
        return None
    face_area = np.array(
        [spacing[1] * spacing[2], spacing[0] * spacing[2], spacing[0] * spacing[1]]
    )
    reach = cfg.cut_tangent_radius_um * 1e3
    continuation_cos = np.cos(np.deg2rad(cfg.cut_continuation_max_angle_deg))

    def eval_interface(
        p_arr: np.ndarray, a_id: int, b_id: int
    ) -> tuple[
        bool, str | None, tuple[int, float, float, float, float, float], dict[str, Any] | None
    ]:
        here = ((p_arr[u] == a_id) & (p_arr[v] == b_id)) | ((p_arr[u] == b_id) & (p_arr[v] == a_id))
        if not here.any():
            return False, "cut_side_not_substantial", (0, 0.0, 0.0, 0.0, 0.0, 0.0), None
        eu, ev, eaxis = u[here], v[here], axis[here]
        mid_zyx = 0.5 * (
            np.minimum(cloud.zyx[eu].min(axis=0), cloud.zyx[ev].min(axis=0))
            + np.maximum(cloud.zyx[eu].max(axis=0), cloud.zyx[ev].max(axis=0))
        )
        rel_eu = (cloud.zyx[eu] - mid_zyx) * spacing
        rel_ev = (cloud.zyx[ev] - mid_zyx) * spacing
        mid_pts = 0.5 * (rel_eu + rel_ev)
        centre = np.array(
            [math.fsum(mid_pts[:, k].tolist()) / mid_pts.shape[0] for k in range(3)],
            dtype=np.float64,
        )
        pair_members = {a_id: np.flatnonzero(p_arr == a_id), b_id: np.flatnonzero(p_arr == b_id)}
        sides: list[tuple[bool, np.ndarray, float]] = []
        for p_id in (a_id, b_id):
            mp = pair_members[p_id]
            offsets = (cloud.zyx[mp] - mid_zyx) * spacing - centre
            near = np.sqrt(_sum3_cols(offsets * offsets)) <= reach * (1.0 + 1e-9)
            if near.sum() < 3:
                sides = []
                break
            through, direction = _local_side(offsets[near], reach)
            sides.append((through, direction, float(cloud.radius[mp][near].max())))
        if not sides or any(
            pair_members[p_id].size < cfg.cut_min_side_voxels
            or _norm3_vec(
                (
                    cloud.zyx[pair_members[p_id]].max(axis=0)
                    - cloud.zyx[pair_members[p_id]].min(axis=0)
                )
                * spacing
            )
            / 1e3
            < cfg.cut_min_side_extent_um
            for p_id in (a_id, b_id)
        ):
            return False, "cut_side_not_substantial", (0, 0.0, 0.0, 0.0, 0.0, 0.0), None
        local_radius = min(sides[0][2], sides[1][2])
        neck = float(max(cloud.radius[eu].max(), cloud.radius[ev].max()))
        counts_ax = np.bincount(eaxis, minlength=3)
        area = math.fsum(float(counts_ax[k]) * float(face_area[k]) for k in range(3))
        if (
            neck > cfg.cut_max_neck_ratio * local_radius
            or area > cfg.cut_max_interface_ratio * np.pi * local_radius**2
        ):
            return False, "cut_not_constricted", (0, 0.0, 0.0, 0.0, 0.0, 0.0), None
        if sides[0][0] and sides[1][0]:
            geometry = "cross"
        elif (
            not sides[0][0]
            and not sides[1][0]
            and math.fsum((sides[0][1] * sides[1][1]).tolist()) <= -continuation_cos
        ):
            geometry = "continuation"
        else:
            geometry = "junction"
        unit = long = None
        sample_arrays: list[np.ndarray] = []
        if aff is not None:
            u_vals, l_vals = _interface_affinity(aff, cloud, p_arr, eu, ev, eaxis, shape)
            unit = _mean_or_none(u_vals)
            long = _mean_or_none(l_vals)
            sample_arrays = [arr for arr in (u_vals, l_vals) if arr.size]
        confirmed = bool(sample_arrays) and all(
            _exact_mean_cmp(arr, cfg.cut_low_affinity) <= 0 for arr in sample_arrays
        )
        if sample_arrays and any(
            _exact_mean_cmp(arr, cfg.cut_veto_affinity) >= 0 for arr in sample_arrays
        ):
            return False, "cut_affinity_veto", (0, 0.0, 0.0, 0.0, 0.0, 0.0), None
        if geometry == "cross" or confirmed:
            aff_means = [v for v in (unit, long) if v is not None]
            hi_m = max(aff_means) if aff_means else 0.0
            lo_m = min(aff_means) if aff_means else 0.0
            score = (
                1 if confirmed else 0,
                round(-hi_m, 9),
                round(-lo_m, 9),
                round(-(unit if unit is not None else 0.0), 9),
                round(-neck, 6),
                round(-area, 6),
            )
            info = {
                "geometry": geometry,
                "centre_zyx": [int(round(c / s + o)) for c, s, o in zip(centre, spacing, mid_zyx)],
                "neck_radius_nm": _rounded(neck, 1),
                "neck_ratio": _rounded(neck / local_radius),
                "interface_area_um2": _rounded(area / 1e6, 6),
                "affinity_unit": _rounded(unit),
                "affinity_long": _rounded(long),
            }
            return True, None, score, info
        if geometry == "continuation":
            return False, "cut_smooth_continuation", (0, 0.0, 0.0, 0.0, 0.0, 0.0), None
        return False, "cut_ambiguous_junction", (0, 0.0, 0.0, 0.0, 0.0, 0.0), None

    def resolve_partition(
        p_init: np.ndarray,
    ) -> tuple[
        np.ndarray,
        list[tuple[int, int, tuple[int, float, float, float, float, float], dict[str, Any]]],
        Counter,
    ]:
        """Validate every actual piece boundary to fixed point so no veto can be bypassed."""

        def find_root(p_map: dict[int, int], i: int) -> int:
            while p_map[i] != i:
                p_map[i] = p_map[p_map[i]]
                i = p_map[i]
            return i

        p_cur = p_init.copy()
        abstain_local: Counter = Counter()
        while True:
            cross_cur = (p_cur[u] != p_cur[v]) & (p_cur[u] > 0) & (p_cur[v] > 0)
            if not cross_cur.any():
                return p_cur, [], abstain_local
            cu_c, cv_c = u[cross_cur], v[cross_cur]
            pairs = sorted(
                set(
                    zip(
                        np.minimum(p_cur[cu_c], p_cur[cv_c]).tolist(),
                        np.maximum(p_cur[cu_c], p_cur[cv_c]).tolist(),
                    )
                )
            )
            present = sorted({x for pair in pairs for x in pair})
            parent = {lab: lab for lab in present}

            approved: list[
                tuple[int, int, tuple[int, float, float, float, float, float], dict[str, Any]]
            ] = []
            merged_any = False
            for a_id, b_id in pairs:
                ok, rsn, sc, info = eval_interface(p_cur, a_id, b_id)
                if ok and info is not None:
                    approved.append((a_id, b_id, sc, info))
                else:
                    abstain_local[rsn] += 1
                    ra, rb = find_root(parent, a_id), find_root(parent, b_id)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
                        merged_any = True
            if not merged_any:
                return p_cur, approved, abstain_local
            for a_id, b_id, _, _ in approved:
                if find_root(parent, a_id) == find_root(parent, b_id):
                    abstain_local["cut_not_separating"] += 1
            remap: np.ndarray = np.arange(int(p_cur.max()) + 1, dtype=np.int32)
            for lab in present:
                remap[lab] = find_root(parent, lab)
            p_cur = remap[p_cur]

    # Detect actual competing shortest-path distances across ALL crossing cores
    # via sparse reduced-cost Dijkstra from near-tie crossing edges so memory
    # stays O(N) even with thousands of cores, partition tied voxels by exact
    # per-voxel admissible candidate sets, and resolve interacting zones jointly.
    cu0, cv0 = u[crossing], v[crossing]
    if cu0.size:
        tie_rel = 1e-12
        fin_d = np.isfinite(d_min)
        comp_dmax = np.zeros(n_comp_w, dtype=np.float64)
        if fin_d.any():
            np.maximum.at(comp_dmax, comp[fin_d], d_min[fin_d])
        min_step = float(spacing.min())
        comp_eps = tie_rel * comp_dmax + 1e-12 * min_step

        ew_c = ew[crossing]
        pu, pv = part[cu0], part[cv0]
        du, dv = d_min[cu0], d_min[cv0]
        eps_u = comp_eps[comp[cu0]]
        eps_v = comp_eps[comp[cv0]]

        heap: list[tuple[float, float, int, int]] = []
        extra_dists: dict[int, dict[int, float]] = {}
        max_tie_entries = 2_000_000
        total_entries = 0
        tie_budget_exceeded: set[int] = set()
        seed_comps: set[int] = set()

        for src_d, dst_d, dst_nodes, src_cores, dst_eps in (
            (du, dv, cv0, pu, eps_v),
            (dv, du, cu0, pv, eps_u),
        ):
            d_arr = src_d + ew_c
            ok = np.isfinite(d_arr) & ((d_arr - dst_d) <= dst_eps)
            if not ok.any():
                continue
            ok_nodes = dst_nodes[ok]
            seed_comps.update(comp[ok_nodes].tolist())
            if tie_budget_exceeded:
                continue
            for node, core, dist, diff in zip(
                ok_nodes.tolist(),
                src_cores[ok].tolist(),
                d_arr[ok].tolist(),
                (d_arr[ok] - dst_d[ok]).tolist(),
            ):
                m_n = extra_dists.get(node)
                if m_n is None:
                    extra_dists[node] = {core: dist}
                    total_entries += 1
                else:
                    prev = m_n.get(core)
                    if prev is not None and dist >= prev:
                        continue
                    if prev is None:
                        total_entries += 1
                    m_n[core] = dist
                if total_entries > max_tie_entries:
                    tie_budget_exceeded.update(seed_comps)
                    break
                heapq.heappush(heap, (max(0.0, diff), dist, core, node))

        if tie_budget_exceeded:
            tie_budget_exceeded.update(seed_comps)
            heap.clear()
            extra_dists.clear()

        if heap:
            ew_csr = sparse.csr_matrix(
                (
                    np.concatenate([ew, ew]),
                    (np.concatenate([u, v]), np.concatenate([v, u])),
                ),
                (n, n),
            )
            indptr, indices, data = ew_csr.indptr, ew_csr.indices, ew_csr.data
            while heap:
                _, dist, core, node = heapq.heappop(heap)
                if dist > extra_dists[node].get(core, math.inf):
                    continue
                lim_eps = float(comp_eps[int(comp[node])])
                for ei in range(int(indptr[node]), int(indptr[node + 1])):
                    nb = int(indices[ei])
                    if int(part[nb]) == core:
                        continue
                    ndist = dist + float(data[ei])
                    ndiff = ndist - float(d_min[nb])
                    if ndiff > lim_eps:
                        continue
                    m_nb = extra_dists.get(nb)
                    if m_nb is None:
                        extra_dists[nb] = {core: ndist}
                        total_entries += 1
                    else:
                        prev = m_nb.get(core)
                        if prev is not None and ndist >= prev:
                            continue
                        if prev is None:
                            total_entries += 1
                        m_nb[core] = ndist
                    if total_entries > max_tie_entries:
                        tie_budget_exceeded.update(seed_comps)
                        heap.clear()
                        extra_dists.clear()
                        break
                    heapq.heappush(heap, (max(0.0, ndiff), ndist, core, nb))

        cand_id: np.ndarray = np.full(n, -1, dtype=np.int32)
        cand_lut: dict[tuple[int, ...], int] = {}
        cand_sets: list[list[int]] = []
        tied_list: list[int] = []
        for node, m_n in extra_dists.items():
            if int(comp[node]) in tie_budget_exceeded:
                continue
            lim_node = float(d_min[node]) * (1.0 + tie_rel)
            hits = [c for c, d_c in m_n.items() if d_c <= lim_node]
            if not hits:
                continue
            c_tuple = tuple(sorted([int(part[node]), *hits]))
            cid = cand_lut.get(c_tuple)
            if cid is None:
                cid = len(cand_sets)
                cand_lut[c_tuple] = cid
                cand_sets.append(list(c_tuple))
            cand_id[node] = cid
            tied_list.append(node)
        tied_idx = np.array(sorted(tied_list), dtype=np.int32)
        ambiguous_comps: set[int] = set(tie_budget_exceeded)

        if tied_idx.size:
            # Only connect tied voxels that share the EXACT same admissible
            # shortest-path candidate set so no voxel can be assigned to a
            # strictly farther core.
            keep_e = (cand_id[u] >= 0) & (cand_id[u] == cand_id[v])
            t_pos: np.ndarray = np.full(n, -1, dtype=np.int32)
            t_pos[tied_idx] = np.arange(tied_idx.size, dtype=np.int32)
            zg = sparse.coo_matrix(
                (np.ones(int(keep_e.sum()), dtype=np.int8), (t_pos[u[keep_e]], t_pos[v[keep_e]])),
                (tied_idx.size, tied_idx.size),
            )
            n_zones, z_comp = csgraph.connected_components(zg, directed=False)
            zc_ord = np.argsort(z_comp, kind="stable")
            zc_bounds: np.ndarray = np.asarray(
                np.searchsorted(z_comp[zc_ord], np.arange(n_zones + 1))
            )
            zones = [tied_idx[zc_ord[zc_bounds[zi] : zc_bounds[zi + 1]]] for zi in range(n_zones)]
            zone_cands = [cand_sets[int(cand_id[z[0]])] for z in zones]

            z_of_node: np.ndarray = np.full(n, -1, dtype=np.int32)
            z_of_node[tied_idx] = z_comp
            zu_m = (z_of_node[u] >= 0) & (z_of_node[v] < 0)
            zv_m = (z_of_node[v] >= 0) & (z_of_node[u] < 0)
            all_zid = np.concatenate([z_of_node[u[zu_m]], z_of_node[v[zv_m]]])
            all_zn = np.concatenate([u[zu_m], v[zv_m]])
            all_np = np.concatenate([part[v[zu_m]], part[u[zv_m]]])
            all_na = np.concatenate([axis[zu_m], axis[zv_m]])
            all_nw = np.concatenate([ew[zu_m], ew[zv_m]])
            if all_zid.size:
                z_ord = np.argsort(all_zid, kind="stable")
                all_zid = all_zid[z_ord]
                all_zn = all_zn[z_ord]
                all_np = all_np[z_ord]
                all_na = all_na[z_ord]
                all_nw = all_nw[z_ord]
                z_bounds: np.ndarray = np.asarray(np.searchsorted(all_zid, np.arange(n_zones + 1)))
            else:
                z_bounds = np.zeros(n_zones + 1, dtype=np.int64)

            zone_hists: list[dict[int, tuple[int, ...]]] = []
            zone_local_scores: list[dict[int, tuple[int, tuple[int, ...]]]] = []
            zone_ew_sigs: list[dict[int, tuple[float, ...]]] = []
            zone_pure_plane: list[bool] = []
            zone_direct_cores: list[frozenset[int]] = []
            zone_geom: list[tuple[np.ndarray, np.ndarray]] = []
            for zi, (z, cands_z) in enumerate(zip(zones, zone_cands)):
                s0, s1 = int(z_bounds[zi]), int(z_bounds[zi + 1])
                z_nodes = all_zn[s0:s1]
                nbr_parts = all_np[s0:s1]
                nbr_axes = all_na[s0:s1]
                nbr_ews = all_nw[s0:s1]
                h_map = {
                    k_c: tuple(int((nbr_axes[nbr_parts == k_c] == ax).sum()) for ax in range(3))
                    for k_c in cands_z
                }
                zone_hists.append(h_map)
                zone_direct_cores.append(frozenset(k_c for k_c in cands_z if any(h_map[k_c])))
                # Axis-permutation-invariant entry-axis uniqueness: prefer a unique
                # stem entering along an axis unshared by other candidate cores.
                axis_sharing = [sum(1 for c in cands_z if h_map[c][ax] > 0) for ax in range(3)]
                zone_local_scores.append(
                    {
                        k_c: (
                            -sum(axis_sharing[ax] for ax in range(3) if h_map[k_c][ax] > 0)
                            if any(h_map[k_c])
                            else -999,
                            tuple(sorted(h_map[k_c], reverse=True)),
                        )
                        for k_c in cands_z
                    }
                )
                zone_ew_sigs.append(
                    {
                        k_c: tuple(
                            sorted(round(float(w_v), 6) for w_v in nbr_ews[nbr_parts == k_c])
                        )
                        for k_c in cands_z
                    }
                )
                # A tie zone is a pure 1-voxel symmetry plane only when every voxel
                # in the zone directly touches uniquely-owned neighbours of every
                # competing core (no attached branch, stub, or thick interior slab).
                zone_pure_plane.append(
                    all(len(set(z_nodes[nbr_parts == k_c].tolist())) == z.size for k_c in cands_z)
                )
                z_orig = 0.5 * (cloud.zyx[z].min(axis=0) + cloud.zyx[z].max(axis=0))
                z_rel = (cloud.zyx[z] - z_orig) * spacing
                z_mean = np.array(
                    [math.fsum(z_rel[:, k].tolist()) / z.size for k in range(3)], dtype=np.float64
                )
                zone_geom.append((z_orig, z_mean))

            zone_adj: list[set[int]] = [set() for _ in range(n_zones)]
            zz_mask = (z_of_node[u] >= 0) & (z_of_node[v] >= 0)
            if zz_mask.any():
                za, zb = z_of_node[u[zz_mask]], z_of_node[v[zz_mask]]
                diff_z = za != zb
                for a_z, b_z in zip(za[diff_z].tolist(), zb[diff_z].tolist()):
                    zone_adj[a_z].add(b_z)
                    zone_adj[b_z].add(a_z)

            def score_joint(
                p_cand: np.ndarray, grp: list[int], owners: tuple[int, ...], grp_comp: int
            ) -> tuple[
                tuple[Any, ...],
                frozenset[frozenset[int]],
                frozenset[int],
                tuple[frozenset[int], ...],
            ]:
                p_fin, cuts_fin, _ = resolve_partition(p_cand)
                p_ids = np.unique(p_fin[p_fin > 0])
                n_pieces = int(p_ids.size)
                n_conf = sum(sc[0] for _, _, sc, _ in cuts_fin)
                aff_scores = tuple(sorted((sc[1], sc[2], sc[3]) for _, _, sc, _ in cuts_fin))
                geom_scores = tuple(sorted((sc[4], sc[5]) for _, _, sc, _ in cuts_fin))
                uniq_sum = sum(zone_local_scores[zi][k_c][0] for zi, k_c in zip(grp, owners))
                hist_sorted = tuple(
                    sorted(
                        (
                            sum(zone_hists[zi][k_c][ax] for zi, k_c in zip(grp, owners))
                            for ax in range(3)
                        ),
                        reverse=True,
                    )
                )
                p_sigs: dict[int, tuple[int, tuple[float, ...], float, float, float]] = {}
                p_centers: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                comp_pieces: list[tuple[int, int, np.ndarray]] = []
                for pid in p_ids.tolist():
                    mp = np.flatnonzero(p_fin == pid)
                    if int(comp[mp[0]]) == grp_comp:
                        comp_pieces.append((int(mp.size), pid, mp))
                    p_lo = cloud.zyx[mp].min(axis=0)
                    p_hi = cloud.zyx[mp].max(axis=0)
                    span = (p_hi - p_lo) * spacing
                    mean_r = math.fsum(cloud.radius[mp].tolist()) / mp.size
                    p_orig = 0.5 * (p_lo + p_hi)
                    p_rel = (cloud.zyx[mp] - p_orig) * spacing
                    p_mean = np.array(
                        [math.fsum(p_rel[:, k].tolist()) / mp.size for k in range(3)],
                        dtype=np.float64,
                    )
                    p_diff = p_rel - p_mean
                    p_var = math.fsum(_sum3_cols(p_diff * p_diff).tolist()) / mp.size
                    p_skew = math.sqrt(math.fsum((p_mean * p_mean).tolist()))
                    p_centers[pid] = (p_orig, p_mean)
                    p_sigs[pid] = (
                        int(mp.size),
                        tuple(sorted((round(float(s_k), 6) for s_k in span), reverse=True)),
                        round(mean_r, 6),
                        round(p_var, 6),
                        round(p_skew, 6),
                    )
                # Track exact core grouping, largest-piece cores, and core-relative
                # ownership of any non-pure-plane tie zones (e.g. attached branches)
                # so intrinsically symmetric incompatible partitions abstain cleanly.
                core_groups: dict[int, set[int]] = {}
                for sn, sl in zip(seed_nodes.tolist(), seed_labels.tolist()):
                    if int(comp[sn]) == grp_comp:
                        core_groups.setdefault(int(p_fin[sn]), set()).add(sl)
                core_part_sig = frozenset(frozenset(g) for g in core_groups.values())
                zone_owner_sig = tuple(
                    frozenset(core_groups.get(int(p_fin[zones[zi][0]]), set()))
                    for zi in grp
                    if not zone_pure_plane[zi]
                )
                det_score: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
                largest_cores: set[int] = set()
                if comp_pieces:
                    max_sz = max(sz for sz, _, _ in comp_pieces)
                    for sz, pid, _ in comp_pieces:
                        if sz == max_sz:
                            largest_cores.update(core_groups.get(pid, set()))
                    if n_comp_w > 1:
                        det_score = max(
                            tuple(-x for x in detached_dists(grp_comp, mp))
                            for sz, _, mp in comp_pieces
                            if sz == max_sz
                        )
                piece_sigs = tuple(sorted(p_sigs.values()))
                z_sig_items = []
                for zi, k_c in zip(grp, owners):
                    pid_z = int(p_fin[zones[zi][0]])
                    if pid_z in p_centers:
                        p_orig, p_mean = p_centers[pid_z]
                        z_orig, z_mean = zone_geom[zi]
                        dz = (p_orig - z_orig) * spacing + (p_mean - z_mean)
                        z_dist = round(math.sqrt(math.fsum((dz * dz).tolist())), 6)
                    else:
                        z_dist = 0.0
                    z_sig_items.append(
                        (
                            int(zones[zi].size),
                            zone_local_scores[zi][k_c],
                            p_sigs.get(pid_z, (0, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0)),
                            z_dist,
                        )
                    )
                zone_sigs = tuple(sorted(z_sig_items))
                key = (
                    n_pieces,
                    n_conf,
                    aff_scores,
                    geom_scores,
                    det_score,
                    uniq_sum,
                    hist_sorted,
                    piece_sigs,
                    zone_sigs,
                )
                return key, core_part_sig, frozenset(largest_cores), zone_owner_sig

            def owners_connected(
                grp_zones: list[int], pos_map: dict[int, int], owners: tuple[int, ...]
            ) -> bool:
                reached = [owners[pos] in zone_direct_cores[zi] for pos, zi in enumerate(grp_zones)]
                queue = [pos for pos, ok in enumerate(reached) if ok]
                while queue:
                    pos = queue.pop()
                    own = owners[pos]
                    for nb_zi in zone_adj[grp_zones[pos]]:
                        nb_pos = pos_map.get(nb_zi)
                        if nb_pos is not None and not reached[nb_pos] and owners[nb_pos] == own:
                            reached[nb_pos] = True
                            queue.append(nb_pos)
                return all(reached)

            # Group tie zones belonging to the same connected component so interacting
            # zones (e.g. multiple T-junctions plus secondary contacts) are resolved jointly.
            zone_comps = [int(comp[z[0]]) for z in zones]
            groups: dict[int, list[int]] = {}
            for zi, zc in enumerate(zone_comps):
                groups.setdefault(zc, []).append(zi)
            for grp_comp, grp in groups.items():
                pos_of_zi = {zi: pos for pos, zi in enumerate(grp)}
                frontier: list[
                    tuple[
                        tuple[int, ...],
                        frozenset[frozenset[int]],
                        frozenset[int],
                        tuple[frozenset[int], ...],
                    ]
                ] = []
                if _prod_le((len(zone_cands[zi]) for zi in grp), 64):
                    best_key: tuple[Any, ...] | None = None
                    for owners in itertools.product(*(zone_cands[zi] for zi in grp)):
                        if not owners_connected(grp, pos_of_zi, owners):
                            continue
                        p_cand = part.copy()
                        for zi, k_c in zip(grp, owners):
                            p_cand[zones[zi]] = k_c
                        key, c_sig, l_sig, z_sig = score_joint(p_cand, grp, owners, grp_comp)
                        if best_key is None or key > best_key:
                            best_key = key
                            frontier = [(owners, c_sig, l_sig, z_sig)]
                        elif key == best_key:
                            frontier.append((owners, c_sig, l_sig, z_sig))
                else:
                    # Order-independent large-combination solver: enforce a strict
                    # deterministic move budget before building seeds or trials,
                    # collapse structurally identical zones into equivalence classes,
                    # seed symmetrically, then refine ALL tied-best states.
                    n_zone_moves = sum(len(zone_cands[zi]) - 1 for zi in grp)
                    max_refine_trials = 256
                    if n_zone_moves > max_refine_trials:
                        ambiguous_comps.add(grp_comp)
                        continue
                    class_map: dict[Any, list[int]] = {}
                    for pos, zi in enumerate(grp):
                        c_key = (
                            tuple(zone_cands[zi]),
                            int(zones[zi].size),
                            zone_pure_plane[zi],
                            tuple(zone_local_scores[zi][k_c] for k_c in zone_cands[zi]),
                            tuple(zone_ew_sigs[zi][k_c] for k_c in zone_cands[zi]),
                            tuple(sorted(tuple(zone_cands[nb]) for nb in zone_adj[zi])),
                        )
                        class_map.setdefault(c_key, []).append(pos)
                    classes = list(class_map.values())
                    cls_cands = [zone_cands[grp[cls[0]]] for cls in classes]

                    seed_map: dict[tuple[int, ...], None] = {}
                    cls_small = _prod_le((len(cc) for cc in cls_cands), 64)
                    if cls_small:
                        for cls_owners in itertools.product(*cls_cands):
                            arr_o = [0] * len(grp)
                            for cls, k_c in zip(classes, cls_owners):
                                for pos in cls:
                                    arr_o[pos] = k_c
                            seed_map.setdefault(tuple(arr_o), None)
                    all_grp_cores = sorted({k_c for zi in grp for k_c in zone_cands[zi]})
                    symmetric_seeded = True
                    if cls_small:
                        pass  # Already enumerated every class-locked combination above.
                    elif len(all_grp_cores) <= 4:
                        for perm in itertools.permutations(all_grp_cores):
                            arr_o = [
                                next(k_p for k_p in perm if k_p in zone_cands[zi]) for zi in grp
                            ]
                            seed_map.setdefault(tuple(arr_o), None)
                    else:
                        # For >=5 cores with >64 class combinations, expand local
                        # winners and per-core priority seeds WITHOUT arbitrary
                        # tie-breaks; if symmetry expansion exceeds budget, abstain.
                        cls_best: list[list[int]] = []
                        for cls, cc in zip(classes, cls_cands):
                            zi0 = grp[cls[0]]
                            best_lk = max(
                                (zone_local_scores[zi0][c], zone_ew_sigs[zi0][c]) for c in cc
                            )
                            cls_best.append(
                                [
                                    c
                                    for c in cc
                                    if (zone_local_scores[zi0][c], zone_ew_sigs[zi0][c]) == best_lk
                                ]
                            )
                        if _prod_le((len(cb) for cb in cls_best), 64):
                            for cb_owners in itertools.product(*cls_best):
                                arr_o = [0] * len(grp)
                                for cls, k_c in zip(classes, cb_owners):
                                    for pos in cls:
                                        arr_o[pos] = k_c
                                seed_map.setdefault(tuple(arr_o), None)
                        else:
                            symmetric_seeded = False
                        for pref_k in all_grp_cores:
                            if not symmetric_seeded:
                                break
                            opts = [
                                [pref_k] if pref_k in cc else cb
                                for cc, cb in zip(cls_cands, cls_best)
                            ]
                            if _prod_le((len(o) for o in opts), 16):
                                for opt_owners in itertools.product(*opts):
                                    arr_o = [0] * len(grp)
                                    for cls, k_c in zip(classes, opt_owners):
                                        for pos in cls:
                                            arr_o[pos] = k_c
                                    seed_map.setdefault(tuple(arr_o), None)
                            else:
                                symmetric_seeded = False

                    if not symmetric_seeded or len(seed_map) * len(grp) > 2_000_000:
                        ambiguous_comps.add(grp_comp)
                        continue

                    cur_key: tuple[Any, ...] | None = None
                    for owners in seed_map:
                        if not owners_connected(grp, pos_of_zi, owners):
                            continue
                        p_cand = part.copy()
                        for zi, k_c in zip(grp, owners):
                            p_cand[zones[zi]] = k_c
                        key, c_sig, l_sig, z_sig = score_joint(p_cand, grp, owners, grp_comp)
                        if cur_key is None or key > cur_key:
                            cur_key = key
                            frontier = [(owners, c_sig, l_sig, z_sig)]
                        elif key == cur_key:
                            frontier.append((owners, c_sig, l_sig, z_sig))

                    # Synchronous best-improvement refinement across ALL tied-best states
                    # with a strict deterministic trial budget so large zone counts never
                    # trigger quadratic memory allocations.
                    n_cls_moves = sum(len(cc) - 1 for cc in cls_cands)
                    frontier_overflow = False
                    for _ in range(8):
                        if not frontier:
                            break
                        if (
                            len(frontier) > 64
                            or len(frontier) * (n_cls_moves + n_zone_moves) > max_refine_trials
                        ):
                            frontier_overflow = True
                            break
                        next_key = cur_key
                        next_frontier: list[
                            tuple[
                                tuple[int, ...],
                                frozenset[frozenset[int]],
                                frozenset[int],
                                tuple[frozenset[int], ...],
                            ]
                        ] = []
                        checked_trials: set[tuple[int, ...]] = set()
                        for cur_owners, _, _, _ in frontier:
                            # Stream class-level and single-zone moves without
                            # materializing O(Z^2) trial lists.
                            for cls, cc in zip(classes, cls_cands):
                                for k_c in cc:
                                    if all(cur_owners[pos] == k_c for pos in cls):
                                        continue
                                    trial = tuple(
                                        k_c if j in cls else cur_owners[j] for j in range(len(grp))
                                    )
                                    if trial in checked_trials or not owners_connected(
                                        grp, pos_of_zi, trial
                                    ):
                                        continue
                                    checked_trials.add(trial)
                                    p_cand = part.copy()
                                    for zi, kc in zip(grp, trial):
                                        p_cand[zones[zi]] = kc
                                    key, c_sig, l_sig, z_sig = score_joint(
                                        p_cand, grp, trial, grp_comp
                                    )
                                    if next_key is None or key > next_key:
                                        next_key = key
                                        next_frontier = [(trial, c_sig, l_sig, z_sig)]
                                    elif key == next_key and next_frontier:
                                        next_frontier.append((trial, c_sig, l_sig, z_sig))
                            for pos, zi in enumerate(grp):
                                for k_c in zone_cands[zi]:
                                    if cur_owners[pos] == k_c:
                                        continue
                                    trial = cur_owners[:pos] + (k_c,) + cur_owners[pos + 1 :]
                                    if trial in checked_trials or not owners_connected(
                                        grp, pos_of_zi, trial
                                    ):
                                        continue
                                    checked_trials.add(trial)
                                    p_cand = part.copy()
                                    for zj, kc in zip(grp, trial):
                                        p_cand[zones[zj]] = kc
                                    key, c_sig, l_sig, z_sig = score_joint(
                                        p_cand, grp, trial, grp_comp
                                    )
                                    if next_key is None or key > next_key:
                                        next_key = key
                                        next_frontier = [(trial, c_sig, l_sig, z_sig)]
                                    elif key == next_key and next_frontier:
                                        next_frontier.append((trial, c_sig, l_sig, z_sig))
                        if not next_frontier or next_key == cur_key:
                            break
                        frontier = next_frontier
                        cur_key = next_key
                    if frontier_overflow:
                        ambiguous_comps.add(grp_comp)
                        continue

                # Abstain on this component if no consistent connected assignment
                # exists or tied-best optima disagree on core connectivity, on
                # core-relative ownership of any non-pure-plane tie zone (e.g. an
                # attached branch), or on detached-component ownership.
                core_sigs = {c_sig for _, c_sig, _, _ in frontier}
                largest_sigs = {l_sig for _, _, l_sig, _ in frontier}
                zone_owner_sigs = {z_sig for _, _, _, z_sig in frontier}
                if (
                    not frontier
                    or len(core_sigs) > 1
                    or len(zone_owner_sigs) > 1
                    or (n_comp_w > 1 and len(largest_sigs) > 1)
                ):
                    ambiguous_comps.add(grp_comp)
                else:
                    if len(frontier) == 1:
                        best_owners: tuple[int, ...] | None = frontier[0][0]
                    else:
                        # Break remaining pure-plane ties via exact 48-symmetry
                        # canonical partition orbit over Aut(comp, spacing, ew,
                        # ordered unit/long affinities) so neither geometric nor
                        # 6-channel affinity asymmetry can flip under reflection.
                        comp_nodes = np.flatnonzero(comp == grp_comp)
                        m_c = comp_nodes.size
                        if m_c > 250_000:
                            best_owners = None
                        else:
                            loc_of: np.ndarray = np.full(n, -1, dtype=np.int32)
                            loc_of[comp_nodes] = np.arange(m_c, dtype=np.int32)
                            in_c = (loc_of[u] >= 0) & (loc_of[v] >= 0)
                            n_feat = 3 if aff is not None else 1
                            dir_feat: np.ndarray = np.zeros((m_c, 6, n_feat), dtype=np.float64)
                            if in_c.any():
                                eu_c, ev_c, ax_c = u[in_c], v[in_c], axis[in_c]
                                lu_c, lv_c = loc_of[eu_c], loc_of[ev_c]
                                ew_in = ew[in_c]
                                dir_feat[lu_c, 2 * ax_c + 1, 0] = ew_in
                                dir_feat[lv_c, 2 * ax_c, 0] = ew_in
                                if aff is not None:
                                    steps_c = (shape[1] * shape[2], shape[2], 1)
                                    u_in = np.zeros(eu_c.size, dtype=np.float64)
                                    l_in = np.full(eu_c.size, -1.0, dtype=np.float64)
                                    for ax_k in range(3):
                                        on_k = ax_c == ax_k
                                        if not on_k.any():
                                            continue
                                        ku, kv = eu_c[on_k], ev_c[on_k]
                                        u_in[on_k] = aff.at(ax_k, 1, cloud.zyx[ku])
                                        if aff.has_long:
                                            ins = (cloud.zyx[ku, ax_k] >= 1) & (
                                                cloud.zyx[kv, ax_k] + 1 < shape[ax_k]
                                            )
                                            if ins.any():
                                                ins_i = np.flatnonzero(ins)
                                                bef = _find(
                                                    cloud, cloud.flat[ku[ins_i]] - steps_c[ax_k]
                                                )
                                                aft = _find(
                                                    cloud, cloud.flat[kv[ins_i]] + steps_c[ax_k]
                                                )
                                                ok_l = (bef >= 0) & (aft >= 0)
                                                if ok_l.any():
                                                    l_tmp = np.full(ku.size, -1.0, dtype=np.float64)
                                                    l_tmp[ins_i[ok_l]] = aff.at(
                                                        ax_k, 3, cloud.zyx[bef[ok_l]]
                                                    )
                                                    l_in[on_k] = l_tmp
                                    dir_feat[lu_c, 2 * ax_c + 1, 1] = u_in
                                    dir_feat[lv_c, 2 * ax_c, 1] = u_in
                                    dir_feat[lu_c, 2 * ax_c + 1, 2] = l_in
                                    dir_feat[lv_c, 2 * ax_c, 2] = l_in
                            zyx_c = cloud.zyx[comp_nodes]
                            rel_c = zyx_c - zyx_c.min(axis=0)
                            dims_c = rel_c.max(axis=0)

                            best_hdr: tuple[tuple[float, ...], tuple[int, ...]] | None = None
                            best_keys_oh: np.ndarray | None = None
                            best_ew_oh: np.ndarray | None = None
                            aut_orders: list[np.ndarray] = []
                            for perm in itertools.permutations((0, 1, 2)):
                                sp_p = (
                                    float(spacing[perm[0]]),
                                    float(spacing[perm[1]]),
                                    float(spacing[perm[2]]),
                                )
                                dm_p = (
                                    int(dims_c[perm[0]]),
                                    int(dims_c[perm[1]]),
                                    int(dims_c[perm[2]]),
                                )
                                hdr = (sp_p, dm_p)
                                if best_hdr is not None and hdr > best_hdr:
                                    continue
                                s1 = dm_p[1] + 1
                                s2 = dm_p[2] + 1
                                use_pack = (dm_p[0] + 1) * s1 * s2 < (1 << 62)
                                for flips in itertools.product((False, True), repeat=3):
                                    c0 = (
                                        (dm_p[0] - rel_c[:, perm[0]])
                                        if flips[0]
                                        else rel_c[:, perm[0]]
                                    )
                                    c1 = (
                                        (dm_p[1] - rel_c[:, perm[1]])
                                        if flips[1]
                                        else rel_c[:, perm[1]]
                                    )
                                    c2 = (
                                        (dm_p[2] - rel_c[:, perm[2]])
                                        if flips[2]
                                        else rel_c[:, perm[2]]
                                    )
                                    if use_pack:
                                        packed = (
                                            c0.astype(np.int64) * s1 + c1.astype(np.int64)
                                        ) * s2 + c2.astype(np.int64)
                                        order_g = np.argsort(packed).astype(np.int32, copy=False)
                                        keys_g = packed[order_g]
                                    else:
                                        order_g = np.lexsort((c2, c1, c0)).astype(
                                            np.int32, copy=False
                                        )
                                        keys_g = np.column_stack(
                                            (c0[order_g], c1[order_g], c2[order_g])
                                        ).reshape(-1)
                                    dir_perm = [
                                        2 * perm[k] + (1 - d if flips[k] else d)
                                        for k in range(3)
                                        for d in (0, 1)
                                    ]
                                    ew_g = dir_feat[order_g][:, dir_perm, :].reshape(-1)
                                    if best_hdr is None or hdr < best_hdr:
                                        best_hdr = hdr
                                        best_keys_oh = keys_g
                                        best_ew_oh = ew_g
                                        aut_orders = [order_g]
                                    else:
                                        assert best_keys_oh is not None and best_ew_oh is not None
                                        dk = np.flatnonzero(keys_g != best_keys_oh)
                                        if dk.size:
                                            if keys_g[dk[0]] < best_keys_oh[dk[0]]:
                                                best_keys_oh = keys_g
                                                best_ew_oh = ew_g
                                                aut_orders = [order_g]
                                        else:
                                            de = np.flatnonzero(ew_g != best_ew_oh)
                                            if de.size:
                                                if ew_g[de[0]] < best_ew_oh[de[0]]:
                                                    best_ew_oh = ew_g
                                                    aut_orders = [order_g]
                                            else:
                                                aut_orders.append(order_g)

                            best_orbit: np.ndarray | None = None
                            best_owners = frontier[0][0]
                            for f_owners, _, _, _ in frontier:
                                p_cand = part.copy()
                                for zi, k_c in zip(grp, f_owners):
                                    p_cand[zones[zi]] = k_c
                                p_fin_c = resolve_partition(p_cand)[0][comp_nodes]
                                cand_orbit: np.ndarray | None = None
                                for order_g in aut_orders:
                                    seq = p_fin_c[order_g]
                                    _, first_idx = np.unique(seq, return_index=True)
                                    first_labs = seq[np.sort(first_idx)]
                                    remap_o: np.ndarray = np.zeros(
                                        int(seq.max()) + 1, dtype=np.int32
                                    )
                                    remap_o[first_labs] = np.arange(
                                        1, first_labs.size + 1, dtype=np.int32
                                    )
                                    canon_seq = remap_o[seq]
                                    if cand_orbit is None:
                                        cand_orbit = canon_seq
                                    else:
                                        dc = np.flatnonzero(canon_seq != cand_orbit)
                                        if dc.size and canon_seq[dc[0]] < cand_orbit[dc[0]]:
                                            cand_orbit = canon_seq
                                assert cand_orbit is not None
                                if best_orbit is None:
                                    best_orbit = cand_orbit
                                    best_owners = f_owners
                                else:
                                    do = np.flatnonzero(cand_orbit != best_orbit)
                                    if do.size and cand_orbit[do[0]] < best_orbit[do[0]]:
                                        best_orbit = cand_orbit
                                        best_owners = f_owners
                    if best_owners is None:
                        ambiguous_comps.add(grp_comp)
                    else:
                        for zi, k_c in zip(grp, best_owners):
                            part[zones[zi]] = k_c

        for c_amb in sorted(ambiguous_comps):
            in_amb = (comp == c_amb) & (part > 0)
            if in_amb.any():
                part[in_amb] = int(part[in_amb].min())
            abstain["cut_ambiguous_junction"] += 1

    final_part, effective, abstain_final = resolve_partition(part)
    abstain.update(abstain_final)
    if not effective:
        return None

    # Scope relabeling to connected components that actually contain an approved cut;
    # unrelated disconnected components keep the original label (piece 0). When cut
    # pieces tie in size, resolve original-label ownership using reflection-invariant
    # proximity distribution to detached components plus piece geometry; abstain on a
    # component if detached ownership remains genuinely indistinguishable.
    rank_map: np.ndarray = np.zeros(int(final_part.max()) + 1, dtype=np.int32)
    next_piece = 1
    skipped_comps: set[int] = set()
    active = np.flatnonzero(final_part > 0)
    if active.size:
        root_ids, first_idx, root_sizes = np.unique(
            final_part[active], return_index=True, return_counts=True
        )
        root_comp = comp[active[first_idx]]
        for c in np.unique(root_comp):
            in_c = np.flatnonzero(root_comp == c)
            if in_c.size < 2:
                continue
            c_roots = root_ids[in_c]
            c_sizes = root_sizes[in_c]
            if len(set(c_sizes.tolist())) < c_sizes.size:
                piece_keys = []
                for r_id, r_sz in zip(c_roots.tolist(), c_sizes.tolist()):
                    mp = np.flatnonzero(final_part == r_id)
                    det_d = detached_dists(int(c), mp)
                    span = (cloud.zyx[mp].max(axis=0) - cloud.zyx[mp].min(axis=0)) * spacing
                    ext = math.sqrt(math.fsum((span * span).tolist()))
                    mean_r = math.fsum(cloud.radius[mp].tolist()) / mp.size
                    piece_keys.append(
                        (
                            -r_sz,
                            *det_d,
                            round(-ext, 6),
                            *sorted(round(-float(s_k), 6) for s_k in span),
                            round(-mean_r, 6),
                        )
                    )
                min_key = min(piece_keys)
                if n_comp_w > 1 and piece_keys.count(min_key) > 1:
                    skipped_comps.add(int(c))
                    abstain["cut_ambiguous_junction"] += 1
                    continue
                order_c = sorted(range(c_roots.size), key=lambda idx: piece_keys[idx])
                ranked = c_roots[order_c]
            else:
                ranked = c_roots[np.argsort(-c_sizes, kind="stable")]
            rank_map[ranked[1:]] = np.arange(next_piece, next_piece + ranked.size - 1)
            next_piece += ranked.size - 1
    if next_piece == 1:
        return None
    if skipped_comps:
        piece_comp = {
            int(r_id): int(c_id) for r_id, c_id in zip(root_ids.tolist(), root_comp.tolist())
        }
        effective = [item for item in effective if piece_comp.get(item[0], -1) not in skipped_comps]
    piece = rank_map[final_part]
    return piece, [info for _, _, _, info in effective]


# ------------------------------------------------------------- axon: false split


def _tips(
    cloud: _Cloud,
    vol: _Volume,
    cfg: CellTypeECConfig,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    weighted: sparse.csr_matrix | None = None,
) -> list[dict[str, Any]]:
    """Free ends of each component of an axon via geodesic extrema and local tip PCA.

    Handles straight, curved, branched and disconnected axons; ends clipped by
    the volume boundary or lying on closed loops are skipped.
    """
    length = cfg.split_tip_length_um * 1e3
    n = cloud.flat.size
    if n < 3:
        return []
    u, v, axis = _grid_edges(cloud, vol.compact.shape) if edges is None else edges
    if weighted is None:
        weighted = sparse.csr_matrix((vol.spacing[axis], (u, v)), (n, n))
    n_comp, comp = csgraph.connected_components(weighted, directed=False)
    top = np.asarray(vol.compact.shape) - 1
    sp_max = float(vol.spacing.max())
    bump_suppress = 2.0 * sp_max
    ramp = 2.0 * sp_max
    tips: list[dict[str, Any]] = []

    w_sym: sparse.csr_matrix | None = None

    def get_w_sym() -> sparse.csr_matrix:
        nonlocal w_sym
        if w_sym is None:
            w_sym = sparse.csr_matrix(
                (
                    np.concatenate([vol.spacing[axis], vol.spacing[axis]]),
                    (np.concatenate([u, v]), np.concatenate([v, u])),
                ),
                (n, n),
            )
        return w_sym

    def bounded_dijkstra(seeds_arr: np.ndarray, limit_nm: float) -> tuple[np.ndarray, np.ndarray]:
        """Exact single-source bounded Dijkstra returning ``(nodes, dists)`` within ``limit_nm``."""
        w = get_w_sym()
        if n <= 200_000:
            d_arr = csgraph.dijkstra(
                w, directed=True, indices=seeds_arr, min_only=True, limit=limit_nm
            )
            nodes_arr = np.flatnonzero(d_arr <= limit_nm)
            return nodes_arr.astype(np.int32, copy=False), d_arr[nodes_arr]
        indptr, indices, data = w.indptr, w.indices, w.data
        dist_map: dict[int, float] = {}
        pq: list[tuple[float, int]] = []
        for nd in seeds_arr.tolist():
            if nd not in dist_map:
                dist_map[nd] = 0.0
                heapq.heappush(pq, (0.0, nd))
        while pq:
            d_cur, nd = heapq.heappop(pq)
            if d_cur > dist_map[nd]:
                continue
            for ei in range(int(indptr[nd]), int(indptr[nd + 1])):
                nb = int(indices[ei])
                ndist = d_cur + float(data[ei])
                if ndist > limit_nm:
                    continue
                prev = dist_map.get(nb)
                if prev is None or ndist < prev:
                    dist_map[nb] = ndist
                    heapq.heappush(pq, (ndist, nb))
        nodes_arr = np.array(sorted(dist_map), dtype=np.int32)
        return nodes_arr, np.array([dist_map[int(nd)] for nd in nodes_arr], dtype=np.float64)

    def induced_components(nodes: np.ndarray) -> tuple[int, np.ndarray]:
        """Connected components of the subgraph induced by ``nodes`` in O(|nodes|)."""
        m = nodes.size
        if m <= 1:
            return m, np.zeros(m, dtype=np.int32)
        w = get_w_sym()
        indptr, indices = w.indptr, w.indices
        pos = {int(nd): idx for idx, nd in enumerate(nodes.tolist())}
        lu: list[int] = []
        lv: list[int] = []
        for idx, nd in enumerate(nodes.tolist()):
            for ei in range(int(indptr[nd]), int(indptr[nd + 1])):
                nb_idx = pos.get(int(indices[ei]))
                if nb_idx is not None and nb_idx > idx:
                    lu.append(idx)
                    lv.append(nb_idx)
        if not lu:
            return m, np.arange(m, dtype=np.int32)
        sg = sparse.coo_matrix((np.ones(len(lu), dtype=np.int8), (lu, lv)), (m, m))
        return csgraph.connected_components(sg, directed=False)

    def cluster_geodesic(nodes: np.ndarray, radius_nm: float) -> list[np.ndarray]:
        """Order-independent geodesic single-linkage clusters of ``nodes`` within ``radius_nm``."""
        if nodes.size <= 1:
            return [nodes] if nodes.size else []
        nc0, cl0 = induced_components(nodes)
        patches = [nodes[cl0 == k] for k in range(nc0)]
        if nc0 == 1:
            return patches
        # Only test geodesic links between patches whose bounding boxes lie within radius_nm.
        p_min = np.array([cloud.zyx[p].min(axis=0) * vol.spacing for p in patches])
        p_max = np.array([cloud.zyx[p].max(axis=0) * vol.spacing for p in patches])
        link_u: list[int] = []
        link_v: list[int] = []
        lim = radius_nm * (1.0 + 1e-9)
        for i in range(nc0):
            cand_j: list[int] = []
            for j in range(i + 1, nc0):
                gap_b = np.maximum(0.0, np.maximum(p_min[i] - p_max[j], p_min[j] - p_max[i]))
                if math.sqrt(math.fsum((gap_b * gap_b).tolist())) <= lim:
                    cand_j.append(j)
            if not cand_j:
                continue
            d_nodes, d_vals = bounded_dijkstra(patches[i], radius_nm * (1.0 + 1e-6))
            if not d_nodes.size:
                continue
            for j in cand_j:
                pos_j: np.ndarray = np.asarray(np.searchsorted(d_nodes, patches[j]))
                hit = (pos_j < d_nodes.size) & (
                    d_nodes[np.minimum(pos_j, d_nodes.size - 1)] == patches[j]
                )
                if hit.any() and float(d_vals[pos_j[hit]].min()) <= lim:
                    link_u.append(i)
                    link_v.append(j)
        if not link_u:
            return patches
        pg = sparse.coo_matrix((np.ones(len(link_u), dtype=np.int8), (link_u, link_v)), (nc0, nc0))
        nc1, cl1 = csgraph.connected_components(pg, directed=False)
        return [np.concatenate([patches[k] for k in range(nc0) if cl1[k] == g]) for g in range(nc1)]

    def extract_tip(
        tip_nodes: np.ndarray,
        local_nodes: np.ndarray,
        local_dists: np.ndarray,
        reach_nm: float,
        init_reach_nm: float,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray] | None:
        local = local_nodes[local_dists <= reach_nm * (1.0 + 1e-9)]
        if local.size < 3:
            return None
        # Exact half-integer center negates bit-for-bit under every axis reflection.
        tip_center = 0.5 * (cloud.zyx[tip_nodes].min(axis=0) + cloud.zyx[tip_nodes].max(axis=0))
        # Initialise direction and closed-loop check on a tight tip neighbourhood
        # so distant bends/branches beyond `length` cannot pull the initial axis.
        init_local = local_nodes[local_dists <= init_reach_nm * (1.0 + 1e-9)]
        if init_local.size < 3:
            init_local = local
        ipts = (cloud.zyx[init_local] - tip_center) * vol.spacing
        axis_vec = _canonical_top_eigvec(_exact_weighted_cov(ipts))
        s = _dot3_rows(ipts, axis_vec)
        if -float(s.min()) < float(s.max()):
            axis_vec, s = -axis_vec, -s
        # Reject interior points of closed loops where the tube extends past tip_nodes.
        if float(s.max()) > 0.35 * length:
            return None

        pts = (cloud.zyx[local] - tip_center) * vol.spacing
        # Prune any returning branch (e.g. a tight hairpin) disconnected from
        # tip_nodes within the stem slab so a parallel arm cannot bias the tip PCA.
        proj0 = _dot3_rows(pts, axis_vec)
        keep0 = (float(proj0.max()) - proj0) <= (length + ramp)
        if not keep0.all() and int(keep0.sum()) >= 3:
            sub_idx = local[keep0]
            in_tip = np.isin(sub_idx, tip_nodes)
            if in_tip.any():
                nc_s, comp_s = induced_components(sub_idx)
                if nc_s > 1:
                    good_comps = np.unique(comp_s[in_tip])
                    keep_local = np.ones(local.size, dtype=bool)
                    keep_local[keep0] = np.isin(comp_s, good_comps)
                    local = local[keep_local]
                    pts = (cloud.zyx[local] - tip_center) * vol.spacing

        # Smoothly-weighted damped PCA anchored to the weighted cap centroid
        # using exact Shewchuk summation and reflection-canonical eigenvectors,
        # so the full iteration trajectory is bit-identical across all 8 flips.
        refined = axis_vec
        for _ in range(80):
            proj = _dot3_rows(pts, refined)
            p_max = float(proj.max())
            cap_w = np.clip((proj - (p_max - ramp)) / ramp, 0.0, 1.0)
            s_tip = math.fsum((cap_w * proj).tolist()) / math.fsum(cap_w.tolist())
            wt = np.clip((length + 0.5 * ramp - (s_tip - proj)) / ramp, 0.0, 1.0)
            if math.fsum(wt.tolist()) <= 0.0:
                return None
            cov = _exact_weighted_cov(pts, wt)
            new_vec = _canonical_top_eigvec(cov)
            if math.fsum((new_vec * refined).tolist()) < 0.0:
                new_vec = -new_vec
            blended = refined + new_vec
            bnorm = math.sqrt(math.fsum((blended * blended).tolist()))
            if bnorm == 0.0:
                return None
            blended /= bnorm
            delta = math.sqrt(math.fsum(((blended - refined) ** 2).tolist()))
            refined = blended
            if delta < 1e-15:
                break

        proj = _dot3_rows(pts, refined)
        p_max = float(proj.max())
        cap_w = np.clip((proj - (p_max - ramp)) / ramp, 0.0, 1.0)
        s_tip = math.fsum((cap_w * proj).tolist()) / math.fsum(cap_w.tolist())
        wt = np.clip((length + 0.5 * ramp - (s_tip - proj)) / ramp, 0.0, 1.0)
        depth = p_max - proj
        stem = local[depth <= length * (1.0 + 1e-9)]
        if stem.size < 3:
            return None
        if (cloud.zyx[stem] == 0).any() or (cloud.zyx[stem] == top).any():
            return None

        # Smooth cap and back ramps keep centroids Lipschitz continuous on oblique
        # tubes while staying exact (weight 1/0) on axis-aligned voxel planes.
        w_cap = np.clip((1.15 * sp_max - depth) / (0.1 * sp_max), 0.0, 1.0)
        w_back = np.clip((depth - (0.5 * length + 0.05 * sp_max)) / (0.1 * sp_max), 0.0, 1.0) * wt
        cap_sum = math.fsum(w_cap.tolist())
        back_sum = math.fsum(w_back.tolist())
        if cap_sum <= 0.0 or back_sum <= 0.0:
            return None

        cap_idx = local[w_cap > 0.0]
        origin_zyx = 0.5 * (cloud.zyx[cap_idx].min(axis=0) + cloud.zyx[cap_idx].max(axis=0))
        spts = (cloud.zyx[local] - origin_zyx) * vol.spacing
        local_point = np.array(
            [math.fsum((w_cap * spts[:, k]).tolist()) / cap_sum for k in range(3)],
            dtype=np.float64,
        )
        back_point = np.array(
            [math.fsum((w_back * spts[:, k]).tolist()) / back_sum for k in range(3)],
            dtype=np.float64,
        )
        direction = local_point - back_point
        norm = math.sqrt(math.fsum((direction * direction).tolist()))
        if norm == 0.0:
            return None
        spts_stem = (cloud.zyx[stem] - origin_zyx) * vol.spacing
        d2_stem = _sum3_cols((spts_stem - local_point) ** 2)
        d2_min = float(d2_stem.min())
        d2_tol = max(d2_min * (1.0 + 1e-9), 1e-12 * float(vol.spacing.min()) ** 2)
        anchors = cloud.zyx[stem[d2_stem <= d2_tol]]
        return (
            {
                "point": origin_zyx * vol.spacing + local_point,
                "origin_zyx": origin_zyx,
                "local_point": local_point,
                "direction": direction / norm,
                "radius": float(cloud.radius[stem].max()),
                "anchor": anchors[0],
                "anchors": anchors,
            },
            local,
            depth,
        )

    def is_terminal_tip(
        tip_nodes: np.ndarray,
        local_nodes: np.ndarray,
        local_dists: np.ndarray,
        stem_nodes: np.ndarray,
        stem_depths: np.ndarray,
        direction: np.ndarray,
        r_tip: float,
        r_self: float,
        reach_nm: float,
        members: np.ndarray,
        comp_csr: sparse.csr_matrix,
        m_c: int,
        cu_loc: np.ndarray,
        cv_loc: np.ndarray,
        local_pos: np.ndarray,
    ) -> bool:
        """Verify that a tip exits along one stem and does not lie on a closed loop, wireframe, or U-bend.

        Sweeps both planar slabs along the terminal stem (depth <= ``length``)
        and dense geodesic collars capped at ``max(length, 3 * r_tip)`` so:
        * closed loops, hollow frames, multiply connected wireframes/ladders,
          and tight facing U-bends are rejected even with closely spaced crossbars;
        * genuine free tails of length >= ``length`` (even attached to an
          upstream loop) are preserved because probes stay on the free stem;
        * isolated 1-2 voxel shaft pinholes do not trigger false rejection.
        """
        if local_nodes.size == 0 or stem_nodes.size == 0:
            return False

        # 0. Relative 3D topological homology & projected transverse tube-ness
        # check on the terminal stem behind any irregular cap:
        # * Requiring b1(depth >= b1_lo) - b1(depth > length) >= 2 detects
        #   multiply connected cycles touching the stem even when a cycle closes
        #   beyond `length`, while keeping genuine free tails attached to upstream
        #   loops (even with one isolated shaft pinhole: delta == 1) intact.
        # * Projecting mid-stem covariance onto the plane perpendicular to
        #   `direction` measures true transverse widths (w_max >= w_min) and
        #   geometric-mean width sqrt(w_max * w_min), rejecting both broad flat
        #   2-rail paddles and bulky 3-/4-rail fused trusses.
        b1_lo = max(0.4 * length, 2.0 * r_tip)
        wa_nodes = stem_nodes[stem_depths >= b1_lo * (1.0 - 1e-9)]
        wb_nodes = stem_nodes[stem_depths > length * (1.0 + 1e-9)]
        b1_a = _betti1_cubical(cloud.zyx[wa_nodes]) if wa_nodes.size >= 4 else 0
        b1_b = _betti1_cubical(cloud.zyx[wb_nodes]) if wb_nodes.size >= 4 else 0
        if b1_a is None or b1_b is None or (b1_a - b1_b) >= 2:
            return False
        mid_nodes = stem_nodes[
            (stem_depths >= 0.25 * length * (1.0 - 1e-9))
            & (stem_depths <= 0.75 * length * (1.0 + 1e-9))
        ]
        w_max = 0.0
        w_min = 0.0
        w_geom = 0.0
        r_mid = r_tip
        if mid_nodes.size >= 3:
            r_mid = min(r_tip, float(cloud.radius[mid_nodes].max()))
            mid_zyx = cloud.zyx[mid_nodes]
            mid_center = 0.5 * (mid_zyx.min(axis=0) + mid_zyx.max(axis=0))
            mid_pts = (mid_zyx - mid_center) * vol.spacing
            mid_cov = _exact_weighted_cov(mid_pts) / mid_nodes.size
            mid_cov[range(3), range(3)] += vol.spacing**2 / 12.0
            proj_perp = np.eye(3, dtype=np.float64) - np.outer(direction, direction)
            tmp_cov = np.array(
                [
                    [
                        math.fsum(float(proj_perp[i, k]) * float(mid_cov[k, j]) for k in range(3))
                        for j in range(3)
                    ]
                    for i in range(3)
                ],
                dtype=np.float64,
            )
            cov_perp = np.array(
                [
                    [
                        math.fsum(float(tmp_cov[i, k]) * float(proj_perp[k, j]) for k in range(3))
                        for j in range(3)
                    ]
                    for i in range(3)
                ],
                dtype=np.float64,
            )
            cov_perp = 0.5 * (cov_perp + cov_perp.T)
            min_eig = float(vol.spacing.min()) ** 2 / 12.0
            perp_eigs = np.clip(
                np.linalg.eigvalsh(_canonicalize_cov3(cov_perp[None]))[0], 0.0, None
            )[::-1]
            w_max, w_min = (float(v) for v in np.sqrt(12.0 * np.maximum(perp_eigs[:2], min_eig)))
            w_geom = math.sqrt(w_max * w_min)
            if w_geom > max(2.45 * r_tip, 2.5 * sp_max) or (
                w_max > max(2.8 * r_tip, 2.5 * sp_max)
                and (w_max > 1.65 * w_min or w_min > max(2.8 * r_tip, 2.5 * sp_max))
            ):
                return False

        w = get_w_sym()
        indptr, indices = w.indptr, w.indices

        def crossing_arms(
            ref_nodes: np.ndarray, ref_vals: np.ndarray, lo_val: float, hi_val: float
        ) -> tuple[int, bool]:
            in_inner = ref_vals <= lo_val
            in_outer = ref_vals <= hi_val
            slab_mask = (~in_inner) & in_outer
            if not slab_mask.any():
                return 0, False
            slab_nodes = ref_nodes[slab_mask]
            nc_s, comp_s = induced_components(slab_nodes)
            if nc_s <= 1:
                return 1, False
            nb_list: list[np.ndarray] = []
            comp_list: list[np.ndarray] = []
            for idx_c, nd in enumerate(slab_nodes.tolist()):
                s0, s1 = int(indptr[nd]), int(indptr[nd + 1])
                if s1 > s0:
                    nb_list.append(indices[s0:s1])
                    comp_list.append(np.full(s1 - s0, int(comp_s[idx_c]), dtype=np.int32))
            if not nb_list:
                return 0, False
            nb_arr = np.concatenate(nb_list)
            nb_comp = np.concatenate(comp_list)
            pos = np.searchsorted(ref_nodes, nb_arr)
            clipped_pos = np.minimum(pos, ref_nodes.size - 1)
            in_ref = (pos < ref_nodes.size) & (ref_nodes[clipped_pos] == nb_arr)
            nb_in_inner = in_ref & in_inner[clipped_pos]
            nb_outside = (~in_ref) | (~in_outer[clipped_pos])
            touches_in = np.bincount(nb_comp[nb_in_inner], minlength=nc_s) > 0
            touches_out = np.bincount(nb_comp[nb_outside], minlength=nc_s) > 0
            crossing = np.flatnonzero(touches_in & touches_out)
            if crossing.size <= 1:
                return int(crossing.size), False
            outside: np.ndarray = np.ones(m_c, dtype=bool)
            outside[local_pos[ref_nodes[in_inner]]] = False
            keep = outside[cu_loc] & outside[cv_loc]
            has_cycle = False
            if keep.any():
                out_g = sparse.coo_matrix(
                    (np.ones(int(keep.sum()), dtype=np.int8), (cu_loc[keep], cv_loc[keep])),
                    (m_c, m_c),
                )
                _, out_comp = csgraph.connected_components(out_g, directed=False)
                out_ids = [
                    int(out_comp[local_pos[slab_nodes[int(np.flatnonzero(comp_s == k)[0])]]])
                    for k in crossing.tolist()
                ]
                has_cycle = len(set(out_ids)) < len(out_ids)
            return int(crossing.size), has_cycle

        r_min_safe = max(0.25 * length, 2.0 * r_tip)
        r_cap = max(length, 3.0 * r_tip)

        # 1. Dense planar slabs along the terminal stem (depth <= length).
        # step_dir = sum(|dir_k| * sp_k) is the exact digital hyperplane
        # 6-connectivity supercover thickness, so every slab wider than step_dir
        # keeps a solid tube cross-section 6-connected at any oblique orientation
        # and is 48-symmetry invariant.
        step_dir = math.fsum((np.abs(direction) * vol.spacing).tolist())
        if step_dir > 0.0:
            max_depth = float(stem_depths.max())
            w_thick = 3.0 * step_dir
            t_hi_thick = min(length, max_depth - w_thick)
            if t_hi_thick >= r_min_safe - 1e-6:
                n_steps = max(1, int(math.floor((t_hi_thick - r_min_safe) / step_dir)) + 1)
                for step_i in range(n_steps + 1):
                    t = min(r_min_safe + step_i * step_dir, t_hi_thick)
                    n_cross, has_cycle = crossing_arms(
                        stem_nodes, stem_depths, t * (1.0 + 1e-7), (t + w_thick) * (1.0 + 1e-7)
                    )
                    if n_cross >= 2 and (has_cycle or t <= 0.75 * length + 1e-6):
                        return False
                    if t >= t_hi_thick - 1e-9:
                        break

            # Detect ultra-dense multi-bay wireframes whose individual holes are
            # narrower than w_thick while tolerating a single isolated shaft pinhole.
            w_thin = 1.25 * step_dir
            t_hi_thin = min(length, max_depth) - w_thin
            if t_hi_thin >= r_min_safe - 1e-6:
                n_steps_thin = max(1, int(math.floor((t_hi_thin - r_min_safe) / step_dir)) + 1)
                cycle_bays = 0
                in_bay = False
                for step_i in range(n_steps_thin + 1):
                    t = min(r_min_safe + step_i * step_dir, t_hi_thin)
                    n_cross, has_cycle = crossing_arms(
                        stem_nodes, stem_depths, t * (1.0 + 1e-7), (t + w_thin) * (1.0 + 1e-7)
                    )
                    if n_cross >= 2 and has_cycle:
                        if not in_bay:
                            cycle_bays += 1
                            in_bay = True
                            if cycle_bays >= 2:
                                return False
                    else:
                        in_bay = False
                    if t >= t_hi_thin - 1e-9:
                        break

        # 2. Dense overlapping geodesic collars capped at r_cap = max(length, 3 * r_tip)
        # so curved rings/loops are caught at any angle without reaching past a
        # qualifying free tail of length >= `length`.
        max_d = float(local_dists.max())
        collar_w = max(2.0 * sp_max, min(r_tip, 0.25 * length))
        r_geo_lo = max(0.5 * length, 2.0 * r_tip)
        r_geo_hi = min(r_cap - collar_w, reach_nm - collar_w - sp_max, max_d - collar_w - 1e-6)
        r_stem_lim = min(length, max(0.5 * length, 2.5 * r_tip))
        if r_geo_hi >= r_geo_lo - 1e-6:
            geo_step = max(0.5 * collar_w, sp_max)
            n_geo = max(1, int(math.floor((r_geo_hi - r_geo_lo) / geo_step)) + 1)
            for gi in range(n_geo + 1):
                r_in = min(r_geo_lo + gi * geo_step, r_geo_hi)
                n_cross, has_cycle = crossing_arms(
                    local_nodes,
                    local_dists,
                    r_in * (1.0 + 1e-7),
                    (r_in + collar_w) * (1.0 + 1e-7),
                )
                if n_cross >= 2 and (has_cycle or r_in <= r_stem_lim + 1e-6):
                    return False
                if r_in >= r_geo_hi - 1e-9:
                    break
        elif local_nodes.size == m_c and max_d > 2.0 * collar_w:
            r_mid = 0.5 * (max_d - collar_w)
            if r_mid >= max(2.0 * sp_max, 1.5 * r_tip):
                n_cross, has_cycle = crossing_arms(
                    local_nodes,
                    local_dists,
                    r_mid * (1.0 + 1e-7),
                    (r_mid + collar_w) * (1.0 + 1e-7),
                )
                if n_cross >= 2 and has_cycle:
                    return False

        # 3. Bulky / non-circular fused-cap walk: if the terminal stem is
        # non-circular (e.g. a solid-braced 3-rail triangular cap with
        # w_geom > 1.98 * r_mid) or wider/thicker than the component's own
        # ridge caliber `r_self`, walk sorted geodesic collars across the
        # component in O(m_c log m_c) until it either narrows cleanly onto a
        # circular normal-caliber shaft (accepting true swollen boutons and
        # free tails) or exits directly into >= 2 reconnecting rails (rejecting
        # closed multi-rail trusses, regardless of cap length or `r_med_nm`).
        r_ref = min(r_tip, r_self) if r_self > 0.0 else r_tip
        if (
            w_geom > max(1.98 * r_mid, 2.5 * sp_max)
            or w_geom > max(2.45 * r_ref, 2.5 * sp_max)
            or w_max > max(2.8 * r_ref, 2.5 * sp_max)
            or r_tip > max(1.35 * r_ref, 2.0 * sp_max)
        ):
            d_full = csgraph.dijkstra(
                comp_csr, directed=True, indices=local_pos[tip_nodes], min_only=True
            )
            max_full = float(d_full.max())
            walk_collar = max(2.0 * sp_max, min(r_ref, 0.15 * length))
            walk_hi = max_full - walk_collar - 1e-6
            walk_lo = max(r_min_safe, 0.5 * length)
            if walk_hi >= walk_lo - 1e-6:
                min_eig_w = float(vol.spacing.min()) ** 2 / 12.0
                d_order = np.argsort(d_full, kind="stable")
                d_sorted = d_full[d_order]
                m_sorted = members[d_order]

                def is_normal_shaft(c_nodes: np.ndarray) -> bool:
                    if c_nodes.size < 3:
                        return False
                    r_col = float(cloud.radius[c_nodes].max())
                    if r_col > max(1.25 * r_ref, 2.0 * sp_max):
                        return False
                    c_zyx = cloud.zyx[c_nodes]
                    c_cen = 0.5 * (c_zyx.min(axis=0) + c_zyx.max(axis=0))
                    c_cov = _exact_weighted_cov((c_zyx - c_cen) * vol.spacing) / c_nodes.size
                    c_cov[range(3), range(3)] += vol.spacing**2 / 12.0
                    c_eigs = np.clip(
                        np.linalg.eigvalsh(_canonicalize_cov3(c_cov[None]))[0],
                        min_eig_w,
                        None,
                    )[::-1]
                    l1_c, l2_c, _ = (float(v) for v in np.sqrt(12.0 * c_eigs))
                    w_geom_c = math.sqrt(l1_c * l2_c)
                    return l2_c <= max(1.98 * r_col, 2.5 * sp_max) and (
                        (
                            w_geom_c <= max(2.02 * r_col, 2.5 * sp_max)
                            and l1_c <= max(2.35 * r_col, 2.5 * sp_max)
                        )
                        or l1_c <= max(1.35 * walk_collar, 2.5 * sp_max)
                    )

                walk_step = max(0.5 * walk_collar, sp_max)
                walk_break_min = 0.75 * length - 1e-6
                n_walk = max(1, int(math.floor((walk_hi - walk_lo) / walk_step)) + 1)
                for wi in range(n_walk + 1):
                    r_in = min(walk_lo + wi * walk_step, walk_hi)
                    lo_w = r_in * (1.0 + 1e-7)
                    hi_w = (r_in + walk_collar) * (1.0 + 1e-7)
                    i0 = int(np.searchsorted(d_sorted, lo_w, side="right"))
                    i1 = int(np.searchsorted(d_sorted, hi_w, side="right"))
                    c_nodes = m_sorted[i0:i1]
                    if c_nodes.size == 0:
                        continue
                    nc_s, comp_s = induced_components(c_nodes)
                    if nc_s == 1:
                        if r_in >= walk_break_min and is_normal_shaft(c_nodes):
                            break
                    else:
                        nb_list: list[np.ndarray] = []
                        comp_list: list[np.ndarray] = []
                        for idx_c, nd in enumerate(c_nodes.tolist()):
                            s0, s1 = int(indptr[nd]), int(indptr[nd + 1])
                            if s1 > s0:
                                nb_list.append(indices[s0:s1])
                                comp_list.append(
                                    np.full(s1 - s0, int(comp_s[idx_c]), dtype=np.int32)
                                )
                        if nb_list:
                            nb_loc = local_pos[np.concatenate(nb_list)]
                            nb_comp = np.concatenate(comp_list)
                            touches_in = (
                                np.bincount(nb_comp[d_full[nb_loc] <= lo_w], minlength=nc_s) > 0
                            )
                            touches_out = (
                                np.bincount(nb_comp[d_full[nb_loc] > hi_w], minlength=nc_s) > 0
                            )
                            crossing = np.flatnonzero(touches_in & touches_out)
                            if crossing.size == 1:
                                if r_in >= walk_break_min and is_normal_shaft(
                                    c_nodes[comp_s == int(crossing[0])]
                                ):
                                    break
                            elif crossing.size >= 2:
                                outside = d_full > lo_w
                                keep = outside[cu_loc] & outside[cv_loc]
                                has_cycle = False
                                if keep.any():
                                    out_g = sparse.coo_matrix(
                                        (
                                            np.ones(int(keep.sum()), dtype=np.int8),
                                            (cu_loc[keep], cv_loc[keep]),
                                        ),
                                        (m_c, m_c),
                                    )
                                    _, out_comp = csgraph.connected_components(
                                        out_g, directed=False
                                    )
                                    out_ids = [
                                        int(
                                            out_comp[
                                                local_pos[
                                                    c_nodes[int(np.flatnonzero(comp_s == k)[0])]
                                                ]
                                            ]
                                        )
                                        for k in crossing.tolist()
                                    ]
                                    has_cycle = len(set(out_ids)) < len(out_ids)
                                if has_cycle:
                                    return False
                                if r_in >= walk_break_min and all(
                                    is_normal_shaft(c_nodes[comp_s == k]) for k in crossing.tolist()
                                ):
                                    break
                    if r_in >= walk_hi - 1e-9:
                        break
        return True

    comp_order = np.argsort(comp, kind="stable")
    comp_bounds: np.ndarray = np.asarray(np.searchsorted(comp[comp_order], np.arange(n_comp + 1)))
    edge_comp = comp[u] if u.size else np.empty(0, dtype=np.int32)
    edge_order = np.argsort(edge_comp, kind="stable") if u.size else np.empty(0, dtype=np.int32)
    edge_bounds: np.ndarray = (
        np.asarray(np.searchsorted(edge_comp[edge_order], np.arange(n_comp + 1)))
        if u.size
        else np.zeros(n_comp + 1, dtype=np.int64)
    )
    local_pos: np.ndarray = np.empty(n, dtype=np.int32)
    max_far_clusters = 64
    for c in range(n_comp):
        members = comp_order[comp_bounds[c] : comp_bounds[c + 1]]
        m_c = members.size
        if m_c < 3:
            continue
        r_comp = float(cloud.radius[members].max())
        init_reach = max(length, 3.0 * r_comp)
        local_reach = 1.8 * (length + sp_max) + 4.0 * r_comp
        cover_reach = max(length, 3.0 * r_comp)
        cluster_reach = 3.5 * r_comp + 2.0 * sp_max

        # Scope all geodesic passes to this connected component and stream
        # distance vectors in O(m_c) memory so pathological combs never OOM.
        local_pos[members] = np.arange(m_c, dtype=np.int32)
        ec_idx = edge_order[edge_bounds[c] : edge_bounds[c + 1]]
        cu_loc = local_pos[u[ec_idx]]
        cv_loc = local_pos[v[ec_idx]]
        cw = vol.spacing[axis[ec_idx]]
        comp_csr = sparse.csr_matrix(
            (
                np.concatenate([cw, cw]),
                (np.concatenate([cu_loc, cv_loc]), np.concatenate([cv_loc, cu_loc])),
            ),
            (m_c, m_c),
        )
        r_m = cloud.radius[members]
        is_ridge = np.ones(m_c, dtype=bool)
        if cu_loc.size:
            is_ridge[cu_loc[r_m[cv_loc] > r_m[cu_loc] + 1e-9]] = False
            is_ridge[cv_loc[r_m[cu_loc] > r_m[cv_loc] + 1e-9]] = False
        deep_ridge = is_ridge & (r_m > 2.0 * float(vol.spacing.min()))
        ridge_vals = r_m[deep_ridge] if deep_ridge.any() else r_m[is_ridge]
        r_self = float(np.median(ridge_vals)) if ridge_vals.size else float(r_m.max())

        # Reflection-invariant center -> tied far clusters -> max-eccentricity score field.
        zyx_m = cloud.zyx[members]
        mid2 = zyx_m.min(axis=0) + zyx_m.max(axis=0)
        dist2 = _sum3_cols(((2 * zyx_m - mid2) * vol.spacing) ** 2)
        center_loc = np.flatnonzero(dist2 <= float(dist2.min()) * (1.0 + 1e-9))
        d0_c = csgraph.dijkstra(comp_csr, directed=True, indices=center_loc, min_only=True)
        d0_max = float(d0_c.max())
        far0 = members[d0_c >= d0_max * (1.0 - 1e-9)]
        far_clusters = cluster_geodesic(far0, cluster_reach)
        if len(far_clusters) > max_far_clusters:
            continue
        # Pass 1: stream eccentricities without retaining a list of distance vectors.
        eccs = np.array(
            [
                float(
                    csgraph.dijkstra(
                        comp_csr, directed=True, indices=local_pos[cl], min_only=True
                    ).max()
                )
                for cl in far_clusters
            ],
            dtype=np.float64,
        )
        ecc_max = float(eccs.max())
        if ecc_max < length:
            continue
        best_idx = np.flatnonzero(eccs >= ecc_max * (1.0 - 1e-9))
        # Pass 2: stream tied max-eccentricity distance fields into one score vector.
        score_c = np.full(m_c, -1.0, dtype=np.float64)
        for bi in best_idx.tolist():
            d_cur = csgraph.dijkstra(
                comp_csr, directed=True, indices=local_pos[far_clusters[bi]], min_only=True
            )
            np.maximum(score_c, d_cur, out=score_c)
        if best_idx.size == 1:
            opp = members[score_c >= ecc_max * (1.0 - 1e-9)]
            opp_clusters = cluster_geodesic(opp, cluster_reach)
            if len(opp_clusters) > max_far_clusters:
                continue
            for cl in opp_clusters:
                d_cur = csgraph.dijkstra(
                    comp_csr, directed=True, indices=local_pos[cl], min_only=True
                )
                np.maximum(score_c, d_cur, out=score_c)

        has_higher_c = np.zeros(m_c, dtype=bool)
        if cu_loc.size:
            has_higher_c[cu_loc[score_c[cv_loc] > score_c[cu_loc] + 1e-9]] = True
            has_higher_c[cv_loc[score_c[cu_loc] > score_c[cv_loc] + 1e-9]] = True
        cand_loc = np.flatnonzero((score_c >= length * (1.0 - 1e-9)) & ~has_higher_c)
        if cand_loc.size == 0:
            continue
        order = np.argsort(-score_c[cand_loc], kind="stable")
        cand_loc = cand_loc[order]
        cands = members[cand_loc]
        cand_scores = score_c[cand_loc]

        tiers: list[np.ndarray] = []
        start_i = 0
        while start_i < cands.size:
            s_ref = float(cand_scores[start_i])
            end_i = start_i + 1
            while end_i < cands.size and abs(float(cand_scores[end_i]) - s_ref) <= 1e-6:
                end_i += 1
            tiers.append(cands[start_i:end_i])
            start_i = end_i

        covered_c = np.zeros(m_c, dtype=bool)
        for tier in tiers:
            if covered_c[local_pos[tier]].all():
                continue
            tier_cover_c = np.zeros(m_c, dtype=bool)
            for cl in cluster_geodesic(tier, cluster_reach):
                if covered_c[local_pos[cl]].all():
                    continue
                local_nodes, local_dists = bounded_dijkstra(cl, local_reach * (1.0 + 1e-6))
                near = local_nodes[local_dists <= length * (1.0 + 1e-9)]
                cl_score = float(score_c[local_pos[cl]].max())
                if near.size and float(score_c[local_pos[near]].max()) > cl_score + 1e-6:
                    tier_cover_c[local_pos[local_nodes[local_dists <= bump_suppress]]] = True
                    continue
                tier_cover_c[local_pos[local_nodes[local_dists <= cover_reach * (1.0 + 1e-9)]]] = (
                    True
                )
                extracted = extract_tip(cl, local_nodes, local_dists, local_reach, init_reach)
                if extracted is not None:
                    tip, stem_nodes, stem_depths = extracted
                    if is_terminal_tip(
                        cl,
                        local_nodes,
                        local_dists,
                        stem_nodes,
                        stem_depths,
                        tip["direction"],
                        tip["radius"],
                        r_self,
                        local_reach,
                        members,
                        comp_csr,
                        m_c,
                        cu_loc,
                        cv_loc,
                        local_pos,
                    ):
                        tips.append(tip)
            covered_c |= tier_cover_c
    return tips


def _bridge_voxels(
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    low: np.ndarray,
    high: np.ndarray,
    spacing: np.ndarray,
    ref_zyx: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask of voxels in ``[low, high)`` whose closed box intersects the bridge.

    Combines an exact AABB-segment supercover of the centerline (guaranteeing no
    1-voxel separating sheet can be stepped over at anisotropic resolution) with
    exact convex box-to-segment distance for the closed finite-radius capsule.
    """
    shape = tuple(int(hi - lo) for lo, hi in zip(low, high))
    offset = low if ref_zyx is None else ref_zyx
    grid = np.stack(
        np.meshgrid(
            *[
                (np.arange(lo, hi, dtype=np.float64) - float(ref)) * s
                for lo, hi, ref, s in zip(low, high, offset, spacing)
            ],
            indexing="ij",
        ),
        axis=-1,
    )
    span = end - start
    half = 0.5 * spacing
    r_closed = radius * (1.0 + 1e-9)

    def slab_test(ext: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tmin: np.ndarray = np.zeros(shape, dtype=np.float64)
        tmax: np.ndarray = np.ones(shape, dtype=np.float64)
        ok: np.ndarray = np.ones(shape, dtype=bool)
        for k in range(3):
            gk = grid[..., k]
            if abs(span[k]) > 1e-12:
                t0 = (gk - ext[k] - start[k]) / span[k]
                t1 = (gk + ext[k] - start[k]) / span[k]
                tmin = np.maximum(tmin, np.minimum(t0, t1))
                tmax = np.minimum(tmax, np.maximum(t0, t1))
            else:
                ok &= np.abs(gk - start[k]) <= ext[k] + 1e-9
        return ok & (tmin <= tmax + 1e-9), tmin, tmax

    hit_center, _, _ = slab_test(half)
    cand, tmin_r, tmax_r = slab_test(half + r_closed * (1.0 + 1e-6))
    cand &= ~hit_center

    inside = hit_center
    if cand.any():
        pts = grid[cand]
        lo_t = np.clip(tmin_r[cand], 0.0, 1.0)
        hi_t = np.clip(tmax_r[cand], 0.0, 1.0)
        if math.fsum((span * span).tolist()) > 1e-12:
            for _ in range(52):
                mid = 0.5 * (lo_t + hi_t)
                u = start + mid[:, None] * span - pts
                excess = u - np.clip(u, -half, half)
                go_right = _dot3_rows(excess, span) <= 0.0
                lo_t = np.where(go_right, mid, lo_t)
                hi_t = np.where(go_right, hi_t, mid)
        mid = 0.5 * (lo_t + hi_t)
        u = start + mid[:, None] * span - pts
        excess = u - np.clip(u, -half, half)
        inside[cand] = _norm3_rows(excess) <= r_closed
    return inside


def _bridge_connected(
    labels: np.ndarray,
    inside: np.ndarray,
    low: np.ndarray,
    aff: _Affinity,
    low_label: int,
    high_label: int,
    min_affinity: float,
) -> bool:
    """Return whether ``low_label`` reaches ``high_label`` inside ``inside`` via supported edges.

    Checks 6-neighbor connectivity using internal same-label edges plus gap/interface
    edges with finite affinity >= ``min_affinity``, rejecting continuous oblique or
    curved low-affinity walls that no single axis-aligned slice averages out.
    """
    node_id = np.full(inside.shape, -1, dtype=np.int32)
    m_nodes = int(inside.sum())
    if m_nodes == 0:
        return False
    node_id[inside] = np.arange(m_nodes, dtype=np.int32)
    src = node_id[inside & (labels == low_label)]
    dst = node_id[inside & (labels == high_label)]
    if src.size == 0 or dst.size == 0:
        return False
    us: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    for k in range(3):
        lo_s, hi_s = _axis_slice(k, None, -1), _axis_slice(k, 1, None)
        edge_mask = inside[lo_s] & inside[hi_s]
        if not edge_mask.any():
            continue
        la_e = labels[lo_s][edge_mask]
        lb_e = labels[hi_s][edge_mask]
        same = (la_e == lb_e) & (la_e > 0)
        ok = same.copy()
        if (~same).any():
            coords = np.argwhere(edge_mask)[~same] + low
            vals = aff.at(k, 1, coords)
            ok[~same] = np.isfinite(vals) & (vals >= min_affinity)
        if ok.any():
            us.append(node_id[lo_s][edge_mask][ok])
            vs.append(node_id[hi_s][edge_mask][ok])
    if not us:
        return False
    eu = np.concatenate(us)
    ev = np.concatenate(vs)
    graph = sparse.coo_matrix((np.ones(eu.size, dtype=np.int8), (eu, ev)), (m_nodes, m_nodes))
    _, comp = csgraph.connected_components(graph, directed=False)
    return bool(np.intersect1d(comp[src], comp[dst]).size)


def _bridge(
    vol: _Volume,
    aff: _Affinity | None,
    cell: np.ndarray,
    a: dict[str, Any],
    b: dict[str, Any],
    cfg: CellTypeECConfig,
) -> tuple[str | None, float | None, float | None]:
    """Check the straight bridge between two facing tips.

    Returns ``(abstention reason or None, unit affinity, distance-3 affinity)``.
    The bridge is a thin capsule from just inside one tip to just inside the
    other; it may contain only the two segments and background.
    """
    spacing = vol.spacing
    shape = np.asarray(vol.compact.shape)
    inset = spacing.max()
    radius = max(0.5 * min(a["radius"], b["radius"]), 1.5 * spacing.min())
    half = 0.5 * spacing
    if "origin_zyx" in a and "origin_zyx" in b:
        a_off = a["local_point"] - inset * a["direction"]
        b_off = b["local_point"] - inset * b["direction"]
        a_vox = a["origin_zyx"] + a_off / spacing
        b_vox = b["origin_zyx"] + b_off / spacing
        low = np.maximum(
            np.floor(np.minimum(a_vox, b_vox) - (radius + half) / spacing).astype(int) - 3, 0
        )
        high = np.minimum(
            np.ceil(np.maximum(a_vox, b_vox) + (radius + half) / spacing).astype(int) + 4, shape
        )
    else:
        start_g = a["point"] - inset * a["direction"]
        end_g = b["point"] - inset * b["direction"]
        low = np.maximum(
            np.floor((np.minimum(start_g, end_g) - radius - half) / spacing).astype(int) - 3, 0
        )
        high = np.minimum(
            np.ceil((np.maximum(start_g, end_g) + radius + half) / spacing).astype(int) + 4, shape
        )
    anchors_a = (
        np.atleast_2d(a["anchors"])
        if "anchors" in a
        else (np.atleast_2d(a["anchor"]) if "anchor" in a else None)
    )
    anchors_b = (
        np.atleast_2d(b["anchors"])
        if "anchors" in b
        else (np.atleast_2d(b["anchor"]) if "anchor" in b else None)
    )
    if anchors_a is not None and anchors_b is not None:
        low = np.minimum(low, np.minimum(anchors_a.min(axis=0), anchors_b.min(axis=0)))
        high = np.maximum(high, np.maximum(anchors_a.max(axis=0), anchors_b.max(axis=0)) + 1)
    if "origin_zyx" in a and "origin_zyx" in b:
        ref_zyx = 0.5 * (a["origin_zyx"] + b["origin_zyx"])
        start = (a["origin_zyx"] - ref_zyx) * spacing + a["local_point"] - inset * a["direction"]
        end = (b["origin_zyx"] - ref_zyx) * spacing + b["local_point"] - inset * b["direction"]
    else:
        ref_zyx = low
        start = a["point"] - inset * a["direction"] - low * spacing
        end = b["point"] - inset * b["direction"] - low * spacing
    box = tuple(slice(int(lo), int(hi)) for lo, hi in zip(low, high))
    raw_labels = vol.compact[box]
    inside = _bridge_voxels(start, end, radius, low, high, spacing, ref_zyx=ref_zyx)
    pair = (a["label"], b["label"])
    others = np.setdiff1d(np.unique(raw_labels[inside]), (0, *pair))
    if others.size:
        return ("glia_obstruction" if (cell[others] == "glia").any() else "obstructed"), None, None

    # Anchor each endpoint to every 6-connected component touched by its tied
    # minimum-distance tip anchors. When a forked terminal splits across the
    # bridge box into multiple equivalent anchor components, evaluate every pair
    # conservatively and abstain if they disagree on bridge admissibility.
    a_label, b_label = a["label"], b["label"]
    comp_in = ndimage.label(inside)[0]
    span = end - start
    abs_span = np.abs(span)
    max_span = float(abs_span.max())
    tied_axes = [k for k in range(3) if float(abs_span[k]) >= max_span * (1.0 - 1e-6)]

    def eval_masked(labels_m: np.ndarray) -> tuple[str | None, float | None, float | None]:
        src_mask = inside & (labels_m == a_label)
        dst_mask = inside & (labels_m == b_label)
        if not src_mask.any() or not dst_mask.any():
            return "no_bridge_edges", None, None
        if not np.intersect1d(comp_in[src_mask], comp_in[dst_mask]).size:
            return "no_bridge_edges", None, None
        if aff is None:
            return None, None, None

        unit_arrays: list[np.ndarray] = []
        long_arrays: list[np.ndarray] = []
        checked_any = False
        for axis in tied_axes:
            if span[axis] >= 0:
                low_label, high_label = a_label, b_label
            else:
                low_label, high_label = b_label, a_label
            lower, upper = _axis_slice(axis, None, -1), _axis_slice(axis, 1, None)
            edge_in = inside[lower] & inside[upper]
            la, lb = labels_m[lower], labels_m[upper]
            iface_low = edge_in & (la == low_label) & (lb != low_label)
            iface_high = edge_in & (la != high_label) & (lb == high_label)
            if not iface_low.any() or not iface_high.any():
                continue
            checked_any = True
            unit_arrays.append(aff.at(axis, 1, np.argwhere(iface_low) + low))
            unit_arrays.append(aff.at(axis, 1, np.argwhere(iface_high) + low))
            other_axes = tuple(k for k in range(3) if k != axis)
            low_idx = np.flatnonzero(((labels_m == low_label) & inside).any(axis=other_axes))
            high_idx = np.flatnonzero(((labels_m == high_label) & inside).any(axis=other_axes))
            if low_idx.size and high_idx.size:
                gap_start = int(low_idx.max()) + 1
                gap_stop = int(high_idx.min())
                if gap_start + 1 < gap_stop:
                    gap_bg = edge_in & (la == 0) & (lb == 0)
                    for k in range(gap_start, gap_stop - 1):
                        sl = _axis_slice(axis, k, k + 1)
                        if gap_bg[sl].any():
                            coords = np.argwhere(gap_bg[sl])
                            coords[:, axis] += k
                            unit_arrays.append(aff.at(axis, 1, coords + low))
            if aff.has_long and labels_m.shape[axis] > 3:
                s0 = _axis_slice(axis, None, -3)
                s1 = _axis_slice(axis, 1, -2)
                s2 = _axis_slice(axis, 2, -1)
                s3 = _axis_slice(axis, 3, None)
                l0, l1, l2, l3 = labels_m[s0], labels_m[s1], labels_m[s2], labels_m[s3]
                centered = (
                    inside[s1]
                    & inside[s2]
                    & (l0 == low_label)
                    & (l3 == high_label)
                    & ((l1 == low_label) | (l1 == 0))
                    & ((l2 == high_label) | (l2 == 0))
                )
                if centered.any():
                    long_arrays.append(aff.at(axis, 3, np.argwhere(centered) + low))
        if not checked_any:
            return "no_bridge_edges", None, None

        unit = min(s for s in (_mean_or_none(a_v) for a_v in unit_arrays) if s is not None)
        long = (
            min(s for s in (_mean_or_none(a_v) for a_v in long_arrays) if s is not None)
            if long_arrays
            else None
        )
        check_arrays = unit_arrays + long_arrays
        if any(_exact_mean_cmp(arr, cfg.split_min_affinity) < 0 for arr in check_arrays):
            return "low_affinity", unit, long
        if not _bridge_connected(
            labels_m, inside, low, aff, a_label, b_label, cfg.split_min_affinity
        ):
            return "low_affinity", 0.0, long
        return None, unit, long

    if anchors_a is None or anchors_b is None:
        return eval_masked(raw_labels)

    comp_a = ndimage.label(raw_labels == a_label)[0]
    ids_a = sorted({int(comp_a[tuple(pt - low)]) for pt in anchors_a} - {0})
    comp_b = ndimage.label(raw_labels == b_label)[0]
    ids_b = sorted({int(comp_b[tuple(pt - low)]) for pt in anchors_b} - {0})
    if not ids_a or not ids_b or len(ids_a) * len(ids_b) > 16:
        return "no_bridge_edges", None, None

    base_zero = np.where((raw_labels == a_label) | (raw_labels == b_label), 0, raw_labels)
    reasons: list[str] = []
    units: list[float] = []
    longs: list[float] = []
    for id_a in ids_a:
        mask_a = comp_a == id_a
        for id_b in ids_b:
            mask_b = comp_b == id_b
            labels_m = np.where(mask_a, a_label, np.where(mask_b, b_label, base_zero))
            rsn, u_val, l_val = eval_masked(labels_m)
            if rsn is not None:
                reasons.append(rsn)
            else:
                if u_val is not None:
                    units.append(u_val)
                if l_val is not None:
                    longs.append(l_val)
    if reasons:
        return min(reasons), None, None
    return None, (min(units) if units else None), (min(longs) if longs else None)


def _find_split_merges(
    tips: list[dict[str, Any]],
    vol: _Volume,
    aff: _Affinity | None,
    cell: np.ndarray,
    cfg: CellTypeECConfig,
    abstain: Counter,
) -> list[tuple[int, int, dict[str, Any]]]:
    """Pair facing axon tips; a tip with more than one admissible partner abstains."""
    n_tips = len(tips)
    if n_tips < 2:
        return []
    tip_labels = np.array([int(t["label"]) for t in tips], dtype=np.int64)
    if np.unique(tip_labels).size < 2:
        return []
    points = np.array([t["point"] for t in tips], dtype=np.float64)
    dirs = np.array([t["direction"] for t in tips], dtype=np.float64)
    radii = np.array([float(t["radius"]) for t in tips], dtype=np.float64)
    has_local = all("origin_zyx" in t and "local_point" in t for t in tips)
    if has_local:
        origins = np.array([t["origin_zyx"] for t in tips], dtype=np.float64)
        local_pts = np.array([t["local_point"] for t in tips], dtype=np.float64)
    spacing = vol.spacing
    slack = float(spacing.max())
    max_gap_nm = cfg.split_max_gap_um * 1e3
    search_r = max_gap_nm * (1.0 + 1e-9)
    min_cos = float(np.cos(np.deg2rad(cfg.split_max_angle_deg)))

    # Stream per-tip neighborhoods instead of materializing O(T^2) query_pairs,
    # retaining at most one candidate partner per tip while preserving exact counts.
    tree = cKDTree(points)
    partners: np.ndarray = np.zeros(n_tips, dtype=np.int64)
    sole_cand: dict[int, tuple[int, float, float, float]] = {}
    admissible_total = 0
    for i in range(n_tips):
        nbr_list = tree.query_ball_point(points[i], search_r)
        if len(nbr_list) <= 1:
            continue
        nbrs = np.asarray(nbr_list, dtype=np.int32)
        nbrs = nbrs[(nbrs > i) & (tip_labels[nbrs] != tip_labels[i])]
        if nbrs.size == 0:
            continue
        dir_i = dirs[i]
        facing = -_dot3_rows(dirs[nbrs], dir_i)
        ok_f = facing >= min_cos
        if not ok_f.any():
            continue
        nbrs = nbrs[ok_f]
        facing = facing[ok_f]
        if has_local:
            gap = (origins[nbrs] - origins[i]) * spacing + (local_pts[nbrs] - local_pts[i])
        else:
            gap = points[nbrs] - points[i]
        gap_nm = _norm3_rows(gap)
        ok_g = (gap_nm / 1e3) <= cfg.split_max_gap_um
        if not ok_g.any():
            continue
        nbrs, facing, gap, gap_nm = nbrs[ok_g], facing[ok_g], gap[ok_g], gap_nm[ok_g]
        ahead_a = _dot3_rows(gap, dir_i)
        ahead_b = _sum3_cols((-gap) * dirs[nbrs])
        ok_a = np.minimum(ahead_a, ahead_b) >= -slack
        if not ok_a.any():
            continue
        nbrs, facing, gap, gap_nm = nbrs[ok_a], facing[ok_a], gap[ok_a], gap_nm[ok_a]
        ahead_a, ahead_b = ahead_a[ok_a], ahead_b[ok_a]
        off_a = gap - ahead_a[:, None] * dir_i[None, :]
        off_b = (-gap) - ahead_b[:, None] * dirs[nbrs]
        offset = np.maximum(_norm3_rows(off_a), _norm3_rows(off_b))
        r_i = radii[i]
        r_j = radii[nbrs]
        ok_o = offset <= np.maximum(r_i, r_j)
        if not ok_o.any():
            continue
        nbrs, facing, gap_nm, r_j = nbrs[ok_o], facing[ok_o], gap_nm[ok_o], r_j[ok_o]
        ratio = np.maximum(r_i, r_j) / np.minimum(r_i, r_j)
        bad_r = ratio > cfg.split_max_radius_ratio
        if bad_r.any():
            abstain["axon_merge_caliber_mismatch"] += int(bad_r.sum())
        ok_r = ~bad_r
        if not ok_r.any():
            continue
        nbrs, facing, gap_nm, ratio = nbrs[ok_r], facing[ok_r], gap_nm[ok_r], ratio[ok_r]
        admissible_total += int(nbrs.size)
        partners[i] += int(nbrs.size)
        partners[nbrs] += 1
        if partners[i] == 1:
            j_idx = int(nbrs[0])
            if partners[j_idx] == 1:
                angle = float(np.rad2deg(np.arccos(np.clip(float(facing[0]), -1.0, 1.0))))
                sole_cand[i] = (j_idx, float(gap_nm[0]), angle, float(ratio[0]))

    unique_pairs = [
        (i, j, gap_v, angle_v, ratio_v)
        for i, (j, gap_v, angle_v, ratio_v) in sole_cand.items()
        if partners[i] == 1 and partners[j] == 1
    ]
    n_ambig = admissible_total - len(unique_pairs)
    if n_ambig > 0:
        abstain["axon_merge_ambiguous"] += n_ambig

    merges = []
    for i, j, gap_v, angle_v, ratio_v in unique_pairs:
        reason, unit, long = _bridge(vol, aff, cell, tips[i], tips[j], cfg)
        if reason is not None:
            abstain[f"axon_merge_{reason}"] += 1
            continue
        evidence = {
            "gap_nm": _rounded(gap_v, 1),
            "angle_deg": _rounded(angle_v, 1),
            "radius_ratio": _rounded(ratio_v),
            "affinity_unit": _rounded(unit),
            "affinity_long": _rounded(long),
        }
        merges.append((tips[i]["label"], tips[j]["label"], evidence))
    return merges


# ------------------------------------------------------------ dendrite: orphans


def _exact_orphan_affinity_ok(
    vol: _Volume,
    orphan: int,
    target: int,
    aff: _Affinity,
    threshold: float,
    check_long: bool,
) -> bool:
    """Exact rational area-weighted affinity >= threshold check for one orphan-target pair."""
    box = vol.objects[orphan - 1]
    if box is None:
        return False
    shape = vol.compact.shape
    pad = 2 if check_long else 1
    grown = tuple(slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip(box, shape))
    low = np.array([s.start for s in grown], dtype=np.int64)
    sub = vol.compact[grown]
    sp = [Fraction(float(s)) for s in vol.spacing]
    area_f = (sp[1] * sp[2], sp[0] * sp[2], sp[0] * sp[1])
    target_f = Fraction(float(threshold))

    def passes(axis_vals: list[tuple[int, np.ndarray]]) -> bool:
        if not axis_vals:
            return True
        num = Fraction(0)
        den = Fraction(0)
        for ax, vals in axis_vals:
            if vals.size == 0:
                continue
            af = area_f[ax]
            den += af * int(vals.size)
            uniq, counts = np.unique(vals, return_counts=True)
            s_ax = sum((Fraction(float(v)) * int(c) for v, c in zip(uniq, counts)), Fraction(0))
            num += af * s_ax
        return num >= target_f * den

    unit_vals: list[tuple[int, np.ndarray]] = []
    long_vals: list[tuple[int, np.ndarray]] = []
    for axis in range(3):
        sz = sub.shape[axis]
        if sz >= 2:
            lo_a = sub[_axis_slice(axis, 0, sz - 1)]
            hi_a = sub[_axis_slice(axis, 1, sz)]
            hit = ((lo_a == orphan) & (hi_a == target)) | ((lo_a == target) & (hi_a == orphan))
            if hit.any():
                unit_vals.append((axis, aff.at(axis, 1, np.argwhere(hit) + low)))
        if check_long and aff.has_long and sz >= 4:
            lo_m = sub[_axis_slice(axis, 1, sz - 2)]
            hi_m = sub[_axis_slice(axis, 2, sz - 1)]
            hit_l = ((lo_m == orphan) & (hi_m == target)) | ((lo_m == target) & (hi_m == orphan))
            if hit_l.any():
                hit_l &= sub[_axis_slice(axis, 0, sz - 3)] == lo_m
                hit_l &= sub[_axis_slice(axis, 3, sz)] == hi_m
                if hit_l.any():
                    long_vals.append((axis, aff.at(axis, 3, np.argwhere(hit_l) + low)))
    return passes(unit_vals) and passes(long_vals)


def _orphan_affinity_fails(
    vol: _Volume,
    orphan: int,
    target: int,
    aff: _Affinity,
    unit: float | None,
    long: float | None,
    threshold: float,
) -> bool:
    """Gap-free fast filter + exact rational fallback for orphan affinity >= threshold."""
    lo = threshold - 1e-6
    hi = threshold + 1e-6
    if (unit is not None and unit < lo) or (long is not None and long < lo):
        return True
    if (unit is not None and unit <= hi) or (long is not None and long <= hi):
        return not _exact_orphan_affinity_ok(vol, orphan, target, aff, threshold, long is not None)
    return False


def _exact_orphan_neighbor_weights(
    vol: _Volume,
    orphan: int,
    aff: _Affinity | None,
    flats: np.ndarray | None = None,
) -> dict[int, Fraction]:
    """Exact rational contact weight (area or affinity-weighted area) per foreground neighbour.

    When ``flats`` is supplied, inspects only the orphan's own voxel faces in
    O(|orphan|) time instead of scanning its dense grown bounding box.
    """
    shape = vol.compact.shape
    sp = [Fraction(float(s)) for s in vol.spacing]
    area_f = (sp[1] * sp[2], sp[0] * sp[2], sp[0] * sp[1])
    weights: dict[int, Fraction] = {}

    def _accum_aff_weights(other_arr: np.ndarray, vals_arr: np.ndarray, af_val: Fraction) -> None:
        if other_arr.size == 0:
            return
        g_ord = np.lexsort((vals_arr, other_arr))
        o_s = other_arr[g_ord]
        v_s = vals_arr[g_ord]
        chg = np.empty(o_s.size, dtype=bool)
        chg[0] = True
        chg[1:] = (o_s[1:] != o_s[:-1]) | (v_s[1:] != v_s[:-1])
        g_starts = np.flatnonzero(chg)
        g_stops = np.empty_like(g_starts)
        g_stops[:-1] = g_starts[1:]
        g_stops[-1] = o_s.size
        for s0, s1 in zip(g_starts.tolist(), g_stops.tolist()):
            lab = int(o_s[s0])
            weights[lab] = weights.get(lab, Fraction(0)) + af_val * Fraction(float(v_s[s0])) * (
                s1 - s0
            )

    if flats is not None:
        if flats.size == 0:
            return weights
        oz_raw, oy_raw, ox_raw = np.unravel_index(flats, shape)
        oz: np.ndarray = np.asarray(oz_raw)
        oy: np.ndarray = np.asarray(oy_raw)
        ox: np.ndarray = np.asarray(ox_raw)
        coords = (oz, oy, ox)
        c = vol.compact
        for axis in range(3):
            sz = shape[axis]
            if sz < 2:
                continue
            af = area_f[axis]
            ax_c = coords[axis]
            for step in (-1, 1):
                valid = (ax_c > 0) if step < 0 else (ax_c + 1 < sz)
                if not valid.any():
                    continue
                vz = oz[valid]
                vy = oy[valid]
                vx = ox[valid]
                nz = vz + (step if axis == 0 else 0)
                ny = vy + (step if axis == 1 else 0)
                nx = vx + (step if axis == 2 else 0)
                nbr = c[nz, ny, nx]
                hit = (nbr > 0) & (nbr != orphan)
                if not hit.any():
                    continue
                other = nbr[hit]
                if aff is None:
                    labs, counts = np.unique(other, return_counts=True)
                    for lab, cnt in zip(labs.tolist(), counts.tolist()):
                        weights[lab] = weights.get(lab, Fraction(0)) + af * int(cnt)
                else:
                    if step > 0:
                        edge_zyx = np.stack((vz[hit], vy[hit], vx[hit]), axis=1)
                    else:
                        edge_zyx = np.stack((nz[hit], ny[hit], nx[hit]), axis=1)
                    _accum_aff_weights(other, aff.at(axis, 1, edge_zyx), af)
        return weights

    box = vol.objects[orphan - 1]
    if box is None:
        return {}
    grown = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1)) for s, n in zip(box, shape))
    low = np.array([s.start for s in grown], dtype=np.int64)
    sub = vol.compact[grown]
    for axis in range(3):
        sz = sub.shape[axis]
        if sz < 2:
            continue
        lo_a = sub[_axis_slice(axis, 0, sz - 1)]
        hi_a = sub[_axis_slice(axis, 1, sz)]
        m_lo = (lo_a == orphan) & (hi_a > 0) & (hi_a != orphan)
        m_hi = (hi_a == orphan) & (lo_a > 0) & (lo_a != orphan)
        hit = m_lo | m_hi
        if not hit.any():
            continue
        other = np.where(m_lo[hit], hi_a[hit], lo_a[hit])
        af = area_f[axis]
        if aff is None:
            labs, counts = np.unique(other, return_counts=True)
            for lab, cnt in zip(labs.tolist(), counts.tolist()):
                weights[lab] = weights.get(lab, Fraction(0)) + af * int(cnt)
        else:
            _accum_aff_weights(other, aff.at(axis, 1, np.argwhere(hit) + low), af)
    return weights


def _orphan_dominance_fails(
    vol: _Volume,
    orphan: int,
    target: int,
    aff: _Affinity | None,
    dominance: float,
    threshold: float,
    w_exact: dict[int, Fraction] | None,
    flats: np.ndarray | None = None,
) -> bool:
    """Gap-free fast filter + exact rational fallback for orphan dominance >= threshold."""
    lo = threshold - 1e-6
    hi = threshold + 1e-6
    if dominance < lo:
        return True
    if dominance <= hi:
        weights = (
            w_exact
            if w_exact is not None
            else _exact_orphan_neighbor_weights(vol, orphan, aff, flats)
        )
        total = sum(weights.values(), Fraction(0))
        if total == 0:
            return threshold > 0.0
        return weights.get(target, Fraction(0)) < Fraction(float(threshold)) * total
    return False


def _orphan_contacts(
    vol: _Volume, is_orphan: np.ndarray, aff: _Affinity | None
) -> dict[int, dict[int, list[float]]]:
    """Contacts of each candidate orphan in one pass over the three axes.

    Returns ``{orphan: {neighbour: [area_nm2, unit_weighted_nm2, long_weighted_nm2,
    long_area_nm2, contact_extent_nm]}}`` over foreground neighbours only. Both
    unit and centered distance-3 affinities are weighted by physical face area
    and summed with exact Shewchuk ``math.fsum``.
    """
    n = vol.ids.size
    shape = vol.compact.shape
    spacing = vol.spacing
    face_area = (spacing[1] * spacing[2], spacing[0] * spacing[2], spacing[0] * spacing[1])
    sum_parts: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {0: [], 1: [], 2: [], 3: []}
    pos_parts: list[tuple[np.ndarray, np.ndarray]] = []

    def collect_sum(column: int, low: np.ndarray, high: np.ndarray, values: np.ndarray) -> None:
        for orphan, other in ((low, high), (high, low)):
            mine = is_orphan[orphan]
            if mine.any():
                key = orphan[mine].astype(np.int64) * n + other[mine]
                sum_parts[column].append((key, values[mine]))

    def collect_pos(low: np.ndarray, high: np.ndarray, pos: np.ndarray) -> None:
        for orphan, other in ((low, high), (high, low)):
            mine = is_orphan[orphan]
            if mine.any():
                key = orphan[mine].astype(np.int64) * n + other[mine]
                pos_parts.append((key, pos[mine]))

    for axis in range(3):
        size = shape[axis]
        if size < 2:
            continue
        low_arr = vol.compact[_axis_slice(axis, 0, size - 1)]
        high_arr = vol.compact[_axis_slice(axis, 1, size)]
        contact = (low_arr != high_arr) & (low_arr > 0) & (high_arr > 0)
        contact &= is_orphan[low_arr] | is_orphan[high_arr]
        if contact.any():
            a, b = low_arr[contact], high_arr[contact]
            area_vals = np.full(a.size, face_area[axis], dtype=np.float64)
            collect_sum(0, a, b, area_vals)
            face_pos2: np.ndarray = 2 * np.argwhere(contact).astype(np.int64)
            face_pos2[:, axis] += 1
            collect_pos(a, b, face_pos2)
            if aff is not None:
                unit = aff.scaled(aff.along(axis, 1, 0, size - 1)[contact])
                collect_sum(1, a, b, unit * face_area[axis])

        if aff is None or not aff.has_long or size < 4:
            continue
        low_mid = vol.compact[_axis_slice(axis, 1, size - 2)]
        high_mid = vol.compact[_axis_slice(axis, 2, size - 1)]
        c_long = (low_mid != high_mid) & (low_mid > 0) & (high_mid > 0)
        c_long &= is_orphan[low_mid] | is_orphan[high_mid]
        if not c_long.any():
            continue
        c_long &= vol.compact[_axis_slice(axis, 0, size - 3)] == low_mid
        c_long &= vol.compact[_axis_slice(axis, 3, size)] == high_mid
        if c_long.any():
            a_l, b_l = low_mid[c_long], high_mid[c_long]
            long_vals = aff.scaled(aff.along(axis, 3, 0, size - 3)[c_long])
            collect_sum(2, a_l, b_l, long_vals * face_area[axis])
            collect_sum(3, a_l, b_l, np.full(a_l.size, face_area[axis], dtype=np.float64))

    contacts: dict[int, dict[int, list[float]]] = {}
    for column, parts in sum_parts.items():
        if not parts:
            continue
        key = np.concatenate([k for k, _ in parts])
        if key.size == 0:
            continue
        vals = np.concatenate([v for _, v in parts])
        order = np.argsort(key, kind="stable")
        ks = key[order]
        vs = vals[order]
        starts = np.empty(ks.size, dtype=bool)
        starts[0] = True
        starts[1:] = ks[1:] != ks[:-1]
        s_idx = np.flatnonzero(starts)
        e_idx = np.empty_like(s_idx)
        e_idx[:-1] = s_idx[1:]
        e_idx[-1] = ks.size
        for s, e in zip(s_idx.tolist(), e_idx.tolist()):
            pair = int(ks[s])
            row = contacts.setdefault(pair // n, {}).setdefault(pair % n, [0.0] * 5)
            row[column] = math.fsum(vs[s:e].tolist())

    if pos_parts:
        key = np.concatenate([k for k, _ in pos_parts])
        pos2 = np.concatenate([p for _, p in pos_parts], axis=0)
        pairs, inverse = np.unique(key, return_inverse=True)
        pmin2 = np.full((pairs.size, 3), np.iinfo(np.int64).max, dtype=np.int64)
        pmax2 = np.full((pairs.size, 3), np.iinfo(np.int64).min, dtype=np.int64)
        np.minimum.at(pmin2, inverse, pos2)
        np.maximum.at(pmax2, inverse, pos2)
        extents = _norm3_rows(((pmax2 - pmin2) * 0.5) * spacing)
        for k, pair in enumerate(pairs.tolist()):
            contacts[pair // n][pair % n][4] = float(extents[k])
    return contacts


def _contact_patch_count(vol: _Volume, orphan: int, target: int) -> int:
    """Count disconnected contact patches between ``orphan`` and ``target``."""
    box = vol.objects[orphan - 1]
    if box is None:
        return 0
    shape = vol.compact.shape
    grown = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1)) for s, n in zip(box, shape))
    sub = vol.compact[grown]
    touch = np.zeros(sub.shape, dtype=bool)
    for axis in range(3):
        if sub.shape[axis] < 2:
            continue
        lo_s, hi_s = _axis_slice(axis, None, -1), _axis_slice(axis, 1, None)
        lo, hi = sub[lo_s], sub[hi_s]
        touch[lo_s] |= (lo == orphan) & (hi == target)
        touch[hi_s] |= (hi == orphan) & (lo == target)
    coords = np.argwhere(touch)
    if coords.shape[0] <= 1:
        return int(coords.shape[0])
    # Voxel-grid Chebyshev distance <= 2 links 26-adjacent contact voxels and
    # tolerates a 1-voxel jagged pinhole without bridging multi-voxel gaps in XY.
    pairs = cKDTree(coords).query_pairs(2.0, p=np.inf, output_type="ndarray")
    if pairs.size == 0:
        return int(coords.shape[0])
    graph = sparse.coo_matrix(
        (np.ones(pairs.shape[0], dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
        (coords.shape[0], coords.shape[0]),
    )
    return int(csgraph.connected_components(graph, directed=False)[0])


def _find_orphan_merges(
    vol: _Volume,
    records: Mapping[int, SegmentMorphology],
    cell: np.ndarray,
    aff: _Affinity | None,
    cfg: CellTypeECConfig,
    abstain: Counter,
) -> list[tuple[int, int, dict[str, Any]]]:
    """Attach compact unclassified orphans (spine heads) to a dominant dendrite."""
    n = vol.ids.size
    if cfg.orphan_volume_range_um3 is None:
        size_ok = (vol.counts >= cfg.orphan_min_voxels) & (vol.counts <= cfg.orphan_max_voxels)
    else:
        volume = _volumes_um3(vol)
        size_ok = (volume >= cfg.orphan_volume_range_um3[0]) & (
            volume <= cfg.orphan_volume_range_um3[1]
        )
    # Fail closed on labels absent from a partial classification override and
    # gate on border faces before checking positive head morphology.
    eligible: np.ndarray = np.zeros(n, dtype=bool)
    for index in range(1, n):
        if not size_ok[index] or cell[index] != "abstain":
            continue
        record = records.get(int(vol.ids[index]))
        if record is None or record.border_faces > cfg.orphan_max_border_faces:
            continue
        eligible[index] = True
    if not eligible.any() or not (cell == "dendrite").any():
        return []

    # Filter to orphans actually contacting at least one dendrite and gather
    # their voxel coordinates in one O(V) pass so disconnected candidates never
    # trigger quadratic bounding-box scans or dense ndimage.label calls.
    dend_contacts = [
        (orphan, neighbours)
        for orphan, neighbours in sorted(_orphan_contacts(vol, eligible, aff).items())
        if any(cell[o] == "dendrite" for o in neighbours)
    ]
    if not dend_contacts:
        return []

    cand_mask: np.ndarray = np.zeros(n, dtype=bool)
    cand_mask[[orphan for orphan, _ in dend_contacts]] = True
    c_flat = vol.compact.reshape(-1)
    cand_flat = np.flatnonzero(cand_mask[c_flat])
    cand_labs = c_flat[cand_flat]
    order = np.argsort(cand_labs, kind="stable")
    cand_flat = cand_flat[order]
    cand_labs = cand_labs[order]
    cuts: np.ndarray = np.flatnonzero(np.diff(cand_labs)) + 1
    starts = np.concatenate(([0], cuts))
    stops = np.concatenate((cuts, [cand_flat.size]))
    orphan_flats = {
        int(cand_labs[s0]): cand_flat[s0:s1] for s0, s1 in zip(starts.tolist(), stops.tolist())
    }

    if vol.dist is None:
        vol.dist = _label_distance(vol, cand_mask)
    else:
        d_flat = vol.distance.reshape(-1)
        missing: np.ndarray = np.zeros(n, dtype=bool)
        for index, flats in orphan_flats.items():
            if flats.size and float(d_flat[flats].max()) == 0.0:
                missing[index] = True
        if missing.any():
            vol.dist = np.maximum(vol.dist, _label_distance(vol, missing))
    d_flat = vol.distance.reshape(-1)

    morph_reason: dict[int, str] = {}
    for orphan, _ in dend_contacts:
        record = records[int(vol.ids[orphan])]
        if record.core_voxels < 1:
            morph_reason[orphan] = "orphan_no_core"
            continue
        flats = orphan_flats.get(orphan)
        if flats is None or flats.size == 0:
            morph_reason[orphan] = "orphan_no_core"
            continue
        # Require a single 6-connected component in O(|orphan|) time so a
        # disconnected head and a separate dendrite-touching fragment cannot
        # combine to approve a merge without dense bounding-box labeling.
        if len(_split_6conn_flats(flats, vol.compact.shape)) > 1:
            morph_reason[orphan] = "orphan_disconnected"
            continue
        # Largest inscribed sphere radius measures spine-head caliber independently
        # of an attached thin spine neck that would otherwise dominate core quantiles.
        r_max_nm = float(d_flat[flats].max())
        if r_max_nm <= 0.0:
            morph_reason[orphan] = "orphan_no_core"
            continue
        head_aspect = record.extent_um / (2e-3 * r_max_nm)
        if not (
            record.extent_um <= cfg.orphan_max_extent_um
            and record.elongation <= cfg.orphan_max_elongation
            and record.flatness <= cfg.orphan_max_flatness
            and record.fill >= cfg.orphan_min_fill
            and head_aspect <= cfg.orphan_max_aspect
        ):
            morph_reason[orphan] = "orphan_not_compact"

    merges = []
    for orphan, neighbours in dend_contacts:
        others = np.array(sorted(neighbours))
        rows = np.array([neighbours[o] for o in others])
        area = rows[:, 0]
        # With affinity, each face contributes affinity * face_area so
        # anisotropic Z and XY faces are weighted by physical area.
        weight = rows[:, 1] if aff is not None else area
        best = int(np.argmax(weight))
        w_exact: dict[int, Fraction] | None = None
        tied_top = False
        if weight.size > 1:
            second_w = float(np.partition(weight, -2)[-2])
            if second_w >= float(weight[best]) * (1.0 - 1e-6):
                w_exact = _exact_orphan_neighbor_weights(vol, orphan, aff, orphan_flats.get(orphan))
                max_w = max(w_exact.values(), default=Fraction(0))
                tied = [o for o in others.tolist() if w_exact.get(o, Fraction(0)) == max_w]
                if len(tied) == 1:
                    best = int(np.searchsorted(others, tied[0]))
                else:
                    tied_top = True
        target = int(others[best])
        total_weight = math.fsum(weight.tolist())
        total_area = math.fsum(area.tolist())
        dominance = float(weight[best] / total_weight) if total_weight > 0 else 0.0
        unit = float(rows[best, 1] / area[best]) if aff is not None else None
        long = float(rows[best, 2] / rows[best, 3]) if rows[best, 3] > 0 else None
        contact_extent_nm = float(rows[best, 4])
        if tied_top:
            abstain["orphan_low_dominance"] += 1
        elif cell[target] != "dendrite":
            abstain[f"orphan_dominant_neighbour_{cell[target]}"] += 1
        elif orphan in morph_reason:
            abstain[morph_reason[orphan]] += 1
        elif area[best] / 1e6 < cfg.orphan_min_contact_area_um2:
            abstain["orphan_small_contact"] += 1
        elif contact_extent_nm / 1e3 > cfg.orphan_max_contact_extent_um:
            abstain["orphan_extensive_contact"] += 1
        elif _contact_patch_count(vol, orphan, target) > cfg.orphan_max_contact_patches:
            abstain["orphan_multiple_contacts"] += 1
        elif aff is not None and _orphan_affinity_fails(
            vol, orphan, target, aff, unit, long, cfg.orphan_min_affinity
        ):
            abstain["orphan_low_affinity"] += 1
        elif _orphan_dominance_fails(
            vol,
            orphan,
            target,
            aff,
            dominance,
            cfg.orphan_min_contact_dominance,
            w_exact,
            orphan_flats.get(orphan),
        ):
            abstain["orphan_low_dominance"] += 1
        else:
            evidence = {
                "contact_area_um2": _rounded(area[best] / 1e6, 6),
                "contact_extent_um": _rounded(contact_extent_nm / 1e3),
                "contact_fraction": _rounded(area[best] / total_area),
                "dominance": _rounded(dominance),
                "affinity_unit": _rounded(unit),
                "affinity_long": _rounded(long),
            }
            merges.append((int(orphan), target, evidence))
    return merges


# ------------------------------------------------------------------ public API


def _widen_label_dtype(dtype: np.dtype, max_needed: int) -> np.dtype:
    """Return an integer dtype able to hold non-negative labels up to ``max_needed``."""
    if max_needed <= np.iinfo(dtype).max:
        return dtype
    candidates = (
        (np.int8, np.int16, np.int32, np.int64, np.uint64)
        if np.issubdtype(dtype, np.signedinteger)
        else (np.uint8, np.uint16, np.uint32, np.uint64)
    )
    for candidate in candidates:
        if max_needed <= np.iinfo(candidate).max:
            return np.dtype(candidate)
    raise OverflowError(
        f"Cannot allocate fresh label {max_needed}: exceeds uint64 maximum ({np.iinfo(np.uint64).max})"
    )


def _cell_types(vol: _Volume, records: Mapping[int, SegmentMorphology]) -> np.ndarray:
    """Class per compact label; labels missing from ``records`` fail closed as unclassified."""
    cell: np.ndarray = np.full(vol.ids.size, "unclassified", dtype=object)
    for index in range(1, vol.ids.size):
        record = records.get(int(vol.ids[index]))
        if record is not None:
            if record.cell_type not in CELL_TYPES:
                raise ValueError(f"Unknown cell type {record.cell_type!r}")
            cell[index] = record.cell_type
    cell[0] = "background"
    return cell


def correct_by_cell_type(
    seg: np.ndarray,
    affinity: np.ndarray | None = None,
    *,
    resolution: tuple[float, float, float] = (30.0, 6.0, 6.0),
    affinity_axes: str = "zyx",
    edge_storage: str = "destination",
    classification: Mapping[int, SegmentMorphology] | None = None,
    config: CellTypeECConfig | None = None,
) -> tuple[np.ndarray, CellTypeECReport]:
    """Apply axon- and dendrite-specific corrections; glia is left untouched.

    Args:
        seg: 3D integer instance segmentation (ZYX, 0 = background). Never
            modified; labels may be large or non-contiguous.
        affinity: Optional ``(3, Z, Y, X)`` unit edges or ``(6, Z, Y, X)`` unit
            plus distance-3 edges, ``float16``/``float32``/``float64`` in [0, 1]
            or ``uint8`` (scaled to ``float64`` via ``value / 255.0``). Without
            it the corrections use geometry alone.
        resolution: Voxel size in nm, ZYX.
        affinity_axes: Channel order within each triple, ``"zyx"`` or ``"xyz"``.
        edge_storage: ``"destination"`` when ``affinity[c, p]`` is the edge
            between ``p - d`` and ``p``; ``"source"`` when it is between ``p``
            and ``p + d``.
        classification: Output of :func:`classify_segments` for ``seg``, possibly
            with ``cell_type`` overridden. Computed when omitted.
        config: Correction thresholds.

    Returns:
        ``(corrected, report)``. ``corrected`` has the dtype of ``seg`` unless
        new labels need a wider one.
    """
    if config is None:
        cfg = CellTypeECConfig()
    elif isinstance(config, CellTypeECConfig):
        cfg = config
    else:
        raise TypeError(f"config must be a CellTypeECConfig, got {type(config).__name__}")
    if classification is not None and not isinstance(classification, Mapping):
        raise TypeError(f"classification must be a mapping, got {type(classification).__name__}")
    started = time.perf_counter()
    timings: dict[str, float] = {}
    abstain: Counter = Counter()
    report = CellTypeECReport()

    def lap(name: str, since: float) -> float:
        now = time.perf_counter()
        timings[name] = round(now - since, 3)
        return now

    vol = _load_volume(seg, resolution)
    aff = None
    if affinity is not None:
        aff = _Affinity(affinity, vol.compact.shape, affinity_axes, edge_storage)
    clock = lap("load", started)

    records = classification if classification is not None else _measure(vol, cfg.morphology)
    cell = _cell_types(vol, records)
    report.counts_by_class = {name: int((cell == name).sum()) for name in CELL_TYPES}
    clock = lap("classify", clock)

    out = np.array(seg, copy=True, order="C")
    next_label = int(vol.ids.max()) + 1

    # One sweep over the axon-class segments: cut false merges, and collect the
    # free ends of the segments left intact for the false-split check.
    # `cut_max_voxels` caps false-merge cutting only and never suppresses split
    # merging or records `axon_too_large` when cutting is disabled.
    axons = np.flatnonzero(cell == "axon")
    tips: list[dict[str, Any]] = []
    if axons.size and (cfg.enable_axon_cut or cfg.enable_axon_split_merge):
        if cfg.enable_axon_cut:
            too_large = vol.counts[axons] > cfg.cut_max_voxels
            abstain["axon_too_large"] += int(too_large.sum())
            if not cfg.enable_axon_split_merge:
                axons = axons[~too_large]
        if axons.size:
            if vol.dist is None:
                vol.dist = _label_distance(vol, cell == "axon")
            for label, cloud in _clouds(vol, axons):
                r_med = records[int(vol.ids[label])].r_med_nm
                edges = _grid_edges(cloud, vol.compact.shape)
                u, v, axis = edges
                weighted = sparse.csr_matrix(
                    (vol.spacing[axis], (u, v)), (cloud.flat.size, cloud.flat.size)
                )
                found = None
                if (
                    cfg.enable_axon_cut
                    and r_med is not None
                    and vol.counts[label] <= cfg.cut_max_voxels
                ):
                    found = _find_cut(
                        cloud, r_med, vol, aff, cfg, abstain, edges=edges, weighted=weighted
                    )
                if found is None:
                    if cfg.enable_axon_split_merge:
                        tips.extend(
                            {**tip, "label": label}
                            for tip in _tips(cloud, vol, cfg, edges=edges, weighted=weighted)
                        )
                    continue
                piece, interfaces = found
                pieces = int(piece.max())
                new_labels = list(range(next_label, next_label + pieces))
                target_dtype = _widen_label_dtype(out.dtype, new_labels[-1])
                if target_dtype != out.dtype:
                    out = out.astype(target_dtype, order="C")
                next_label += pieces
                flat = out.ravel()
                for k, new in enumerate(new_labels, start=1):
                    flat[cloud.flat[piece == k]] = new
                report.cuts_applied += pieces
                report.edits.append(
                    {
                        "type": "axon_cut",
                        "label": int(vol.ids[label]),
                        "new_labels": new_labels,
                        "piece_voxels": np.bincount(piece).tolist(),
                        "interfaces": interfaces,
                    }
                )
    clock = lap("axon_sweep", clock)

    # Merges are collected first and applied together. A segment that was cut
    # contributed no tips, so it takes no part in them.
    merges: list[tuple[int, int, str, dict[str, Any]]] = []
    for a, b, evidence in _find_split_merges(tips, vol, aff, cell, cfg, abstain):
        merges.append((a, b, "axon_merge", evidence))
    clock = lap("axon_split_merge", clock)

    if cfg.enable_dendrite_orphan_merge:
        for orphan, target, evidence in _find_orphan_merges(vol, records, cell, aff, cfg, abstain):
            merges.append((orphan, target, "dendrite_orphan_merge", evidence))
    clock = lap("dendrite_orphan_merge", clock)

    # Each merged group keeps the label of its largest member (a dendrite always
    # outweighs its orphans).
    parent: dict[int, int] = {}

    def root(i: int) -> int:
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    effective_merges: list[tuple[int, int, str, dict[str, Any]]] = []
    pair_edit_idx: dict[tuple[int, int], int] = {}
    extra_bridges: dict[int, list[dict[str, Any]]] = {}
    for a, b, kind, evidence in merges:
        ra, rb = root(a), root(b)
        pair_key = (min(a, b), max(a, b))
        if ra != rb:
            keep, drop = (ra, rb) if vol.counts[ra] >= vol.counts[rb] else (rb, ra)
            parent[drop] = keep
            pair_edit_idx[pair_key] = len(effective_merges)
            effective_merges.append((a, b, kind, evidence))
        else:
            tagged = {"labels": [int(vol.ids[a]), int(vol.ids[b])], **evidence}
            if pair_key in pair_edit_idx:
                extra_bridges.setdefault(pair_edit_idx[pair_key], []).append(tagged)
            else:
                # Transitive redundant bridge across already-merged components: attach
                # with its own endpoint labels to an existing edit in the same component.
                for idx, (ea, _, _, _) in enumerate(effective_merges):
                    if root(ea) == ra:
                        extra_bridges.setdefault(idx, []).append(tagged)
                        break

    for idx, (a, b, kind, evidence) in enumerate(effective_merges):
        keep = root(a)
        edit: dict[str, Any] = {
            "type": kind,
            "labels": [int(vol.ids[a]), int(vol.ids[b])],
            "kept_label": int(vol.ids[keep]),
            **evidence,
        }
        if idx in extra_bridges:
            primary = {"labels": [int(vol.ids[a]), int(vol.ids[b])], **evidence}
            edit["supporting_bridges"] = [primary, *extra_bridges[idx]]
        report.edits.append(edit)
        if kind == "axon_merge":
            report.axon_merges_applied += 1
        else:
            report.dendrite_merges_applied += 1
    for label in list(parent):
        keep = root(label)
        if keep != label:
            box = vol.objects[label - 1]
            out[box][vol.compact[box] == label] = int(vol.ids[keep])
    report.merges_applied = report.axon_merges_applied + report.dendrite_merges_applied
    clock = lap("apply", clock)

    report.abstentions = {name: int(count) for name, count in sorted(abstain.items()) if count}
    lap("total", started)
    report.timings_s = timings
    logger.info(
        "cell-type correction: %d cuts, %d axon merges, %d dendrite merges, %d abstentions",
        report.cuts_applied,
        report.axon_merges_applied,
        report.dendrite_merges_applied,
        sum(report.abstentions.values()),
    )
    return out, report


def decode_cell_type_correction(
    segmentation: np.ndarray,
    affinity: np.ndarray | None = None,
    *,
    resolution: tuple[float, float, float] = (30.0, 6.0, 6.0),
    affinity_axes: str = "zyx",
    edge_storage: str = "destination",
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Decode-pipeline step around :func:`correct_by_cell_type`.

    ``config`` holds :class:`CellTypeECConfig` fields, with classifier thresholds
    nested under ``morphology``. To pass the predicted affinities, set
    ``use_original_input: true`` and ``original_input_kwarg: affinity`` on the step.
    """
    seg = np.asarray(segmentation)
    lead = seg.ndim == 4 and seg.shape[0] == 1
    if config is None:
        options: dict[str, Any] = {}
    elif isinstance(config, Mapping):
        options = dict(config)
    else:
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw_morph = options.pop("morphology", None)
    if raw_morph is None:
        morphology = MorphCellTypeConfig()
    elif isinstance(raw_morph, MorphCellTypeConfig):
        morphology = raw_morph
    elif isinstance(raw_morph, Mapping):
        morphology = MorphCellTypeConfig(**dict(raw_morph))
    else:
        raise TypeError(
            f"morphology config must be a mapping or MorphCellTypeConfig, got {type(raw_morph).__name__}"
        )
    corrected, _ = correct_by_cell_type(
        seg[0] if lead else seg,
        affinity,
        resolution=resolution,
        affinity_axes=affinity_axes,
        edge_storage=edge_storage,
        config=CellTypeECConfig(morphology=morphology, **options),
    )
    return corrected[None] if lead else corrected
