"""Reconnect EMNeuron orphans by competing contact evidence or two-sided line fits."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree
from scipy.special import expit

_LOG = logging.getLogger(__name__)

# Ordered as in _features. Ridge logistic fit to the fraction of each contact's
# new foreground pairs that would be correct, on the ten 6168 tuning chunks.
_COEFFICIENTS = np.array(
    [
        -0.888480711,
        -14.339006571,
        8.273239997,
        19.17978672,
        -0.5812857,
        -0.413234465,
        -0.402776202,
        -0.167427052,
        -0.056508125,
        -0.491780185,
        5.194744077,
        -1.172653153,
        0.055026998,
        0.055883841,
        0.359375447,
        1.032862203,
        0.291956603,
        0.291707987,
        -3.947713259,
        0.447205126,
        -0.93677593,
        0.507373608,
    ]
)


def _dense(segmentation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compact sparse 64-bit IDs, reserving index zero even on fully labeled grids."""
    labels = np.asarray(segmentation)
    if labels.ndim != 3 or labels.dtype.kind not in "iu" or not labels.size or labels.min() < 0:
        raise ValueError("Expected nonnegative integer ZYX segmentation")
    ids, inverse = np.unique(labels, return_inverse=True)
    seg = inverse.reshape(labels.shape).astype(np.int32)
    if ids[0]:
        ids = np.insert(ids, 0, 0)
        seg += 1
    return ids, seg


def _features(seg, aff):
    """Contact statistics on dense labels using destination-indexed XYZ affinities."""
    n = int(seg.max()) + 1
    sizes = np.bincount(seg.ravel(), minlength=n)
    border = np.zeros(n, dtype=bool)
    keys, weights = [], []
    for c, axis in enumerate((2, 1, 0)):
        border[seg.take([0, -1], axis=axis)] = True
        a = np.moveaxis(seg, axis, 0)
        u, v = a[:-1], a[1:]
        mask = (u != v) & (u != 0) & (v != 0)
        i, j = u[mask], v[mask]
        keys.append(np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j))
        weights.append(np.moveaxis(aff[c], axis, 0)[1:][mask])
    key, idx, area = np.unique(np.concatenate(keys), return_inverse=True, return_counts=True)
    a, b = key // n, key % n
    child, parent = np.where(sizes[a] <= sizes[b], [a, b], [b, a])
    w = np.concatenate(weights)
    mean = np.bincount(idx, weights=w) / area
    sd = np.sqrt(np.maximum(0, np.bincount(idx, weights=w * w) / area - mean**2))
    peak = np.zeros(len(key))
    np.maximum.at(peak, idx, w)
    z_fraction = np.bincount(idx[len(weights[0]) + len(weights[1]) :], minlength=len(key)) / area
    sides = np.r_[a, b]
    surface = np.bincount(sides, weights=np.tile(area, 2), minlength=n)
    support = np.bincount(idx, weights=np.maximum(w - 0.35, 0))
    total = np.bincount(sides, weights=np.tile(support, 2), minlength=n)
    strength = support / (total[child] + 0.1)
    coverage = area / surface[child]
    size = np.log1p(sizes[child])
    large = np.log1p(sizes[parent])
    contact = np.log1p(area)
    features = np.column_stack(
        [
            np.ones(len(key)),
            mean,
            sd,
            peak,
            z_fraction,
            contact,
            size,
            large,
            border[child],
            border[parent],
            coverage,
            strength,
            np.log1p(support),
            np.bincount(idx, weights=w >= 0.5) / area,
            np.bincount(idx, weights=w < 0.2) / area,
            mean * size,
            mean * large,
            mean * contact,
            sd * contact,
            mean * z_fraction,
            coverage * size,
            strength * size,
        ]
    )
    return child, parent, sizes, features


def _select(child, parent, sizes, probability, min_score):
    """Keep only unambiguous choices. A receiving parent cannot itself move."""
    n = len(sizes)
    # Rank every competitor, even if that segment could not be an anchor.
    sides = np.r_[child, parent]
    p = np.tile(probability, 2)
    best = np.full(n, -1.0)
    np.maximum.at(best, sides, p)
    is_best = p == best[sides]
    ties = np.bincount(sides[is_best], minlength=n)
    second = np.zeros(n)
    np.maximum.at(second, sides[~is_best], p[~is_best])
    take = (probability >= min_score) & (probability == best[child]) & (ties[child] == 1)
    take &= probability - second[child] >= 0.15
    take &= (sizes[child] >= 4) & (sizes[parent] >= 128)
    # A large child must be the parent's best continuation too.
    take &= (sizes[child] < 10_000) | (
        (probability == best[parent]) & (ties[parent] == 1) & (probability - second[parent] >= 0.15)
    )
    receiving = np.zeros(n, dtype=bool)
    receiving[parent[take]] = True
    return take & ~receiving[child]


def reconnect_orphans(
    segmentation: np.ndarray, *, affinities: np.ndarray, min_score: float = 0.8
) -> np.ndarray:
    """One conservative contact pass on R6 labels, retaining all unchosen IDs."""
    ids, seg = _dense(segmentation)
    aff = np.asarray(affinities)
    if aff.shape != (3, *seg.shape) or aff.dtype.kind not in "fiu":
        raise ValueError("Expected three XYZ affinity channels on the segmentation grid")
    if not np.isfinite(aff).all() or aff.min() < 0 or aff.max() > 1:
        raise ValueError("Expected finite affinity probabilities in [0, 1]")
    if not 0.5 <= min_score <= 1:
        raise ValueError("min_score must be in [0.5, 1]")
    child, parent, sizes, x = _features(seg, aff.astype(np.float32, copy=False))
    probability = expit(x @ _COEFFICIENTS)
    take = _select(child, parent, sizes, probability, min_score)
    mapping = ids.copy()
    mapping[child[take]] = ids[parent[take]]
    for c, p, score in zip(child[take], parent[take], probability[take]):
        _LOG.info("Orphan joined segment %d to %d (score %.4f)", ids[c], ids[p], score)
    return mapping[seg]


@dataclass
class _Tip:
    label: int
    point: np.ndarray
    outward: np.ndarray
    radius: float


def _tip(seg, label, box, axis, sign, fit, spacing):
    """Least-squares line through the last contiguous cross-section centroids."""
    stop = box[axis].stop if sign > 0 else box[axis].start
    if stop in (0, seg.shape[axis]):
        return None
    cut = list(box)
    cut[axis] = slice(stop - fit, stop) if sign > 0 else slice(stop, stop + fit)
    coords = np.nonzero(seg[tuple(cut)] == label)
    t = coords[axis]
    counts = np.bincount(t, minlength=fit)
    if not counts.all():
        return None
    centers = np.column_stack([np.bincount(t, weights=v) / counts for v in coords])
    centers += [s.start for s in cut]
    # Parameter zero is the outer face of the end slice, increasing outwards.
    u = (np.arange(fit) + 0.5 - (fit if sign > 0 else 0)) * sign
    # Centered degree-one polynomial fit avoids a Vandermonde solve at each tip.
    x = u - u.mean()
    slope = (x @ centers) * spacing / (x @ x)
    point = centers.mean(axis=0) * spacing - u.mean() * slope
    speed = np.linalg.norm(slope)
    direction = slope / speed
    radius = np.sqrt(np.median(counts) * np.prod(spacing) / (np.pi * speed))
    residual = centers * spacing - (u[:, None] * slope + point)
    rms = np.sqrt(np.mean((residual**2).sum(axis=1)))
    # Avoid extrapolating across the side of a wide tube, a fork, or a noisy tip.
    if speed * fit < 2 * radius or rms > 0.45 * radius or abs(direction[axis]) < 0.55:
        return None
    index = np.rint(centers[-1 if sign > 0 else 0]).astype(int)
    if seg[tuple(index)] != label:
        return None
    return _Tip(label, point, direction, radius)


def _compatible(a, b, max_gap):
    if a.label == b.label or a.outward @ b.outward > -0.87:
        return False
    r = min(a.radius, b.radius)
    if max(a.radius, b.radius) > 1.8 * r:
        return False
    delta = b.point - a.point
    if np.linalg.norm(delta) > max_gap:
        return False
    # Both extrapolations must reach the opposite end within its shaft.
    for d, v in ((delta, a.outward), (-delta, b.outward)):
        distance = float(d @ v)
        if distance <= 0 or np.linalg.norm(d - distance * v) > 0.7 * r:
            return False
    return True


def _clear(a, b, seg, counts, spacing, debris):
    start = a.point / spacing
    end = b.point / spacing
    n = int(np.ceil(np.linalg.norm(end - start) * 4)) + 2
    path = np.rint(np.linspace(start, end, n)).astype(int)
    if np.any(path < 0) or np.any(path >= seg.shape):
        return False
    for label in np.unique(seg[tuple(path.T)]):
        if label not in (0, a.label, b.label) and counts[label] > debris:
            return False
    return True


def reconnect_gaps(
    segmentation: np.ndarray,
    *,
    max_gap: float = 8,
    fit_slices: int = 8,
    min_size: int = 128,
    max_debris: int = 0,
    spacing_zyx: tuple[float, float, float] = (1, 1, 1),
) -> np.ndarray:
    """Match facing tips across a bounded gap measured in spacing units.

    The smaller fragment acquires the larger fragment's ID. Gaps keep their exact
    input labels. Ambiguous fragments cannot create a chain in the simultaneous pass.
    """
    spacing = np.asarray(spacing_zyx, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or spacing.min() <= 0:
        raise ValueError("Expected three finite positive ZYX spacings")
    if not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("max_gap must be finite and positive")
    if any(type(x) is not int for x in (fit_slices, min_size, max_debris)) or (
        fit_slices < 3 or min_size < 1 or not 0 <= max_debris < min_size
    ):
        raise ValueError("Need at least three fit slices and 0 <= max_debris < min_size")

    ids, seg = _dense(segmentation)
    counts = np.bincount(seg.ravel())
    boxes = find_objects(seg)
    partners: dict[int, set[int]] = {}
    for axis in range(3):
        left: list[_Tip] = []
        right: list[_Tip] = []
        for i in np.flatnonzero(counts >= min_size):
            if i == 0:
                continue
            box = boxes[i - 1]
            if box[axis].stop - box[axis].start < fit_slices:
                continue
            for sign, tips in ((1, left), (-1, right)):
                tip = _tip(seg, i, box, axis, sign, fit_slices, spacing)
                if tip is not None:
                    tips.append(tip)
        if not right:
            continue
        tree = cKDTree([b.point for b in right])
        for a in left:
            for j in tree.query_ball_point(a.point, max_gap):
                b = right[j]
                # Bounding boxes must be separated by at least one full slice.
                if boxes[b.label - 1][axis].start <= boxes[a.label - 1][axis].stop:
                    continue
                if not _compatible(a, b, max_gap):
                    continue
                if _clear(a, b, seg, counts, spacing, max_debris):
                    partners.setdefault(a.label, set()).add(b.label)
                    partners.setdefault(b.label, set()).add(a.label)

    mapping = ids.copy()
    for tip, neighbors in partners.items():
        if len(neighbors) != 1:
            continue
        other = next(iter(neighbors))
        if tip > other or len(partners[other]) != 1:
            continue
        child, parent = (tip, other) if counts[tip] < counts[other] else (other, tip)
        mapping[child] = ids[parent]
        _LOG.info("Gap joined segment %d to %d", ids[child], ids[parent])
    return mapping[seg]
