"""Conservative fragment proposals inside one target mask, without graph edits.

Affinities are source-indexed: channel ``axis`` at ``p`` represents the edge
``(p, p + e_axis)`` in ZYX order. Tube tracking adapts the FIX-006 forward/backward
plane-connectivity prototype. Fragments deliberately over-split; their boundaries
are proposals, not evidence of biological errors.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from numbers import Real

import cc3d
import numpy as np
from skimage.segmentation import watershed

__all__ = ["normalize_affinities", "split_fragments"]

_PROBABILITY_BLOCK_VALUES = 1 << 20


def _validate_probabilities(array: np.ndarray) -> None:
    """Validate read-only blocks without a full-volume boolean temporary."""
    with np.nditer(
        array,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly"],
        order="K",
        buffersize=_PROBABILITY_BLOCK_VALUES,
    ) as iterator:
        for values in iterator:
            block = np.asarray(values)
            if (
                not np.all(np.isfinite(block))
                or block.min(initial=0) < 0
                or block.max(initial=1) > 1
            ):
                raise ValueError("floating affinities must be finite probabilities in [0, 1]")


def normalize_affinities(aff: np.ndarray) -> np.ndarray:
    """Copy uint8/255 or finite floating probabilities to float32 CZYX.

    Exactly three source-indexed Z/Y/X channels are required. No sigmoid
    restoration, channel reversal, or implicit integer rescaling is performed.
    """
    array = np.asarray(aff)
    if array.ndim != 4 or array.shape[0] != 3:
        raise ValueError("affinities must have shape (3, Z, Y, X)")
    if array.dtype == np.uint8:
        output = array.astype(np.float32)
        np.divide(output, np.float32(255), out=output)
        return output
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("affinities must be uint8 or floating probabilities")
    _validate_probabilities(array)
    return array.astype(np.float32, copy=True)


def _minimum_incident(affinities: np.ndarray, axes: Iterable[int]) -> np.ndarray:
    """Lowest incident edge on selected axes; ignore edges leaving the array."""
    minimum = np.ones(affinities.shape[1:], dtype=np.float32)
    for axis in axes:
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low_index, high_index = tuple(low), tuple(high)
        edge = affinities[(axis, *low_index)]
        np.minimum(minimum[low_index], edge, out=minimum[low_index])
        np.minimum(minimum[high_index], edge, out=minimum[high_index])
    return minimum


def _seeded_pieces(
    mask: np.ndarray, minimum: np.ndarray, threshold: float, min_seed_voxels: int
) -> tuple[np.ndarray, int]:
    """Watershed with at least one marker in every connected mask component.

    A component without a surviving confident seed becomes one fallback marker.
    This preserves tiny/seedless tissue without inventing an evidence-based cut.
    """
    connectivity = 4 if mask.ndim == 2 else 6
    seeds = cc3d.connected_components(
        mask & (minimum > threshold), connectivity=connectivity, out_dtype=np.uint32
    )
    counts = np.bincount(seeds.ravel())
    keep = counts >= min_seed_voxels
    keep[0] = False
    seeds[~keep[seeds]] = 0
    components, n_components = cc3d.connected_components(
        mask, connectivity=connectivity, out_dtype=np.uint32, return_N=True
    )
    seeded_components = np.unique(components[seeds > 0])
    missing = np.setdiff1d(np.arange(1, n_components + 1), seeded_components)
    next_seed = int(seeds.max(initial=0)) + 1
    for component in missing:
        seeds[components == component] = next_seed
        next_seed += 1
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.uint32), 0
    pieces = watershed(1.0 - minimum, markers=seeds, mask=mask, connectivity=1)
    return pieces.astype(np.uint32, copy=False), int(len(missing))


def _sweep(
    order: Iterable[int],
    pieces_of: Callable[[int], np.ndarray],
    minimum: np.ndarray,
    min_overlap_voxels: int,
    min_overlap_fraction: float,
) -> tuple[np.ndarray, int, int]:
    """Propagate track IDs, splitting each joined plane piece by prior tracks."""
    labels = np.zeros(minimum.shape, dtype=np.uint32)
    previous = None
    next_track, cuts = 1, 0
    for plane in order:
        # A track can fork into disjoint planar pieces. Each must have its own
        # marker support when sweeping backward through the forward labels.
        pieces = cc3d.connected_components(pieces_of(plane), connectivity=4, out_dtype=np.uint32)
        current = np.zeros(minimum.shape[1:], dtype=np.uint32)
        sizes = np.bincount(previous.ravel()) if previous is not None else None
        for piece in np.unique(pieces[pieces > 0]):
            piece_mask = pieces == piece
            ids: np.ndarray = np.zeros(0, dtype=np.uint32)
            if previous is not None:
                ids, counts = np.unique(previous[piece_mask & (previous > 0)], return_counts=True)
                eligible = (counts >= min_overlap_voxels) & (
                    counts >= min_overlap_fraction * sizes[ids]
                )
                ids = ids[eligible]
            if len(ids) == 0:
                current[piece_mask] = next_track
                next_track += 1
            elif len(ids) == 1:
                current[piece_mask] = ids[0]
            else:
                markers = np.where(piece_mask & np.isin(previous, ids), previous, 0)
                assigned = watershed(
                    1.0 - minimum[plane], markers=markers, mask=piece_mask, connectivity=1
                )
                current[piece_mask] = assigned[piece_mask]
                cuts += 1
        labels[plane] = current
        previous = current
    return labels, next_track - 1, cuts


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def split_fragments(
    mask: np.ndarray,
    affinities: np.ndarray,
    *,
    mode: str = "tubes",
    axis: int = 0,
    seed_threshold: float = 0.9,
    min_seed_voxels: int = 50,
    min_overlap_voxels: int = 100,
    min_overlap_fraction: float = 0.2,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return compact, six-connected uint32 fragments with exactly ``mask`` support.

    ``mask`` must be boolean ZYX and affinities normalized floating CZYX.
    ``axis`` selects the tracking direction for tubes; affinity channel semantics
    always remain Z/Y/X. Watershed uses all six incident edges. Tube mode uses
    in-plane four-connected pieces and forward/backward track agreement.

    No input is modified or copied for normalization; normalized arrays are read
    directly after bounded-block validation. Empty masks return an empty
    partition. Seedless mask components are retained using fallback markers,
    recorded in ``stats``.
    """
    target = np.asarray(mask)
    if target.ndim != 3 or target.dtype != np.bool_:
        raise ValueError("mask must be a boolean ZYX array")
    probabilities = np.asarray(affinities)
    if not np.issubdtype(probabilities.dtype, np.floating):
        raise ValueError("split_fragments requires normalized floating affinities")
    if probabilities.ndim != 4 or probabilities.shape[0] != 3:
        raise ValueError("affinities must have shape (3, Z, Y, X)")
    if probabilities.shape[1:] != target.shape:
        raise ValueError("affinities and mask must have the same spatial shape")
    _validate_probabilities(probabilities)
    if mode not in {"tubes", "watershed"}:
        raise ValueError("mode must be 'tubes' or 'watershed'")
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)) or axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2")
    for name, value in (
        ("seed_threshold", seed_threshold),
        ("min_overlap_fraction", min_overlap_fraction),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be finite and in [0, 1]")
        numeric = float(value)
        if not np.isfinite(numeric) or not 0 <= numeric <= 1:
            raise ValueError(f"{name} must be finite and in [0, 1]")
    min_seed_voxels = _positive_integer(min_seed_voxels, "min_seed_voxels")
    min_overlap_voxels = _positive_integer(min_overlap_voxels, "min_overlap_voxels")
    target_voxels = int(target.sum())
    if target_voxels > np.iinfo(np.uint32).max:
        raise ValueError("target is too large for uint32 fragment IDs")
    stats: dict[str, object] = {
        "mode": mode,
        "axis": int(axis),
        "target_voxels": target_voxels,
        "fragments": 0,
        "fallback_seed_components": 0,
        "forward_tracks": 0,
        "backward_tracks": 0,
        "forward_cuts": 0,
        "backward_cuts": 0,
    }
    if not target_voxels:
        return np.zeros(target.shape, dtype=np.uint32), stats

    if mode == "watershed":
        minimum = _minimum_incident(probabilities, range(3))
        proposals, fallback = _seeded_pieces(target, minimum, seed_threshold, min_seed_voxels)
        del minimum
    else:
        minimum = np.moveaxis(
            _minimum_incident(probabilities, [a for a in range(3) if a != axis]), axis, 0
        )
        planes = np.moveaxis(target, axis, 0)
        fallback = 0

        def pieces_of(plane: int) -> np.ndarray:
            nonlocal fallback
            pieces, count = _seeded_pieces(
                planes[plane], minimum[plane], seed_threshold, min_seed_voxels
            )
            fallback += count
            return pieces

        forward, forward_tracks, forward_cuts = _sweep(
            range(len(planes)), pieces_of, minimum, min_overlap_voxels, min_overlap_fraction
        )
        backward, backward_tracks, backward_cuts = _sweep(
            range(len(planes) - 1, -1, -1),
            lambda plane: forward[plane],
            minimum,
            min_overlap_voxels,
            min_overlap_fraction,
        )
        del pieces_of, minimum, planes
        # Allocate once in original ZYX C order, even when tracking another axis.
        # Copy/ufunc casting promotes uint32 tracks without uint64 volume temps.
        proposals = np.empty(target.shape, dtype=np.uint64)
        np.copyto(proposals, np.moveaxis(forward, 0, axis), casting="safe")
        del forward
        np.left_shift(proposals, np.uint64(32), out=proposals)
        np.bitwise_or(proposals, np.moveaxis(backward, 0, axis), out=proposals)
        del backward
        stats.update(
            forward_tracks=forward_tracks,
            backward_tracks=backward_tracks,
            forward_cuts=forward_cuts,
            backward_cuts=backward_cuts,
        )
    del probabilities
    fragments, n_fragments = cc3d.connected_components(
        np.ascontiguousarray(proposals), connectivity=6, out_dtype=np.uint32, return_N=True
    )
    del proposals
    if not np.array_equal(fragments > 0, target):
        raise RuntimeError("fragment generation changed target support")
    stats.update(fragments=int(n_fragments), fallback_seed_components=int(fallback))
    return fragments, stats
