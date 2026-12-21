"""Physical contact graphs and explicitly constrained average-linkage merging.

Affinities are normalized source-indexed fields: channel ``axis`` at voxel
``p`` describes the edge ``(p, p + e_axis)``, in ZYX order. Background never
creates an edge. Constraints refer to original fragment IDs, not current roots.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral, Real

import numpy as np

__all__ = ["contacts", "agglomerate"]

Edge = tuple[int, int]
Weight = tuple[float, float]
_CONTACT_BLOCK_VOXELS = 1_048_576


def contacts(
    fragments: np.ndarray,
    affinities: np.ndarray,
    voxel_nm_zyx: Sequence[float],
) -> dict[Edge, Weight]:
    """Return ``(affinity * face area sum, face area sum)`` per touching pair.

    ``fragments`` is a uint32 ZYX array with compact positive IDs ``1..N``;
    zero is optional background. ``affinities`` is floating point CZYX with
    exactly three channels and finite values in ``[0, 1]``. Only internal
    positive-axis faces are counted, once each. Spacing and returned areas
    are in nm and nm². Empty arrays and arrays without contacts return ``{}``.
    """
    fragments = np.asarray(fragments)
    affinities = np.asarray(affinities)
    if fragments.ndim != 3 or fragments.dtype != np.uint32:
        raise ValueError("fragments must be a uint32 ZYX array")
    if affinities.shape != (3, *fragments.shape) or affinities.dtype.kind != "f":
        raise ValueError("affinities must be a floating point array of shape (3, Z, Y, X)")
    # Reductions avoid several full CZYX boolean temporaries on a large ROI.
    # NaN and infinities also fail these bounds; empty support has no values.
    if affinities.size and not (0 <= affinities.min() and affinities.max() <= 1):
        raise ValueError("affinities must be finite and normalized to [0, 1]")
    spacing = np.asarray(voxel_nm_zyx, dtype=np.float64)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("voxel_nm_zyx must contain three finite positive values")
    with np.errstate(over="ignore", under="ignore"):
        areas = np.array([np.prod(np.delete(spacing, axis)) for axis in range(3)])
    if not np.all(np.isfinite(areas)) or np.any(areas <= 0):
        raise ValueError("voxel_nm_zyx must produce finite positive face areas")
    maximum = int(fragments.max(initial=0))
    if maximum > fragments.size:
        raise ValueError("positive fragment IDs must be compact, from 1 through N")
    depth = max(1, _CONTACT_BLOCK_VOXELS // max(1, math.prod(fragments.shape[1:])))
    present: np.ndarray = np.zeros(maximum + 1, dtype=bool)
    for start in range(0, fragments.shape[0], depth):
        present[fragments[start : start + depth]] = True
    if not np.all(present[1:]):
        raise ValueError("positive fragment IDs must be compact, from 1 through N")

    graph: dict[Edge, Weight] = {}
    for axis in range(3):
        stop_z = fragments.shape[0] - int(axis == 0)
        for start in range(0, stop_z, depth):
            stop = min(start + depth, stop_z)
            low = [slice(start, stop), slice(None), slice(None)]
            high = list(low)
            if axis == 0:
                # Each source slab owns the edge into its positive Z halo.
                high[0] = slice(start + 1, stop + 1)
            else:
                low[axis], high[axis] = slice(None, -1), slice(1, None)
            source, destination = fragments[tuple(low)], fragments[tuple(high)]
            keep = source != destination
            keep &= source > 0
            keep &= destination > 0
            if not np.any(keep):
                continue
            a, b = source[keep].astype(np.uint64), destination[keep].astype(np.uint64)
            keys = np.minimum(a, b) << np.uint64(32) | np.maximum(a, b)
            unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
            affinity_sums = np.bincount(
                inverse, weights=affinities[axis][tuple(low)][keep].astype(np.float64)
            )
            area = float(areas[axis])
            for key, affinity_sum, count in zip(unique.tolist(), affinity_sums, counts):
                pair = (key >> 32, key & 0xFFFFFFFF)
                old_sum, old_area = graph.get(pair, (0.0, 0.0))
                graph[pair] = (
                    old_sum + float(affinity_sum) * area,
                    old_area + int(count) * area,
                )
            del a, b, keys, unique, inverse, counts, affinity_sums
    return dict(sorted(graph.items()))


def _fragment_id(value: object, n_fragments: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("fragment IDs must be integers in 1..n_fragments")
    result = int(value)
    if not 1 <= result <= n_fragments:
        raise ValueError("fragment IDs must be integers in 1..n_fragments")
    return result


def _pair(values: Sequence[int], n_fragments: int) -> Edge:
    if len(values) != 2:
        raise ValueError("an edge or constraint must contain exactly two fragment IDs")
    a, b = (_fragment_id(value, n_fragments) for value in values)
    return (min(a, b), max(a, b))


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def agglomerate(
    n_fragments: int,
    edges: Mapping[Edge, Weight],
    threshold: float,
    *,
    must_link: Iterable[Edge] = (),
    cannot_link: Iterable[Edge] = (),
) -> tuple[np.ndarray, dict]:
    """Merge by the largest current area-weighted contact mean, subject to constraints.

    IDs ``1..n_fragments`` all exist, including isolates without any contact.
    Edge values are ``(affinity_area_sum, area_nm2)``; their mean is in ``[0, 1]``
    and support must be strictly positive. Opposite orientations of the same
    edge are rejected instead of silently counting its support twice.

    The full must-link closure is applied before contact aggregation; these
    explicit constraints may join disconnected fragments. A cannot-link within
    that closure is contradictory and raises. Cannot-links propagate through
    every subsequent union, including constraints between nonadjacent fragments.

    Ties use the lexicographically smallest current root pair. Roots are the
    smallest original ID in each component. The uint32 LUT has length ``N+1``
    and preserves background zero; it does not renumber roots compactly. The
    audit records the normalized constraints and each accepted or vetoed merge.
    Inputs are not mutated. An empty graph retains all unconstrained isolates.
    """
    if (
        isinstance(n_fragments, bool)
        or not isinstance(n_fragments, Integral)
        or not 0 <= n_fragments <= np.iinfo(np.uint32).max
    ):
        raise ValueError("n_fragments must be a nonnegative integer fitting uint32")
    n_fragments = int(n_fragments)
    threshold = _finite_number(threshold, "threshold")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if not isinstance(edges, Mapping):
        raise ValueError("edges must map fragment pairs to (affinity_area_sum, area_nm2)")
    validated: dict[Edge, Weight] = {}
    for raw_pair, raw_weight in edges.items():
        pair = _pair(raw_pair, n_fragments)
        if pair[0] == pair[1]:
            raise ValueError("contact edges must connect distinct fragments")
        if pair in validated:
            raise ValueError("duplicate contact edge in opposite orientations")
        if len(raw_weight) != 2:
            raise ValueError("edge weight must contain affinity_area_sum and area_nm2")
        total = _finite_number(raw_weight[0], "affinity_area_sum")
        area = _finite_number(raw_weight[1], "area_nm2")
        if area <= 0 or not 0 <= total <= area:
            raise ValueError(
                "edge area must be positive and affinity_area_sum must be in [0, area]"
            )
        validated[pair] = (total, area)
    required = sorted({_pair(pair, n_fragments) for pair in must_link})
    forbidden = sorted({_pair(pair, n_fragments) for pair in cannot_link})

    parent = np.arange(n_fragments + 1, dtype=np.uint32)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[int(parent[node])]
            node = int(parent[node])
        return node

    forced_merges = []
    for first, second in required:
        a, b = sorted((find(first), find(second)))
        if a != b:
            parent[b] = a
            forced_merges.append([a, b])
    blocked: dict[int, set[int]] = {
        node: set() for node in range(1, n_fragments + 1) if find(node) == node
    }
    for first, second in forbidden:
        a, b = find(first), find(second)
        if a == b:
            raise ValueError(
                "contradictory constraints: cannot-link lies inside a must-link component"
            )
        blocked[a].add(b)
        blocked[b].add(a)

    # Aggregate only after applying the complete must-link closure. Sorted
    # input and neighbours make accumulation independent of mapping order.
    grouped: dict[Edge, list[Weight]] = {}
    for (first, second), weight in sorted(validated.items()):
        a, b = sorted((find(first), find(second)))
        if a != b:
            grouped.setdefault((a, b), []).append(weight)
    adjacency: dict[int, dict[int, Weight]] = {node: {} for node in blocked}
    revision = dict.fromkeys(blocked, 0)
    heap: list[tuple[float, int, int, int, int]] = []

    def push(a: int, b: int) -> None:
        a, b = min(a, b), max(a, b)
        total, area = adjacency[a][b]
        heapq.heappush(heap, (-total / area, a, b, revision[a], revision[b]))

    for (a, b), weights in sorted(grouped.items()):
        total = math.fsum(weight[0] for weight in weights)
        area = math.fsum(weight[1] for weight in weights)
        if not math.isfinite(total) or not math.isfinite(area):
            raise ValueError("aggregated edge weights must remain finite")
        adjacency[a][b] = adjacency[b][a] = (total, area)
        push(a, b)

    accepted = []
    vetoed = []
    while heap:
        negative_score, a, b, rev_a, rev_b = heapq.heappop(heap)
        if a not in adjacency or b not in adjacency or revision[a] != rev_a or revision[b] != rev_b:
            continue
        score = -negative_score
        if score < threshold:
            break
        total, area = adjacency[a][b]
        event = {"roots": [a, b], "mean_affinity": score, "area_nm2": area}
        if b in blocked[a]:
            vetoed.append(event)
            continue
        accepted.append(event)

        neighbours = sorted((adjacency[a].keys() | adjacency[b].keys()) - {a, b})
        merged = {}
        for neighbour in neighbours:
            one = adjacency[a].get(neighbour, (0.0, 0.0))
            two = adjacency[b].get(neighbour, (0.0, 0.0))
            weight = (math.fsum((one[0], two[0])), math.fsum((one[1], two[1])))
            if not all(math.isfinite(value) for value in weight):
                raise ValueError("aggregated edge weights must remain finite")
            merged[neighbour] = weight
            adjacency[neighbour].pop(a, None)
            adjacency[neighbour].pop(b, None)
            adjacency[neighbour][a] = weight
        adjacency[a] = merged
        del adjacency[b]
        parent[b] = a
        revision[a] += 1

        exclusions = (blocked[a] | blocked[b]) - {a, b}
        for other in exclusions:
            blocked[other].discard(a)
            blocked[other].discard(b)
            blocked[other].add(a)
        blocked[a] = exclusions
        del blocked[b]
        for neighbour in neighbours:
            push(a, neighbour)

    for node in range(1, n_fragments + 1):
        parent[node] = find(node)
    audit = {
        "n_fragments": n_fragments,
        "input_edges": len(validated),
        "threshold": threshold,
        "must_link": [list(pair) for pair in required],
        "cannot_link": [list(pair) for pair in forbidden],
        "must_link_merges": forced_merges,
        "affinity_merges": accepted,
        "vetoed_merges": vetoed,
        "n_components": len(adjacency),
    }
    return parent, audit
