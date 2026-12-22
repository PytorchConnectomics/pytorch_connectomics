"""Greedy mean-affinity agglomeration of an existing segmentation.

Repeatedly merges the two touching segments whose shared boundary has the highest score,
recomputing the score of every boundary the merged segment inherits, until no boundary
reaches ``threshold``. Unlike single linkage (ABISS ``max`` merge with a large size
threshold), one strong edge on a small contact cannot join two segments whose boundary is
otherwise weak.

The score of the boundary between segments A and B, with affinity sum S over C edges, is

    S / (C + contact_prior * min(|A|, |B|) ** size_exponent)

``contact_prior = 0`` is the plain boundary mean. A positive prior adds that many pseudo-edges
of affinity 0, more for larger segments, so two large segments need a contact that is large
as well as strong: a bridge of a few high-affinity edges (or a small basin that straddles a
membrane, once absorbed by one side) no longer joins two neurites, while a small fragment
with a few strong edges still merges. ``size_exponent`` 1/3 scales the prior with the
segment's linear size.

``large_size`` guards the costly joins. A wrong union of two large segments fuses two neurites,
so when both sides have at least that many voxels each must be the other's best continuation:
no other neighbor of either side with ``rival_size`` voxels or more may score within ``margin``
of the pair. Smaller neighbors are not rivals, because a crumb with one bright face is no
alternative to a neurite. A refused pair is tried again only if its shared boundary changes.

Affinities are in the ABISS layout: channels x, y, z of a (C, Z, Y, X) array, each value
stored at the second voxel of its edge. Label 0 is background and is never merged.

    python -m connectomics.decoding.decoders.affinity_agglomeration \
        --seg seg.h5 --aff aff.h5 --output merged.h5 --threshold 0.4 [--contact-prior 1]
"""

from __future__ import annotations

import argparse
import heapq
import logging

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

__all__ = ["agglomerate_guarded", "agglomerate_mean_affinity"]

_LOG = logging.getLogger(__name__)


def agglomerate_mean_affinity(
    seg: np.ndarray,
    aff: np.ndarray,
    threshold: float,
    contact_prior: float = 0.0,
    size_exponent: float = 1.0 / 3.0,
    *,
    large_size: int | None = None,
    rival_size: int = 1000,
    margin: float = 0.06,
) -> np.ndarray:
    """Merge touching segments of ``seg`` (Z, Y, X) down to a boundary score.

    Args:
        seg: integer labels, 0 = background.
        aff: (3, Z, Y, X) affinities, channels x, y, z, stored at the second voxel of each edge.
        threshold: stop when the highest boundary score is below this.
        contact_prior: pseudo-edges of affinity 0 per ``min(|A|, |B|) ** size_exponent``
            voxels added to every boundary (0 = plain mean affinity).
        size_exponent: exponent of the smaller segment's voxel count in the prior.
        large_size: voxels at which a segment counts as large; two large segments join only
            under mutual competition (None = no guard).
        rival_size: smallest neighbor that can compete with a large pair.
        margin: score by which a large pair must beat every rival of either side.

    Returns:
        Labels with the dtype of ``seg``; a merged segment keeps one of its members' ids.
    """
    if aff.ndim != 4 or aff.shape[0] != 3 or aff.shape[1:] != seg.shape:
        raise ValueError(f"expected aff (3, *{seg.shape}), got {aff.shape}")
    if contact_prior < 0:
        raise ValueError(f"contact_prior must be >= 0, got {contact_prior}")
    if large_size is not None and (large_size < 1 or rival_size < 1 or not 0 <= margin <= 1):
        raise ValueError("Need positive large_size and rival_size, and margin in [0, 1]")
    ids, lab = np.unique(seg, return_inverse=True)
    lab = lab.reshape(seg.shape)
    n = len(ids)
    size = np.bincount(lab.ravel(), minlength=n).astype(np.float64).tolist()

    # Boundary graph: sum and count of the affinities between each pair of touching segments.
    us, vs, ws = [], [], []
    for channel, axis in ((0, 2), (1, 1), (2, 0)):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        u, v = lab[tuple(lo)], lab[tuple(hi)]
        d = (u != v) & (ids[u] != 0) & (ids[v] != 0)
        us.append(u[d])
        vs.append(v[d])
        ws.append(aff[channel][tuple(hi)][d])
    u, v = np.concatenate(us), np.concatenate(vs)
    w = np.concatenate(ws).astype(np.float64)
    key, inv = np.unique(np.minimum(u, v) * n + np.maximum(u, v), return_inverse=True)
    e_sum, e_cnt = np.bincount(inv, weights=w), np.bincount(inv)
    del u, v, w, us, vs, ws, inv

    if contact_prior > 0:

        def score(a: int, b: int, e: list[float]) -> float:
            return e[0] / (e[1] + contact_prior * min(size[a], size[b]) ** size_exponent)

    else:

        def score(a: int, b: int, e: list[float]) -> float:
            return e[0] / e[1]

    def contested(a: int, b: int, sc: float) -> bool:
        return any(
            k != other and size[k] >= rival_size and score(side, k, ek) > sc - margin
            for side, other in ((a, b), (b, a))
            for k, ek in nb[side].items()
        )

    # Max-heap of boundary scores. Every stored key is an upper bound of its boundary's current
    # score: a merge pushes the new score of each boundary whose sum and count changed, and a
    # growing segment only lowers the score of its other boundaries (the prior grows), which is
    # caught when the stale key is popped and re-pushed at its current value.
    nb: list[dict[int, list[float]]] = [{} for _ in range(n)]
    heap = []
    for a, b, s, c in zip((key // n).tolist(), (key % n).tolist(), e_sum.tolist(), e_cnt.tolist()):
        e = nb[a][b] = nb[b][a] = [s, c]
        sc = score(a, b, e)
        if sc >= threshold:
            heap.append((-sc, a, b))
    heapq.heapify(heap)
    kept, removed = [], []
    while heap:
        neg_sc, a, b = heapq.heappop(heap)
        e = nb[a].get(b)
        if e is None:
            continue  # one side was merged away after this entry was pushed
        sc = score(a, b, e)
        if sc < -neg_sc - 1e-12:
            if sc >= threshold:
                heapq.heappush(heap, (-sc, a, b))
            continue  # stale key: the boundary or a segment changed after it was pushed
        if large_size is not None and min(size[a], size[b]) >= large_size:
            if contested(a, b, sc):
                continue
            _LOG.info("Large join %d + %d (score %.4f)", ids[a], ids[b], sc)
        if len(nb[a]) < len(nb[b]):
            a, b = b, a
        kept.append(a)
        removed.append(b)
        size[a] += size[b]
        del nb[a][b]
        for k, ek in nb[b].items():
            if k == a:
                continue
            del nb[k][b]
            cur = nb[a].get(k)
            if cur is None:
                cur = nb[a][k] = nb[k][a] = [ek[0], ek[1]]
            else:
                cur[0] += ek[0]
                cur[1] += ek[1]
            sc = score(a, k, cur)
            if sc >= threshold:
                heapq.heappush(heap, (-sc, a, k))
        nb[b] = {}

    graph = sparse.coo_matrix((np.ones(len(kept)), (kept, removed)), shape=(n, n))
    n_comp, comp = connected_components(graph, directed=False)
    rep = np.zeros(n_comp, dtype=ids.dtype)
    rep[comp] = ids
    return rep[comp][lab]


def agglomerate_guarded(
    segmentation: np.ndarray,
    *,
    affinities: np.ndarray,
    threshold: float = 0.4,
    large_size: int = 10_000,
    rival_size: int = 1000,
    margin: float = 0.06,
) -> np.ndarray:
    """Pipeline step: mean-affinity agglomeration with the large-pair guard always on."""
    labels = np.asarray(segmentation)
    aff = np.asarray(affinities)
    if labels.ndim != 3 or labels.dtype.kind not in "iu" or not labels.size or labels.min() < 0:
        raise ValueError("Expected nonnegative integer ZYX segmentation")
    if aff.dtype.kind != "f" or not np.isfinite(aff).all() or aff.min() < 0 or aff.max() > 1:
        raise ValueError("Expected finite affinity probabilities in [0, 1]")
    return agglomerate_mean_affinity(
        labels, aff, threshold, large_size=large_size, rival_size=rival_size, margin=margin
    )


def main() -> None:
    import h5py

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--seg", required=True, help="segmentation h5 (Z, Y, X), first dataset")
    ap.add_argument("--aff", required=True, help="affinity h5 (C>=3, Z, Y, X), first dataset")
    ap.add_argument("--output", required=True, help="output h5, dataset 'main'")
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--contact-prior", type=float, default=0.0)
    ap.add_argument("--size-exponent", type=float, default=1.0 / 3.0)
    args = ap.parse_args()
    with h5py.File(args.seg, "r") as f:
        seg = f[list(f)[0]][...]
    with h5py.File(args.aff, "r") as f:
        aff = f[list(f)[0]][:3].astype(np.float32)
    out = agglomerate_mean_affinity(
        seg, aff, args.threshold, args.contact_prior, args.size_exponent
    )
    with h5py.File(args.output, "w") as f:
        f.create_dataset("main", data=out, compression="gzip")
    print(
        f"{len(np.unique(seg))} -> {len(np.unique(out))} labels (threshold {args.threshold}, prior {args.contact_prior})"
    )


if __name__ == "__main__":
    main()
