"""SNEMI3D XY E1 decoding with three ABISS executables and the two-pass R6 rule."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .abiss_runner import _ABISS_TAG, _run_abiss_ws


def _compact(seg: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Apply ABISS child-to-parent remaps and number nonzero regions by size."""
    parents = dict(pairs.tolist())
    ids, inverse, sizes = np.unique(seg, return_inverse=True, return_counts=True)
    for i, label in enumerate(ids.tolist()):
        seen: set[int] = set()
        while label in parents:
            if label in seen:
                raise ValueError("Cycle in ABISS remap.data")
            seen.add(label)
            label = parents[label]
        ids[i] = label
    roots, index = np.unique(ids, return_inverse=True)
    counts = np.bincount(index, weights=sizes)
    order = np.argsort(-counts, kind="stable")
    order = order[roots[order] != 0]
    rank: np.ndarray = np.zeros(len(roots), dtype=np.uint32)
    rank[order] = np.arange(1, len(order) + 1)
    return rank[index][inverse].reshape(seg.shape)


def _agglomerate(affinities: np.ndarray, build: Path, work: Path) -> np.ndarray:
    """Run ws, then construct the region graph with acme before mean agglomeration."""
    ws = _run_abiss_ws(
        affinities,
        build / "ws",
        ws_high_threshold=0.965,
        ws_low_threshold=0.001,
        ws_size_threshold=100,
        ws_dust_threshold=50,
        boundary_flags=[1] * 6,
        offset=1 << 56,
        edge_storage="destination",
        workdir=work / "ws",
    )
    assert isinstance(ws, np.ndarray)
    graph = work / "acme"
    graph.mkdir()
    (graph / "aff.raw").symlink_to(work / "ws" / "aff.raw")
    # The CZYX affinity file and ZYX segments share a one-voxel zero halo.
    np.pad(ws, 1).tofile(graph / "seg.raw")
    dims = " ".join(str(n + 2) for n in reversed(ws.shape))
    offset = 1 << 27
    (graph / "param.txt").write_text(f"-1 -1 -1\n{dims}\n{offset}\n")
    (graph / "chunk_offset.txt").write_text(str(offset))
    (graph / "chunkmap.data").touch()
    (graph / "remap").mkdir()
    (graph / "chunked_rg").mkdir()
    subprocess.run([build / "acme", "param.txt", _ABISS_TAG], cwd=graph, check=True)

    agg = work / "agg"
    agg.mkdir()
    (graph / f"edges_{_ABISS_TAG}.data").rename(agg / "input_rg.data")
    with (agg / "frozen.data").open("wb") as frozen:
        for i in range(6):
            frozen.write((graph / f"boundary_{i}_{_ABISS_TAG}.data").read_bytes())
    for name in ("ns.data", "ongoing_seg_size.data"):
        if not (graph / name).is_file():
            raise RuntimeError("ABISS acme must be built with -DEXTRACT_SIZE=ON")
        (graph / name).rename(agg / name)
    for name in ("ongoing_semantic_labels.data", "ongoing_nuclei_labels.data"):
        (agg / name).touch()
    subprocess.run(
        [build / "agg", "0.2", "input_rg.data", "frozen.data", "ns.data"], cwd=agg, check=True
    )
    return _compact(ws, np.fromfile(agg / "remap.data", dtype=np.uint64).reshape(-1, 2))


def _contacts(seg: np.ndarray, affinities: np.ndarray) -> dict[int, list[tuple[int, float, float]]]:
    """Group destination-stored X, Y, Z edges in stable order for float32 reductions."""
    stride = int(seg.max()) + 1
    keys, values = [], []
    for channel, axis in enumerate((2, 1, 0)):
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        a, b = seg[tuple(left)], seg[tuple(right)]
        boundary = (a != b) & (a > 0) & (b > 0)
        u, v = a[boundary].astype(np.uint64), b[boundary].astype(np.uint64)
        keys.append(np.minimum(u, v) * stride + np.maximum(u, v))
        values.append(affinities[channel][tuple(right)][boundary])
    pairs = np.concatenate(keys)
    order = np.argsort(pairs, kind="stable")
    weights = np.concatenate(values)[order]
    unique, starts, counts = np.unique(pairs[order], return_index=True, return_counts=True)
    edges = defaultdict(list)
    for pair, start, count in zip(unique, starts, counts):
        if count < 10:
            continue
        u, v = divmod(int(pair), stride)
        contact = weights[start : start + count]
        flux = float(contact[contact >= 0.5].sum())
        mean = float(contact.mean())
        edges[u].append((v, flux, mean))
        edges[v].append((u, flux, mean))
    return edges


def _reconnect(seg: np.ndarray, affinities: np.ndarray) -> np.ndarray:
    """R6. Rebuild the graph after simultaneous merges so two-hop joins are possible."""
    for _ in range(2):
        size = np.bincount(seg.ravel())
        border: np.ndarray = np.zeros(len(size), dtype=bool)
        for axis in range(3):
            border[seg.take([0, -1], axis=axis)] = True
        edges = _contacts(seg, affinities)
        remap: np.ndarray = np.arange(len(size), dtype=np.uint32)
        for child in np.flatnonzero(~border & (size >= 200) & (size <= 200_000)).tolist():
            if child == 0 or child not in edges:
                continue
            # Rank all contacts before checking the best neighbor's eligibility.
            # First try the sum above 0.5, then the mean over the entire contact.
            for column, minimum, dominance in ((1, 5.0, 2.0), (2, 0.08, 1.5)):
                ranked = sorted(edges[child], key=lambda edge: -edge[column])
                parent = ranked[0][0]
                second = ranked[1][column] if len(ranked) > 1 else 0.0
                if (
                    ranked[0][column] >= max(minimum, dominance * second)
                    and border[parent]
                    and size[parent] >= max(50_000, 3 * size[child])
                ):
                    remap[child] = parent
                    break
        if np.array_equal(remap, np.arange(len(size))):
            break
        seg = remap[seg]
    return seg


def reconnect_snemi(segmentation: np.ndarray, *, affinities: np.ndarray) -> np.ndarray:
    """Apply SNEMI R6 to a ZYX decode and destination-indexed XYZ edge probabilities."""
    labels = np.asarray(segmentation)
    if labels.ndim != 3 or labels.dtype.kind not in "iu" or not labels.size or labels.min() < 0:
        raise ValueError("Expected nonnegative integer ZYX segmentation")
    aff = np.asarray(affinities)
    if aff.shape != (3, *labels.shape) or aff.dtype.kind not in "fiu":
        raise ValueError("Expected three XYZ affinity channels on the segmentation grid")
    if not np.isfinite(aff).all() or aff.min() < 0 or aff.max() > 1:
        raise ValueError("Expected finite affinity probabilities in [0, 1]")

    # ABISS IDs can be sparse uint64. Reserve dense index zero for background,
    # even when every voxel in this crop belongs to a segment.
    ids, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    dense = inverse.reshape(labels.shape).astype(np.uint32)
    if ids[0] != 0:
        ids = np.insert(ids, 0, 0)
        dense += 1
    corrected = _reconnect(dense, np.asarray(aff, dtype=np.float32))
    if corrected is dense:
        return labels.copy()
    before = dense.ravel()[first]
    after = corrected.ravel()[first]
    logger = logging.getLogger(__name__)
    for child, parent in zip(before[before != after], after[before != after]):
        logger.info("SNEMI R6 joined segment %d to %d", ids[child], ids[parent])
    return ids[corrected]


def decode_snemi(
    affinities: np.ndarray, abiss_build: Path, scratch: Path | None = None
) -> np.ndarray:
    """Decode the three nearest-neighbor channels and return uint32 labels in ZYX."""
    if affinities.ndim != 4 or affinities.shape[0] < 3:
        raise ValueError("Expected CZYX affinities starting with X1, Y1, Z1")
    aff = np.ascontiguousarray(affinities[:3], dtype=np.float32)
    if not np.isfinite(aff).all() or aff.min() < 0 or aff.max() > 1:
        raise ValueError("Expected finite affinity probabilities in [0, 1]")
    if aff[0, :, :, 0].any() or aff[1, :, 0, :].any() or aff[2, 0, :, :].any():
        raise ValueError("Expected zero affinity at missing DeepEM endpoints")
    with tempfile.TemporaryDirectory(dir=scratch) as td:
        seg = _agglomerate(aff, abiss_build.resolve(), Path(td).resolve())
    print(f"ABISS produced {seg.max()} segments", flush=True)
    return _reconnect(seg, aff)
