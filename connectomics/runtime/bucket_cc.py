"""Leased affinity CC stages. One octree node joins only its internal split planes."""

from __future__ import annotations

import io
import json
from collections import deque
from functools import lru_cache
from itertools import product
from typing import Any, Callable, Sequence

import numpy as np

from ..chunked import ChunkRef, build_chunk_grid
from ..chunked.leases import LeasedStage, open_store
from ..decoding.affinity_stitch import globalize, union_face_pairs
from ..decoding.seam_parents import remap_pages, seam_components, spill_if_needed
from ..utils.union_find import UnionFind


def _pack(**arrays: Any) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def _ordinal(index: Sequence[int], shape: Sequence[int]) -> int:
    z, y, x = index
    return (z * shape[1] + y) * shape[2] + x


def _planes(group: ChunkRef, half: int):
    """Yield each leaf adjacency cut by this node's three midplanes once."""
    for axis in range(3):
        cut = group.start[axis] + half
        if cut >= group.stop[axis]:
            continue
        spans = [range(a, b) for a, b in zip(group.start, group.stop)]
        spans[axis] = range(cut - 1, cut)
        for left in product(*spans):
            right = list(left)
            right[axis] += 1
            yield axis, left, tuple(right)


def _publish_block(store: Any, chunk: ChunkRef, labels: np.ndarray, tile: Sequence[int]) -> None:
    from cloudvolume.chunks import encode_compressed_segmentation

    pending: deque[Any] = deque()
    for block in build_chunk_grid(chunk.shape, tuple(reversed(tile))):
        bounds = [
            f"{origin + start}-{origin + stop}"
            for origin, start, stop in zip(chunk.start, block.start, block.stop)
        ]
        key = "segmentation/0/" + "_".join(reversed(bounds))
        data = encode_compressed_segmentation(labels[block.slices].T[..., None], (8, 8, 8))
        # All retries read the same committed ancestors, so bytes are deterministic.
        pending.append(store.write(key, data))
        if len(pending) >= 8:
            pending.popleft().result()
    for write in pending:
        write.result()


def run_bucket_cc(
    uri: str,
    manifest: dict[str, Any],
    chunks: Sequence[ChunkRef],
    decode: Callable[[ChunkRef], tuple[np.ndarray, dict[str, np.ndarray]]],
    resolution: Sequence[int],
    tile: Sequence[int],
) -> str:
    """Compute, reduce, and publish a single-channel uint64 Precomputed layer."""
    if len(chunks) > 1 << 32:
        raise ValueError("Bucket CC reserves 32 bits for the block ordinal.")
    shape = tuple(v + 1 for v in chunks[-1].index)
    info = {
        "type": "segmentation",
        "data_type": "uint64",
        "num_channels": 1,
        "scales": [
            {
                "key": "0",
                "encoding": "compressed_segmentation",
                "compressed_segmentation_block_size": [8, 8, 8],
                "size": list(reversed(chunks[-1].stop)),
                "voxel_offset": [0, 0, 0],
                "resolution": list(resolution),
                "chunk_sizes": [list(tile)],
            }
        ],
    }
    store = open_store(uri, {**manifest, "layout": 2, "info": info})
    output = uri.rstrip("/") + "/segmentation"
    if store.read("segmentation/info").result().state == "value":
        return output

    leaves = LeasedStage(store, "decode", len(chunks))

    def predict(i: int, prefix: str) -> None:
        labels, faces = decode(chunks[i])
        core = store.write(prefix + "/core", _pack(labels=labels))
        store[prefix + "/faces"] = _pack(**faces)
        core.result()

    leaves.run(predict)
    levels: list[tuple[tuple[int, ...], LeasedStage]] = []

    @lru_cache(maxsize=128)
    def page_ends(prefix: str) -> np.ndarray:
        return np.frombuffer(store[prefix + "/ends"], dtype="<u8")

    @lru_cache(maxsize=64)
    def mapping(prefix: str) -> tuple[np.ndarray, np.ndarray]:
        with np.load(io.BytesIO(store[prefix])) as data:
            return data["src"], data["dst"]

    def resolve(i: int, values: np.ndarray) -> np.ndarray:
        # Only the labels in a face or a block traverse its ancestor chain.
        unique, inverse = np.unique(values, return_inverse=True)
        ids = globalize(unique, i << 32)
        for depth, (counts, stage) in enumerate(levels, 1):
            node = tuple(v >> depth for v in chunks[i].index)
            prefix = stage.artifact(_ordinal(node, counts))
            ends = page_ends(prefix)
            pages = np.asarray(np.searchsorted(ends, ids))
            for page in np.unique(pages[ids != 0]):
                if page == len(ends):
                    continue
                src, dst = mapping(f"{prefix}/{page}")
                selected = np.flatnonzero(pages == page)
                pos = np.asarray(np.searchsorted(src, ids[selected]))
                hit = src[pos] == ids[selected]
                ids[selected[hit]] = dst[pos[hit]]
        return ids[inverse].reshape(values.shape)

    def merge(number: int, prefix: str) -> None:
        with seam_components() as uf:
            join_planes(number, uf)
            ends = []
            for page, (keys, targets) in enumerate(remap_pages(uf)):
                store[f"{prefix}/{page}"] = _pack(src=keys, dst=targets)
                ends.append(keys[-1])
            store[prefix + "/ends"] = np.asarray(ends, dtype="<u8").tobytes()

    def join_planes(number: int, uf: UnionFind) -> None:
        for axis, left, right in _planes(groups[number], side // 2):
            a, b = _ordinal(left, shape), _ordinal(right, shape)
            left_faces = store.read(leaves.artifact(a) + "/faces")
            right_faces = store.read(leaves.artifact(b) + "/faces")
            with np.load(io.BytesIO(left_faces.result().value)) as data:
                src = resolve(a, data[f"face_pos_{axis}"])
                seam = data[f"seam_pos_{axis}"]
            with np.load(io.BytesIO(right_faces.result().value)) as data:
                dst = resolve(b, data[f"face_neg_{axis}"])
            union_face_pairs(uf, src, dst, seam, min_contact=1)
            spill_if_needed(uf)

    for depth in range(1, (max(shape) - 1).bit_length() + 1):
        side = 1 << depth
        groups = build_chunk_grid(shape, (side,) * 3)
        stage = LeasedStage(store, f"merge-{depth}", len(groups), width=1)
        stage.run(merge)
        levels.append((tuple(v + 1 for v in groups[-1].index), stage))

    def publish(i: int, prefix: str) -> None:
        with np.load(io.BytesIO(store[leaves.artifact(i) + "/core"])) as data:
            labels = resolve(i, data["labels"])
        _publish_block(store, chunks[i], labels, tile)

    LeasedStage(store, "publish", len(chunks)).run(publish)
    store["segmentation/info"] = json.dumps(info).encode()
    return output
