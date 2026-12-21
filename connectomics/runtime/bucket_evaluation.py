"""Distributed overlap reduction for aligned ZYX truth and Precomputed labels."""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Callable, Sequence

import numpy as np

from ..chunked import ChunkRef, build_chunk_grid
from ..chunked.leases import LeasedStage, open_store
from ..metrics.overlap_reduction import (
    combine_rows,
    overlap_rows,
    overlap_scores,
    overlap_statistics,
)

_FANOUT = 4


def _scatter(store: Any, prefix: str, rows: np.ndarray, partitions: int) -> None:
    # Mix both halves of the uint64 block/local label before selecting radix digits.
    key = rows[:, 1] * np.uint64(0x9E3779B97F4A7C15) + rows[:, 2]
    key = (key ^ (key >> 32)) * np.uint64(0xBF58476D1CE4E5B9)
    digit = ((key ^ (key >> 32)) // partitions) % _FANOUT
    writes = [
        store.write(f"{prefix}/{i}", rows[digit == i].astype("<u8", copy=False).tobytes())
        for i in range(_FANOUT)
    ]
    for write in writes:
        write.result()


def reduce_overlaps(
    store: Any,
    count: int,
    voxels: int,
    read: Callable[[int], tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Exchange one radix digit per round so a root never gathers the entire table."""
    stage = LeasedStage(store, "overlap", count)

    def leaf(i: int, prefix: str) -> None:
        rows = overlap_rows(*read(i))
        if count == 1:
            store[prefix] = overlap_statistics(rows).astype("<f8").tobytes()
        else:
            _scatter(store, prefix, rows, 1)

    def shuffle(
        previous: LeasedStage, groups: int, partitions: int
    ) -> tuple[LeasedStage, int, int]:
        next_groups = math.ceil(groups / _FANOUT)
        next_partitions = partitions * _FANOUT
        stage = LeasedStage(store, f"shuffle-{next_partitions}", next_groups * next_partitions)

        def merge(i: int, prefix: str) -> None:
            group, shard = divmod(i, next_partitions)
            digit, old_shard = divmod(shard, partitions)
            start = group * _FANOUT
            reads = []
            for child in range(start, min(start + _FANOUT, groups)):
                key = previous.artifact(child * partitions + old_shard)
                reads.append(store.read(f"{key}/{digit}"))
            pieces = []
            for request in reads:
                result = request.result()
                if result.state != "value":
                    raise RuntimeError("Missing committed overlap partition.")
                pieces.append(np.frombuffer(result.value, "<u8").reshape(-1, 4))
            rows = combine_rows(np.concatenate(pieces))
            if next_groups == 1:
                store[prefix] = overlap_statistics(rows).astype("<f8").tobytes()
            else:
                _scatter(store, prefix, rows, next_partitions)

        stage.run(merge)
        return stage, next_groups, next_partitions

    def sum_stage(previous: LeasedStage) -> LeasedStage:
        stage = LeasedStage(store, f"sum-{previous.count}", math.ceil(previous.count / 64))

        def total(i: int, prefix: str) -> None:
            stats: np.ndarray = np.zeros(8, dtype="<f8")
            for child in range(i * 64, min((i + 1) * 64, previous.count)):
                stats += np.frombuffer(store[previous.artifact(child)], "<f8")
            store[prefix] = stats.tobytes()

        stage.run(total)
        return stage

    stage.run(leaf)
    groups, partitions = count, 1
    while groups > 1:
        stage, groups, partitions = shuffle(stage, groups, partitions)
    while stage.count > 1:
        stage = sum_stage(stage)

    scores = overlap_scores(np.frombuffer(store[stage.artifact(0)], "<f8"), voxels)
    store["scores.json"] = json.dumps(scores, sort_keys=True).encode()
    return scores


def evaluate_bucket_cc(
    uri: str, chunks: Sequence[ChunkRef], truth: Any, truth_path: str, revision: str
) -> dict[str, float]:
    import tensorstore as ts

    prediction = ts.open(
        {"driver": "neuroglancer_precomputed", "kvstore": uri.rstrip("/") + "/segmentation/"},
        open=True,
        read=True,
    ).result()
    shape = chunks[-1].stop
    if (
        tuple(prediction.shape) != (*reversed(shape), 1)
        or tuple(truth.transformed_spatial_shape) != shape
        or truth.channel_count != 1
    ):
        raise ValueError(
            "Bucket evaluation requires one aligned truth channel matching the segmentation."
        )
    store = open_store(
        uri.rstrip("/") + "/evaluation",
        {"layout": 1, "truth": truth_path, "revision": revision, "grid": chunks[0].shape},
    )

    def read(i: int) -> tuple[np.ndarray, np.ndarray]:
        block = chunks[i]
        labels = truth.read_patch(
            block.start, block.shape, outer_pad_mode="constant", outer_pad_value=0
        )[0]
        seg = prediction[(*reversed(block.slices), 0)].read().result().T
        return seg, labels

    return reduce_overlaps(store, len(chunks), math.prod(shape), read)


def evaluate_bucket_labels(context: Any, truth_path: str) -> None:
    import tensorstore as ts

    from ..inference.lazy_readers import _build_accessor

    options = context.cfg.inference.chunking
    root = ts.KvStore.open(options.store_uri.rstrip("/") + "/").result()
    manifest = json.loads(root["run.json"])
    chunks = build_chunk_grid(manifest["final_shape"], manifest["chunk_shape"])
    with _build_accessor(context.cfg, truth_path, kind="label", mode="test") as truth:
        scores = evaluate_bucket_cc(
            options.store_uri, chunks, truth, truth_path, options.source_revision
        )
    logging.getLogger(__name__).info("Bucket evaluation %s", scores)
    for name, keys in (
        ("adapted_rand", ("adapted_rand_error", "adapted_rand_precision", "adapted_rand_recall")),
        ("voi", ("voi_split", "voi_merge")),
    ):
        metric = context.metric(name)
        if metric is not None and context.metric_requested(name):
            metric.update_scores(*(scores[key] for key in keys))
