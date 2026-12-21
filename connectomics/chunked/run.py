"""Blockwise execution: shard selection, per-block done markers, serial/process executors.

One resume rule for every chunked workflow: a block is done when its marker file
exists. Markers are written atomically, one file per block, so any number of
processes (pool workers, DDP ranks, Slurm array tasks) can run against the same
output without coordinating.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from .chunk_grid import ChunkRef

__all__ = [
    "BlockRunConfigMismatch",
    "BlockRunSummary",
    "DoneMarkers",
    "run_blockwise",
    "select_shard",
]

_CONFIG_FILE = "_run.json"


class BlockRunConfigMismatch(ValueError):
    """Raised when existing done markers were written under a different run config."""


@dataclass(frozen=True)
class BlockRunSummary:
    total: int  # blocks in the grid
    selected: int  # blocks owned by this shard
    skipped: int  # selected blocks already marked done
    processed: int  # selected blocks processed in this call


def select_shard(
    chunks: Sequence[ChunkRef], shard_id: int = 0, num_shards: int = 1
) -> Iterator[tuple[int, ChunkRef]]:
    """Return ``(grid_index, chunk)`` for the chunks owned by ``shard_id``.

    Ownership is ``grid_index % num_shards``, so shards partition the grid and the same
    rule serves DDP ranks and Slurm array tasks.
    """
    shard_id, num_shards = int(shard_id), int(num_shards)
    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}.")
    if not 0 <= shard_id < num_shards:
        raise ValueError(f"shard_id={shard_id} out of range for num_shards={num_shards}.")
    return ((idx, chunks[idx]) for idx in range(shard_id, len(chunks), num_shards))


class DoneMarkers:
    """Per-block completion markers under one directory.

    ``config`` records what the markers are valid for (chunk shape, dtype, ...). A
    directory written under a different config raises instead of silently resuming.
    """

    def __init__(
        self, directory: str | Path, config: Mapping[str, Any], *, overwrite: bool = False
    ):
        self.directory = Path(directory)
        if overwrite and self.directory.exists():
            shutil.rmtree(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)

        # Normalise through JSON so tuples and lists compare equal after a round trip.
        config = json.loads(json.dumps(dict(config), default=str))
        config_path = self.directory / _CONFIG_FILE
        if config_path.exists():
            existing = json.loads(config_path.read_text())
            if existing != config:
                diffs = [
                    f"{key}: existing={existing.get(key)!r} requested={config.get(key)!r}"
                    for key in sorted(set(existing) | set(config))
                    if existing.get(key) != config.get(key)
                ]
                raise BlockRunConfigMismatch(
                    f"Done markers at {self.directory} were written under a different "
                    f"config ({'; '.join(diffs)}). Re-run with overwrite=True or restore "
                    "the original config."
                )
        else:
            # Concurrent first writers all write identical content; replace is atomic.
            self._atomic_write(config_path, json.dumps(config, indent=2))

    def _path(self, chunk: ChunkRef) -> Path:
        return self.directory / f"{chunk.key}.done"

    def is_done(self, chunk: ChunkRef) -> bool:
        return self._path(chunk).exists()

    def mark(self, chunk: ChunkRef) -> None:
        self._atomic_write(self._path(chunk), "")

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        tmp.write_text(text)
        os.replace(tmp, path)


def run_blockwise(
    chunks: Sequence[ChunkRef],
    process: Callable[[ChunkRef], Any],
    markers: DoneMarkers,
    *,
    shard: tuple[int, int] = (0, 1),
    parallel: int = 0,
    on_done: Callable[[ChunkRef], None] | None = None,
) -> BlockRunSummary:
    """Run ``process`` on every not-yet-done chunk owned by ``shard``.

    ``process`` reads and writes its own block; it must be idempotent, because a block
    whose process crashed before its marker was written runs again on resume. A marker
    is written only after ``process`` returns. With ``parallel > 0`` blocks run in a
    spawn-context process pool and ``process`` must be picklable. The first failure
    raises; blocks already marked stay marked.
    """
    selected = select_shard(chunks, *shard)
    pending = (chunk for _, chunk in selected if not markers.is_done(chunk))
    processed = 0

    def finish(chunk: ChunkRef) -> None:
        nonlocal processed
        markers.mark(chunk)
        processed += 1
        if on_done is not None:
            on_done(chunk)

    if parallel <= 0:
        for chunk in pending:
            process(chunk)
            finish(chunk)
    else:
        with ProcessPoolExecutor(max_workers=parallel, mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(process, c): c for c in islice(pending, 2 * parallel)}
            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    chunk = futures.pop(future)
                    try:
                        future.result()
                    except Exception as exc:
                        for outstanding in futures:
                            outstanding.cancel()
                        raise RuntimeError(f"Block {chunk.key} failed: {exc}") from exc
                    finish(chunk)
                for chunk in islice(pending, len(completed)):
                    futures[pool.submit(process, chunk)] = chunk

    count = len(range(int(shard[0]), len(chunks), int(shard[1])))
    return BlockRunSummary(
        total=len(chunks),
        selected=count,
        skipped=count - processed,
        processed=processed,
    )
