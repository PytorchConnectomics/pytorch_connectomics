"""Unit tests for connectomics.chunked.ChunkedProcessor.

Cover the parent class's plumbing in isolation: chunk-grid drive, async
writer, done-marker resume. The kimimaro subclass is tested separately in
tests/unit/test_chunked_skeleton.py.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from connectomics.chunked import (
    BlockRunConfigMismatch,
    ChunkedProcessor,
    ChunkedProcessorConfig,
    DoneMarkers,
    build_chunk_grid,
    run_blockwise,
    select_shard,
)


def test_ten_million_block_grid_has_direct_shard_access(monkeypatch):
    grid = build_chunk_grid((1000, 1000, 1000), (1, 10, 10))
    assert len(grid) == 10_000_000
    assert grid[-1].start == (999, 990, 990)
    assert list(grid[-2:]) == [grid[-2], grid[-1]]
    with pytest.raises(IndexError):
        grid[len(grid)]
    calls = []
    get = type(grid).__getitem__

    def traced(self, i):
        calls.append(i)
        return get(self, i)

    monkeypatch.setattr(type(grid), "__getitem__", traced)
    assert [i for i, _ in select_shard(grid, 7, 5_000_000)] == [7, 5_000_007]
    assert calls == [7, 5_000_007]


def test_serial_executor_does_not_scan_future_markers(tmp_path, monkeypatch):
    markers = DoneMarkers(tmp_path, {})
    grid = build_chunk_grid((1, 1, 10), (1, 1, 1))
    checked = []
    monkeypatch.setattr(markers, "is_done", lambda c: checked.append(c) or False)

    def process(chunk):
        assert checked[-1] == chunk

    assert run_blockwise(grid, process, markers).processed == 10


def test_parallel_queue_is_bounded_by_workers(tmp_path, monkeypatch):
    from concurrent.futures import Future

    from connectomics.chunked import run

    markers = DoneMarkers(tmp_path, {})
    grid = build_chunk_grid((1, 1, 17), (1, 1, 1))
    outstanding = set()

    class Pool:
        def __init__(self, *, max_workers, mp_context):
            self.capacity = 2 * max_workers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, process, chunk):
            outstanding.add(chunk)
            assert len(outstanding) <= self.capacity
            future = Future()
            future.set_result(process(chunk))
            return future

    monkeypatch.setattr(run, "ProcessPoolExecutor", Pool)
    summary = run_blockwise(grid, lambda c: c.key, markers, parallel=2, on_done=outstanding.remove)
    assert summary.processed == len(grid) and not outstanding


class _DoubleProcessor(ChunkedProcessor):
    """Toy subclass: output = input * 2 (cast to uint16)."""

    def process_chunk(self, chunk_data: np.ndarray, chunk) -> np.ndarray:
        return (chunk_data.astype(np.int32) * 2).astype(np.uint16)


def _write_seg(path, shape, seed=0):
    rng = np.random.default_rng(seed)
    vol = rng.integers(0, 100, size=shape, dtype=np.uint32)
    with h5py.File(path, "w") as f:
        f.create_dataset("main", data=vol, chunks=tuple(min(s, 16) for s in shape))
    return vol


def test_double_processor_parallel_writes_correct_volume(tmp_path):
    in_path = tmp_path / "in.h5"
    out_path = tmp_path / "out.h5"
    shape = (32, 32, 32)
    vol = _write_seg(in_path, shape, seed=1)

    cfg = ChunkedProcessorConfig(
        input_path=str(in_path),
        output_path=str(out_path),
        chunk_shape=(16, 16, 16),
        parallel=2,
        output_dtype="uint16",
    )
    proc = _DoubleProcessor(cfg)
    proc.run()

    with h5py.File(out_path, "r") as f:
        out = f["main"][...]
    np.testing.assert_array_equal(out, (vol.astype(np.int32) * 2).astype(np.uint16))

    # Every chunk has a done marker.
    markers = out_path.with_suffix(out_path.suffix + ".chunks.done")
    grid = build_chunk_grid(shape, (16, 16, 16))
    assert {p.stem for p in markers.glob("*.done")} == {c.key for c in grid}


def test_resume_skips_completed_chunks(tmp_path):
    in_path = tmp_path / "in.h5"
    out_path = tmp_path / "out.h5"
    shape = (24, 24, 24)
    vol = _write_seg(in_path, shape, seed=2)
    chunk_shape = (12, 12, 12)
    cfg = ChunkedProcessorConfig(
        input_path=str(in_path),
        output_path=str(out_path),
        chunk_shape=chunk_shape,
        parallel=1,
        output_dtype="uint16",
    )

    # First run completes everything.
    _DoubleProcessor(cfg).run()
    with h5py.File(out_path, "r") as f:
        f["main"][...]

    # Hand-pollute one chunk on disk to make sure a resume call does NOT
    # overwrite already-completed chunks.
    grid = build_chunk_grid(shape, chunk_shape)
    target = grid[0]
    with h5py.File(out_path, "a") as f:
        f["main"][target.slices] = np.zeros(target.shape, dtype=np.uint16)

    # Re-run with the same config (overwrite=False). The markers say all chunks
    # are done, so nothing should re-process and the pollution stays.
    _DoubleProcessor(cfg).run()
    with h5py.File(out_path, "r") as f:
        out_second = f["main"][...]
    assert np.all(out_second[target.slices] == 0), "Resume re-wrote a completed chunk."

    # Sanity: the non-polluted chunks still match the original double-output.
    for c in grid[1:]:
        np.testing.assert_array_equal(
            out_second[c.slices], (vol[c.slices].astype(np.int32) * 2).astype(np.uint16)
        )


def test_overwrite_resets_markers_and_recomputes(tmp_path):
    in_path = tmp_path / "in.h5"
    out_path = tmp_path / "out.h5"
    shape = (16, 16, 16)
    vol = _write_seg(in_path, shape, seed=3)

    cfg = ChunkedProcessorConfig(
        input_path=str(in_path),
        output_path=str(out_path),
        chunk_shape=(8, 8, 8),
        parallel=1,
        output_dtype="uint16",
    )
    _DoubleProcessor(cfg).run()

    # Mutate input, run with overwrite=True; output should reflect new input.
    vol2 = vol + 1
    with h5py.File(in_path, "w") as f:
        f.create_dataset("main", data=vol2, chunks=(8, 8, 8))
    cfg.overwrite = True
    _DoubleProcessor(cfg).run()
    with h5py.File(out_path, "r") as f:
        out = f["main"][...]
    np.testing.assert_array_equal(out, (vol2.astype(np.int32) * 2).astype(np.uint16))


def test_zarr_subkey_output_round_trips(tmp_path):
    """The `.zarr/<sub>` allocation branch had no coverage and silently rotted:
    zarr 3 deprecated Group.create_dataset, so only the h5 path was exercised."""
    zarr = pytest.importorskip("zarr")
    in_path = tmp_path / "in.h5"
    shape = (16, 16, 16)
    vol = _write_seg(in_path, shape, seed=4)

    cfg = ChunkedProcessorConfig(
        input_path=str(in_path),
        output_path=str(tmp_path / "out.zarr" / "seg"),
        chunk_shape=(8, 8, 8),
        parallel=1,
        output_dtype="uint16",
        overwrite=True,
    )
    _DoubleProcessor(cfg).run()

    out = np.asarray(zarr.open_group(str(tmp_path / "out.zarr"), mode="r")["seg"])
    np.testing.assert_array_equal(out, (vol.astype(np.int32) * 2).astype(np.uint16))


_RUN_CFG = {"chunk_shape": [16, 16, 16], "overlap": 0, "output_dtype": "uint16"}


def test_done_marker_config_mismatch_raises(tmp_path):
    grid = build_chunk_grid((32, 32, 32), (16, 16, 16))
    DoneMarkers(tmp_path / "m", _RUN_CFG).mark(grid[0])

    # Same config (tuple vs list is not a difference) resumes.
    assert DoneMarkers(tmp_path / "m", {**_RUN_CFG, "chunk_shape": (16, 16, 16)}).is_done(grid[0])
    with pytest.raises(BlockRunConfigMismatch, match="chunk_shape"):
        DoneMarkers(tmp_path / "m", {**_RUN_CFG, "chunk_shape": [8, 8, 8]})
    # overwrite discards the old markers instead of raising.
    fresh = DoneMarkers(tmp_path / "m", {**_RUN_CFG, "chunk_shape": [8, 8, 8]}, overwrite=True)
    assert not fresh.is_done(grid[0])


def test_shards_partition_the_grid():
    grid = build_chunk_grid((32, 32, 48), (16, 16, 16))
    owned = [[c.key for _, c in select_shard(grid, i, 5)] for i in range(5)]
    assert sorted(k for shard in owned for k in shard) == sorted(c.key for c in grid)
    assert [idx for idx, _ in select_shard(grid, 2, 5)] == list(range(2, len(grid), 5))
    with pytest.raises(ValueError):
        select_shard(grid, 5, 5)


def test_run_blockwise_resumes_only_unfinished_blocks_across_shards(tmp_path):
    """A failed block leaves no marker; a re-run processes it and nothing else."""
    grid = build_chunk_grid((32, 32, 32), (16, 16, 16))
    seen: list[str] = []
    bad = grid[3].key

    def process(chunk, *, fail):
        if fail and chunk.key == bad:
            raise RuntimeError("boom")
        seen.append(chunk.key)

    markers = DoneMarkers(tmp_path / "m", _RUN_CFG)
    with pytest.raises(RuntimeError, match="boom"):
        run_blockwise(grid, lambda c: process(c, fail=True), markers)
    assert seen == [c.key for c in grid[:3]]  # serial order up to the failure
    assert not markers.is_done(grid[3])

    # Two shards finish the rest; together they process each remaining block once.
    seen.clear()
    summaries = [
        run_blockwise(grid, lambda c: process(c, fail=False), markers, shard=(i, 2))
        for i in range(2)
    ]
    assert sorted(seen) == sorted(c.key for c in grid[3:])
    assert sum(s.processed for s in summaries) == len(grid) - 3
    assert sum(s.skipped for s in summaries) == 3
    assert sum(s.selected for s in summaries) == len(grid)

    seen.clear()
    assert run_blockwise(grid, lambda c: process(c, fail=False), markers).processed == 0
    assert seen == []
