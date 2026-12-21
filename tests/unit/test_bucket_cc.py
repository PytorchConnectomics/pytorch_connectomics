"""Local emulation of the object-store path. No cloud account or network required."""

from __future__ import annotations

import json
import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from connectomics.chunked import BlockRunConfigMismatch, build_chunk_grid
from connectomics.chunked.leases import LeasedStage, open_store
from connectomics.runtime.bucket_cc import run_bucket_cc


def test_bucket_skips_local_cache_and_keeps_absolute_uri(tmp_path):
    from connectomics.config import Config
    from connectomics.config.pipeline.config_io import resolve_data_paths
    from connectomics.runtime import cache_resolver

    cfg = Config()
    cfg.data.test.path = str(tmp_path)
    cfg.data.test.image = ["gs://example/input.zarr"]
    resolve_data_paths(cfg)
    assert cfg.data.test.image == ["gs://example/input.zarr"]
    cfg.inference.chunking.store_uri = (tmp_path / "results").as_uri()
    assert not cache_resolver.try_cache_only_test_execution(cfg, "test")
    assert cache_resolver.preflight_test_cache_hit(cfg, None) == (False, None, 0)
    assert not cache_resolver.has_cached_predictions_in_output_dir(cfg, "test")
    assert not cache_resolver.has_cached_final_predictions(cfg)


def _die_on_second_block(uri):
    store = open_store(uri, {"version": 1})

    def process(i, prefix):
        store[prefix] = b"worker"
        if i == 1:
            os._exit(17)

    LeasedStage(store, "test", 3, ttl=0.5).run(process)


def test_process_death_loses_only_current_block(tmp_path):
    pytest.importorskip("tensorstore")
    uri = tmp_path.as_uri()
    worker = multiprocessing.get_context("spawn").Process(target=_die_on_second_block, args=(uri,))
    worker.start()
    worker.join(40)
    if worker.is_alive():
        worker.kill()
        worker.join()
        pytest.fail("worker did not reach second block")
    assert worker.exitcode == 17
    store = open_store(uri, {"version": 1})
    stage = LeasedStage(store, "test", 3, ttl=0.5)
    seen = []
    stage.run(lambda i, prefix: seen.append(i))
    assert seen == [1, 2]
    assert store[stage.artifact(0)] == b"worker"
    with pytest.raises(BlockRunConfigMismatch):
        open_store(uri, {"version": 2})


def test_workers_race_for_ranges_and_resume_completed_tree(tmp_path):
    pytest.importorskip("tensorstore")
    uri = tmp_path.as_uri()
    barrier = threading.Barrier(2, timeout=15)

    def worker():
        store = open_store(uri, {"grid": 23})
        stage = LeasedStage(store, "race", 23, width=4, ttl=3)
        seen = []

        def process(i, prefix):
            if not seen:
                barrier.wait()
            seen.append(i)
            store[prefix] = str(i).encode()

        stage.run(process)
        return seen

    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(worker) for _ in range(2)]
        assert sorted(i for task in workers for i in task.result()) == list(range(23))
    store = open_store(uri, {"grid": 23})
    stage = LeasedStage(store, "race", 23, width=4)
    stage.run(lambda *_: pytest.fail("completed range repeated"))
    assert [int(store[stage.artifact(i)]) for i in range(23)] == list(range(23))


def test_stale_worker_cannot_commit_after_reclaim(tmp_path):
    pytest.importorskip("tensorstore")
    store = open_store(tmp_path.as_uri(), {})
    stage = LeasedStage(store, "test", 1)

    def paused(i, prefix):
        key = "state/test/0.json"
        record = json.loads(store[key])
        record["until"] = time.time() - 1
        store[key] = json.dumps(record).encode()
        stage.run(lambda j, p: store.__setitem__(p, b"winner"))
        store[prefix] = b"stale"

    stage.run(paused)
    assert store[stage.artifact(0)] == b"winner"


def test_spill_orders_unsigned_ids_and_compresses_cross_page_paths(monkeypatch):
    from connectomics.decoding import seam_parents

    monkeypatch.setattr(seam_parents, "_RAM_LABELS", 1)
    monkeypatch.setattr(seam_parents, "_PAGE_LABELS", 2)
    with seam_parents.seam_components() as uf:
        uf.union(2**64 - 1, 2**63)
        seam_parents.spill_if_needed(uf)
        uf.union(2**63, 7)
        uf.union(7, 3)
        pages = list(seam_parents.remap_pages(uf))
        assert len(pages) == 2
        assert [int(k) for keys, _ in pages for k in keys] == [7, 2**63, 2**64 - 1]
        assert [int(k) for _, roots in pages for k in roots] == [3, 3, 3]


def test_hierarchy_merges_transitively_and_preserves_high_labels(tmp_path, monkeypatch):
    ts = pytest.importorskip("tensorstore")
    pytest.importorskip("cloudvolume")
    from connectomics.decoding import seam_parents

    monkeypatch.setattr(seam_parents, "_RAM_LABELS", 1)
    monkeypatch.setattr(seam_parents, "_PAGE_LABELS", 1)
    shape = (1, 2, 9)
    grid = build_chunk_grid(shape, (1, 2, 2))

    def decode(chunk):
        core = np.ones(chunk.shape, dtype=np.uint32)
        core[:, 1, :] = 2
        faces = {
            "face_pos_2": core[:, :, -1],
            "face_neg_2": core[:, :, 0],
            "seam_pos_2": np.array([[True, False]]),
        }
        return core, faces

    uri = run_bucket_cc(tmp_path.as_uri(), {}, grid, decode, (4, 5, 6), (2, 2, 1))
    layer = ts.open({"driver": "neuroglancer_precomputed", "kvstore": uri + "/"}).result()
    result = layer.read().result()[..., 0].T
    assert result.dtype == np.uint64
    np.testing.assert_array_equal(result[0, 0], np.ones(9))
    np.testing.assert_array_equal(result[0, 1], [(i // 2 << 32) + 2 for i in range(9)])


@pytest.mark.parametrize("count", [1, 3, 7, 17])
def test_shuffle_matches_whole_volume_scores(tmp_path, count):
    pytest.importorskip("tensorstore")
    from connectomics.metrics.segmentation_numpy import adapted_rand_and_voi
    from connectomics.runtime.bucket_evaluation import reduce_overlaps

    rng = np.random.default_rng(19)
    gt = rng.integers(0, 4, size=(count, 11, 9), dtype=np.uint64)
    pred = rng.integers(0, 11, size=gt.shape, dtype=np.uint64)
    pred[pred > 3] += np.uint64(1 << 63)
    gt[0, 0] = 0
    if count > 1:
        gt[0] = 0
    expected = adapted_rand_and_voi(pred, gt)
    store = open_store(tmp_path.as_uri(), {})
    scores = reduce_overlaps(store, count, gt.size, lambda i: (pred[i], gt[i]))
    np.testing.assert_allclose(list(scores.values()), expected, atol=1e-12)
    assert json.loads(store["scores.json"]) == scores


def test_uri_zarr_reader_preserves_zyx_and_uint64(tmp_path):
    ts = pytest.importorskip("tensorstore")
    from connectomics.inference.lazy_readers import LazyVolumeAccessor

    uri = (tmp_path / "truth.zarr").as_uri()
    expected = np.arange(210, dtype=np.uint64).reshape(5, 6, 7) + (1 << 35)
    dataset = ts.open(
        {
            "driver": "zarr",
            "kvstore": uri + "/",
            "metadata": {"shape": list(expected.shape), "chunks": [2, 3, 3], "dtype": "<u8"},
        },
        create=True,
    ).result()
    dataset.write(expected).result()
    with LazyVolumeAccessor(uri, kind="label") as reader:
        result = reader.read_patch(
            (1, 2, 3), (3, 3, 4), outer_pad_mode="constant", outer_pad_value=0
        )
    np.testing.assert_array_equal(result[0], expected[1:4, 2:5, 3:7])
