from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from connectomics.chunked import BlockRunConfigMismatch
from connectomics.chunked.chunk_grid import build_chunk_grid
from connectomics.config import Config, validate_config
from connectomics.data.io import write_hdf5
from connectomics.decoding.affinity_stitch import union_face_pairs
from connectomics.inference.chunk_grid import (
    resolve_global_prediction_crop,
    validate_chunked_output_format,
)
from connectomics.inference.chunked import (
    _filter_chunks_to_roi,
    _per_chunk_dir,
    _run_chunked_prediction_per_rank,
    _stitch_chunk_prediction_files,
    is_external_chunk_sharding_enabled,
    run_chunked_prediction_inference,
)
from connectomics.inference.lazy import lazy_predict_volume
from connectomics.utils.union_find import UnionFind
from scripts.stitch_chunked_prediction import stitch


def _patch_mean_forward(x: torch.Tensor) -> torch.Tensor:
    return x + x.mean(dim=(2, 3, 4), keepdim=True)


def test_public_chunk_grid_covers_volume_without_overlap():
    chunks = build_chunk_grid((5, 7, 9), (2, 3, 4))

    coverage = np.zeros((5, 7, 9), dtype=np.uint8)
    for chunk in chunks:
        assert all(0 <= start < stop for start, stop in zip(chunk.start, chunk.stop))
        assert all(stop <= bound for stop, bound in zip(chunk.stop, (5, 7, 9)))
        coverage[chunk.slices] += 1

    assert len(chunks) == 27
    assert np.all(coverage == 1)


def test_roi_filter_drops_chunks_outside_and_keeps_interior():
    chunks = build_chunk_grid((30, 30, 30), (10, 10, 10))
    roi = ((0, 0, 0), (30, 25, 30))

    kept = _filter_chunks_to_roi(chunks, roi, (0, 0, 0))

    # The y=2 row starts at 20 < 25, so it overlaps and survives; nothing is dropped
    # on z/x. 3*3*3 minus nothing == 27.
    assert len(kept) == 27
    # A chunk fully past the ROI is dropped.
    kept_tight = _filter_chunks_to_roi(chunks, ((0, 0, 0), (30, 20, 30)), (0, 0, 0))
    assert len(kept_tight) == 18
    assert all(chunk.start[1] < 20 for chunk in kept_tight)


def test_roi_crops_border_chunks_to_volume_geometry():
    """Border chunks must be cropped to the ROI, not written at full chunk size.

    A chunk straddling the real-volume boundary otherwise emits pure padding past
    the true geometry (5.3% of a whole reference run, ~37e9 voxels).
    """
    chunks = build_chunk_grid((30, 30, 30), (10, 10, 10))
    roi = ((0, 0, 0), (30, 25, 30))

    kept = _filter_chunks_to_roi(chunks, roi, (0, 0, 0))
    straddling = [chunk for chunk in kept if chunk.index[1] == 2]

    assert straddling, "expected the y=2 chunk row to straddle the ROI boundary"
    for chunk in straddling:
        assert chunk.stop[1] == 25, f"{chunk.key} not cropped to ROI: stop={chunk.stop}"
        assert chunk.shape[1] == 5
        # Identity is preserved so filenames still match the global grid.
        assert chunk.key == f"z{chunk.index[0]}_y2_x{chunk.index[2]}"

    # Interior chunks are untouched.
    for chunk in kept:
        if chunk.index[1] < 2:
            assert chunk.shape == (10, 10, 10)

    # Nothing written extends past the ROI on any axis.
    assert all(chunk.stop[axis] <= roi[1][axis] for chunk in kept for axis in range(3))


def test_roi_crop_accounts_for_global_prediction_crop():
    """ROI is in INPUT coords; chunk coords are post-crop. The offset must be applied."""
    chunks = build_chunk_grid((20, 20, 20), (10, 10, 10))
    crop_before = (4, 0, 0)
    # In input coords the volume spans 4..24; cut it at 18.
    roi = ((4, 0, 0), (18, 20, 20))

    kept = _filter_chunks_to_roi(chunks, roi, crop_before)

    for chunk in kept:
        input_stop = chunk.stop[0] + crop_before[0]
        assert input_stop <= 18, f"{chunk.key} extends to {input_stop} past ROI stop 18"
    assert any(chunk.stop[0] == 14 for chunk in kept), "expected a cropped border chunk"


def test_union_face_pairs_respects_affinity_mask_and_min_contact():
    uf = UnionFind()
    src_face = np.array([[1, 1], [2, 2]], dtype=np.uint32)
    dst_face = np.array([[3, 3], [4, 5]], dtype=np.uint32)
    seam_affinity = np.ones((2, 2), dtype=bool)

    assert union_face_pairs(uf, src_face, dst_face, seam_affinity, min_contact=2) == 1
    assert uf.find(1) == uf.find(3)
    assert uf.find(2) != uf.find(4)
    assert uf.find(2) != uf.find(5)


def test_validate_config_accepts_chunked_inference():
    cfg = Config()
    cfg.data.dataloader.patch_size = [128, 128, 128]
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.inference.chunking.chunk_size = [64, 512, 512]
    cfg.inference.chunking.halo = [16, 64, 64]

    validate_config(cfg)


def test_validate_config_rejects_unknown_chunk_output_mode():
    cfg = Config()
    cfg.data.dataloader.patch_size = [128, 128, 128]
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "labels"
    cfg.inference.chunking.chunk_size = [64, 512, 512]
    cfg.inference.chunking.halo = [16, 64, 64]

    with pytest.raises(ValueError, match="output_mode"):
        validate_config(cfg)


def test_chunked_output_contract_allows_later_decode_postprocessing():
    cfg = Config()
    cfg.decoding.postprocessing.enabled = True
    cfg.decoding.postprocessing.output_transpose = [2, 1, 0]

    validate_chunked_output_format(cfg)


def test_global_prediction_crop_only_applies_affinity_crop_for_deepem():
    cfg = Config()
    cfg.inference.model.crop_pad = None
    cfg.inference.model.select_channel = [0, 1, 2]
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": [
                    "1-0-0",
                    "0-1-0",
                    "0-0-1",
                    "10-0-0",
                    "0-10-0",
                    "0-0-10",
                ],
                "affinity_mode": "banis",
            },
        }
    ]

    assert resolve_global_prediction_crop(cfg) == ((0, 0), (0, 0), (0, 0))

    cfg.data.label_transform.targets[0]["kwargs"]["affinity_mode"] = "deepem"

    assert resolve_global_prediction_crop(cfg) == ((1, 0), (1, 0), (1, 0))


def test_chunked_raw_prediction_matches_full_lazy_prediction(tmp_path):
    cfg = Config()
    cfg.data.image_transform.normalize = "none"
    cfg.data.dataloader.patch_size = [3, 3, 3]
    cfg.data.dataloader.batch_size = 2
    cfg.model.output_size = [3, 3, 3]
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.window.window_size = [3, 3, 3]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "constant"
    cfg.inference.window.snap_to_edge = True
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.inference.chunking.chunk_size = [2, 4, 7]
    cfg.inference.chunking.halo = [0, 0, 0]

    image_path = tmp_path / "chunked_raw_input.h5"
    output_path = tmp_path / "chunked_raw_prediction.h5"
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    write_hdf5(str(image_path), volume, dataset="main")

    full = lazy_predict_volume(cfg, _patch_mean_forward, str(image_path), device="cpu")
    run_chunked_prediction_inference(
        cfg,
        _patch_mean_forward,
        str(image_path),
        output_path=output_path,
        device="cpu",
        checkpoint_path="checkpoint.ckpt",
    )

    import h5py

    with h5py.File(output_path, "r") as handle:
        raw = np.asarray(handle["main"])
        assert handle["main"].attrs["checkpoint_path"] == "checkpoint.ckpt"
        assert handle["main"].attrs["model_architecture"] == "mednext"
        assert bool(handle["main"].attrs["decode_after_inference"]) is True

    assert raw.shape == tuple(full.shape[1:])
    assert np.allclose(raw, full.numpy()[0], atol=1.0e-5)


def test_stitch_chunk_prediction_files_streams_per_chunk_artifacts(tmp_path):
    cfg = Config()
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "raw_prediction"
    final_shape = (5, 6, 7)
    chunk_shape = (2, 4, 7)
    chunks = build_chunk_grid(final_shape, chunk_shape)
    expected = np.arange(2 * np.prod(final_shape), dtype=np.float32).reshape((2, *final_shape))
    chunks_dir = tmp_path / "prediction.h5.chunks"
    chunks_dir.mkdir()

    from connectomics.inference.artifact import write_prediction_artifact

    for chunk in chunks:
        write_prediction_artifact(
            chunks_dir / f"chunk_{chunk.key}.h5",
            expected[(slice(None), *chunk.slices)],
            compression=None,
        )

    output_path = tmp_path / "prediction.h5"
    _stitch_chunk_prediction_files(
        cfg=cfg,
        image_path="image.h5",
        output_path=output_path,
        chunks_dir=chunks_dir,
        chunks=chunks,
        input_shape=final_shape,
        final_shape=final_shape,
        crop_pad=((0, 0), (0, 0), (0, 0)),
        chunk_shape=chunk_shape,
        halo=(0, 0, 0),
        compression=None,
        h5_spatial_chunks=(1, 1, 1),
        checkpoint_path="checkpoint.ckpt",
        requested_head=None,
    )

    import h5py

    with h5py.File(output_path, "r") as handle:
        stitched = np.asarray(handle["main"])
        assert handle["main"].attrs["chunk_stitch_source"] == str(chunks_dir)
        assert handle["main"].attrs["checkpoint_path"] == "checkpoint.ckpt"

    assert np.array_equal(stitched, expected)


def test_per_rank_chunk_artifacts_use_chunk_local_shape_metadata(tmp_path):
    cfg = Config()
    cfg.data.image_transform.normalize = "none"
    cfg.data.dataloader.patch_size = [3, 3, 3]
    cfg.data.dataloader.batch_size = 2
    cfg.model.output_size = [3, 3, 3]
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.window.window_size = [3, 3, 3]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "constant"
    cfg.inference.window.snap_to_edge = True
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.inference.chunking.chunk_size = [2, 4, 7]
    cfg.inference.chunking.halo = [0, 0, 0]

    image_path = tmp_path / "chunked_rank_input.h5"
    output_path = tmp_path / "chunked_rank_prediction.h5"
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    write_hdf5(str(image_path), volume, dataset="main")

    final_shape = volume.shape
    chunk_shape = tuple(cfg.inference.chunking.chunk_size)
    chunks = build_chunk_grid(final_shape, chunk_shape)
    _run_chunked_prediction_per_rank(
        cfg=cfg,
        forward_fn=_patch_mean_forward,
        image_path=str(image_path),
        output_path=output_path,
        checkpoint_path="checkpoint.ckpt",
        mask_path=None,
        mask_align_to_image=False,
        requested_head=None,
        device="cpu",
        chunks=chunks,
        input_shape=final_shape,
        final_shape=final_shape,
        crop_pad=((0, 0), (0, 0), (0, 0)),
        crop_before=(0, 0, 0),
        chunk_shape=chunk_shape,
        halo=(0, 0, 0),
        compression=None,
        h5_spatial_chunks=(2, 2, 2),
        rank=0,
        world_size=1,
    )

    import h5py

    first_chunk = chunks[0]
    with h5py.File(_per_chunk_dir(output_path) / f"chunk_{first_chunk.key}.h5", "r") as handle:
        attrs = dict(handle["main"].attrs)

    assert json.loads(attrs["input_shape"]) == [2, 4, 7]
    assert json.loads(attrs["final_shape"]) == [2, 4, 7]
    assert json.loads(attrs["chunk_shape"]) == [2, 4, 7]
    assert "crop_pad" not in attrs


def test_external_chunk_shards_write_chunks_without_stitching_then_script_stitches(tmp_path):
    cfg = Config()
    cfg.data.image_transform.normalize = "none"
    cfg.data.dataloader.patch_size = [3, 3, 3]
    cfg.data.dataloader.batch_size = 2
    cfg.model.output_size = [3, 3, 3]
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.window.window_size = [3, 3, 3]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "constant"
    cfg.inference.window.snap_to_edge = True
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.inference.chunking.chunk_size = [2, 4, 7]
    cfg.inference.chunking.halo = [0, 0, 0]
    cfg.inference.save_compression = "none"

    image_path = tmp_path / "external_shard_input.h5"
    output_path = tmp_path / "external_shard_prediction.h5"
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    write_hdf5(str(image_path), volume, dataset="main")

    full = lazy_predict_volume(cfg, _patch_mean_forward, str(image_path), device="cpu")
    for shard_id in range(2):
        cfg.inference.chunking.shard_id = shard_id
        cfg.inference.chunking.num_shards = 2
        assert is_external_chunk_sharding_enabled(cfg) is True
        run_chunked_prediction_inference(
            cfg,
            _patch_mean_forward,
            str(image_path),
            output_path=output_path,
            device="cpu",
            checkpoint_path="checkpoint.ckpt",
        )

    assert not output_path.exists()
    assert (tmp_path / "external_shard_prediction.h5.index.json").is_file()
    chunks_dir = _per_chunk_dir(output_path)
    chunk_files = sorted(chunks_dir.glob("chunk_*.h5"))
    assert len(chunk_files) == len(
        build_chunk_grid(volume.shape, tuple(cfg.inference.chunking.chunk_size))
    )

    stitch(output_path, slab=2)

    import h5py

    with h5py.File(output_path, "r") as handle:
        raw = np.asarray(handle["main"])

    assert raw.shape == tuple(full.shape[1:])
    assert np.allclose(raw, full.numpy()[0], atol=1.0e-5)


def _chunked_raw_cfg() -> Config:
    cfg = Config()
    cfg.data.image_transform.normalize = "none"
    cfg.data.dataloader.patch_size = [3, 3, 3]
    cfg.data.dataloader.batch_size = 2
    cfg.model.output_size = [3, 3, 3]
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.window.window_size = [3, 3, 3]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "constant"
    cfg.inference.window.snap_to_edge = True
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.inference.chunking.chunk_size = [2, 4, 7]
    cfg.inference.chunking.halo = [0, 0, 0]
    cfg.inference.save_compression = "none"
    return cfg


def test_interrupted_single_rank_run_resumes_at_first_unfinished_chunk(tmp_path, monkeypatch):
    import h5py

    from connectomics.inference import chunked as chunked_mod

    cfg = _chunked_raw_cfg()
    image_path = tmp_path / "resume_input.h5"
    output_path = tmp_path / "resume_prediction.h5"
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    write_hdf5(str(image_path), volume, dataset="main")
    full = lazy_predict_volume(cfg, _patch_mean_forward, str(image_path), device="cpu")
    n_chunks = len(build_chunk_grid(volume.shape, (2, 4, 7)))

    real_predict = chunked_mod.predict_chunk_window
    predicted: list[str] = []
    fail_at = {"n": 3}

    def flaky_predict(cfg_, forward_fn, image, chunk, **kwargs):
        if len(predicted) == fail_at["n"]:
            raise RuntimeError("node preempted")
        predicted.append(chunk.key)
        return real_predict(cfg_, forward_fn, image, chunk, **kwargs)

    monkeypatch.setattr(chunked_mod, "predict_chunk_window", flaky_predict)

    def run(checkpoint="checkpoint.ckpt"):
        return run_chunked_prediction_inference(
            cfg,
            _patch_mean_forward,
            str(image_path),
            output_path=output_path,
            device="cpu",
            checkpoint_path=checkpoint,
        )

    with pytest.raises(RuntimeError, match="node preempted"):
        run()
    assert len(predicted) == 3
    assert not output_path.exists()

    # A chunk file left by a crash mid-write has no marker and must be redone.
    done_dir = tmp_path / "resume_prediction.h5.chunks.done"
    last_done = predicted[-1]
    (done_dir / f"{last_done}.done").unlink()
    (_per_chunk_dir(output_path) / f"chunk_{last_done}.h5").write_bytes(b"truncated")

    # Markers written for one checkpoint must not be reused for another.
    with pytest.raises(BlockRunConfigMismatch, match="checkpoint_path"):
        run(checkpoint="other.ckpt")

    fail_at["n"] = -1
    run()
    assert len(predicted) == n_chunks + 1
    assert sorted(set(predicted)) == sorted(
        c.key for c in build_chunk_grid(volume.shape, (2, 4, 7))
    )
    assert predicted.count(last_done) == 2

    with h5py.File(output_path, "r") as handle:
        raw = np.asarray(handle["main"])
    assert np.allclose(raw, full.numpy()[0], atol=1.0e-5)


@pytest.mark.parametrize("strategy,enabled", [("chunked", True), ("whole_volume", True)])
def test_cli_shards_split_the_chunk_grid_whenever_chunked_raw_inference_runs(strategy, enabled):
    """``--shard-id`` must shard chunks for every config the inference stage runs chunked.

    With ``chunking.enabled`` but the default strategy, the stage ran chunked while the
    CLI fell back to volume sharding: shard 0 predicted every chunk and the others exited.
    """
    from types import SimpleNamespace

    from connectomics.inference.chunked import is_chunked_inference_enabled
    from connectomics.runtime.sharding import maybe_enable_naive_chunk_sharding

    cfg = Config()
    cfg.inference.execution.strategy = strategy
    cfg.inference.chunking.enabled = enabled
    cfg.inference.chunking.output_mode = "raw_prediction"
    assert is_chunked_inference_enabled(cfg)

    assert maybe_enable_naive_chunk_sharding(SimpleNamespace(shard_id=1, num_shards=4), cfg)
    assert (cfg.inference.chunking.shard_id, cfg.inference.chunking.num_shards) == (1, 4)


def _affinity_forward(x: torch.Tensor) -> torch.Tensor:
    """Per-voxel model: the image value is the affinity on all three axes."""
    return x.repeat(1, 3, 1, 1, 1)


def _chunked_decoded_setup(tmp_path):
    pytest.importorskip("numba")
    from connectomics.decoding.decoders.segmentation import decode_affinity_cc
    from connectomics.inference.output import apply_prediction_transform

    cfg = _chunked_raw_cfg()
    cfg.inference.chunking.output_mode = "decoded"
    cfg.inference.chunking.chunk_size = [4, 5, 6]
    cfg.inference.chunking.halo = [1, 1, 1]
    decode_kwargs = {"threshold": 0.5, "backend": "numba"}
    cfg.decoding.steps = [{"name": "decode_affinity_cc", "kwargs": decode_kwargs}]

    # Sparse edges: many objects, several of them crossing chunk faces.
    rng = np.random.default_rng(0)
    volume = np.where(rng.random((9, 11, 13)) < 0.12, 0.9, 0.1).astype(np.float32)
    image_path = tmp_path / "decoded_input.h5"
    write_hdf5(str(image_path), volume, dataset="main")

    full = np.asarray(lazy_predict_volume(cfg, _affinity_forward, str(image_path), device="cpu"))
    full = full.reshape(full.shape[-4:])  # drop the batch axis -> CZYX
    reference = decode_affinity_cc(apply_prediction_transform(cfg, full), **decode_kwargs)
    return cfg, image_path, reference


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    pairs = np.unique(np.stack([a.ravel(), b.ravel()], axis=1).astype(np.int64), axis=0)
    return len(pairs) == len(np.unique(a)) == len(np.unique(b)) and bool(
        ((pairs[:, 0] == 0) == (pairs[:, 1] == 0)).all()
    )


def _read_main(path) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as handle:
        return np.asarray(handle["main"])


def test_bucket_decode_matches_whole_volume_and_resumes(tmp_path):
    ts = pytest.importorskip("tensorstore")
    pytest.importorskip("cloudvolume")
    from connectomics.metrics.segmentation_numpy import adapted_rand_and_voi
    from connectomics.runtime.streamed_chunked import run_chunked_affinity_cc_inference

    cfg, image_path, reference = _chunked_decoded_setup(tmp_path)
    options = cfg.inference.chunking
    options.store_uri = (tmp_path / "bucket").as_uri()
    options.source_revision = "fixture-v1"
    options.precomputed_chunk_size = [3, 5, 2]
    options.precomputed_resolution = [4, 4, 40]

    def run():
        return run_chunked_affinity_cc_inference(
            cfg,
            _affinity_forward,
            str(image_path),
            output_path=tmp_path / "unused.h5",
            device="cpu",
        )

    uri = run()
    assert run() == uri
    layer = ts.open({"driver": "neuroglancer_precomputed", "kvstore": uri + "/"}).result()
    labels = layer.read().result()[..., 0].T
    assert _same_partition(labels, reference)
    np.testing.assert_allclose(adapted_rand_and_voi(labels, reference), (0, 1, 1, 0, 0), atol=1e-12)
    from connectomics.inference.lazy_readers import LazyVolumeAccessor
    from connectomics.runtime.bucket_evaluation import evaluate_bucket_cc

    truth_path = str(tmp_path / "truth.h5")
    write_hdf5(truth_path, reference, dataset="main")
    with LazyVolumeAccessor(truth_path, kind="label") as truth:
        scores = evaluate_bucket_cc(
            options.store_uri,
            build_chunk_grid(reference.shape, (4, 5, 6)),
            truth,
            truth_path,
            options.source_revision,
        )
    np.testing.assert_allclose(list(scores.values()), (0, 1, 1, 0, 0), atol=1e-12)
    options.source_revision = "fixture-v2"
    with pytest.raises(BlockRunConfigMismatch):
        run()


def test_bucket_test_step_publishes_and_scores_without_local_outputs(tmp_path):
    pytest.importorskip("tensorstore")
    pytest.importorskip("cloudvolume")
    from types import SimpleNamespace

    from connectomics.runtime.test_runner import run_test_start, run_test_step
    from connectomics.training.lightning.model import ConnectomicsModule

    cfg, image_path, reference = _chunked_decoded_setup(tmp_path)
    truth = tmp_path / "truth.h5"
    write_hdf5(str(truth), reference, dataset="main")
    cfg.data.test.image = str(image_path)
    cfg.data.test.label = str(truth)
    cfg.model.out_channels = 3
    cfg.inference.chunking.store_uri = (tmp_path / "run").as_uri()
    cfg.inference.chunking.source_revision = "immutable"
    cfg.inference.chunking.precomputed_resolution = [4, 4, 40]
    cfg.inference.chunking.precomputed_chunk_size = [3, 5, 2]
    cfg.evaluation.enabled = True
    cfg.evaluation.metrics = ["adapted_rand", "voi"]
    cfg.inference.save_path = str(tmp_path / "unused")
    module = ConnectomicsModule(cfg, model=torch.nn.Identity(), skip_loss=True)
    module.forward = _affinity_forward
    module._trainer = SimpleNamespace(
        is_global_zero=True,
        world_size=1,
        global_rank=0,
        global_step=0,
        current_epoch=0,
        log_dir=None,
        logger=None,
        strategy=None,
        testing=True,
        predicting=False,
    )
    run_test_start(module)
    run_test_step(module, {"image": str(image_path), "label": str(truth)}, 0)
    scores = json.loads((tmp_path / "run/evaluation/scores.json").read_text())
    assert scores["adapted_rand_error"] == pytest.approx(0)
    assert scores["voi_split"] == pytest.approx(0)
    assert scores["voi_merge"] == pytest.approx(0)
    assert not (tmp_path / "unused").exists()


def test_local_stitch_promotes_global_ids_without_registering_interior_labels(tmp_path):
    from connectomics.runtime import streamed_chunked as cc

    grid = build_chunk_grid((1, 1, 2), (1, 1, 1))
    big = np.full((1, 1, 1), 2**32 - 1, dtype=np.uint32)
    small = np.ones_like(big)
    cc._write_chunk_artifact(
        tmp_path / f"{grid[0].key}.h5",
        big,
        {"face_pos_2": big[0], "seam_pos_2": np.array([[False]])},
    )
    cc._write_chunk_artifact(tmp_path / f"{grid[1].key}.h5", small, {"face_neg_2": small[0]})
    out = tmp_path / "out.h5"
    cc._stitch_decoded_chunks(
        grid, tmp_path, out, final_shape=(1, 1, 2), min_contact=1, compression=None
    )
    assert _read_main(out).dtype == np.uint64
    np.testing.assert_array_equal(_read_main(out), [[[2**32 - 1, 2**32]]])
    uf = UnionFind()
    cc._remap_chunk(small, uf, np.uint32)
    assert not uf.parent


def test_chunked_decode_resumes_and_matches_whole_volume_decode(tmp_path, monkeypatch):
    from connectomics.runtime import streamed_chunked as decode_mod

    cfg, image_path, reference = _chunked_decoded_setup(tmp_path)
    assert len(np.unique(reference)) > 20, "fixture must contain many objects"
    output_path = tmp_path / "decoded.h5"
    n_chunks = len(build_chunk_grid(reference.shape, (4, 5, 6)))

    real_predict = decode_mod.predict_chunk_window
    predicted: list[str] = []

    def flaky_predict(cfg_, forward_fn, image, chunk, **kwargs):
        if len(predicted) == 5:
            raise RuntimeError("node preempted")
        predicted.append(chunk.key)
        return real_predict(cfg_, forward_fn, image, chunk, **kwargs)

    monkeypatch.setattr(decode_mod, "predict_chunk_window", flaky_predict)

    def run(checkpoint="checkpoint.ckpt"):
        return decode_mod.run_chunked_affinity_cc_inference(
            cfg,
            _affinity_forward,
            str(image_path),
            output_path=output_path,
            device="cpu",
            checkpoint_path=checkpoint,
        )

    with pytest.raises(RuntimeError, match="node preempted"):
        run()
    assert len(predicted) == 5
    assert not output_path.exists()
    assert len(list((tmp_path / "decoded_chunks.done").glob("*.done"))) == 5

    with pytest.raises(BlockRunConfigMismatch, match="checkpoint_path"):
        run(checkpoint="other.ckpt")

    monkeypatch.setattr(decode_mod, "predict_chunk_window", real_predict)
    calls: list[str] = []

    def counting_predict(cfg_, forward_fn, image, chunk, **kwargs):
        calls.append(chunk.key)
        return real_predict(cfg_, forward_fn, image, chunk, **kwargs)

    monkeypatch.setattr(decode_mod, "predict_chunk_window", counting_predict)
    assert run() == output_path
    assert len(calls) == n_chunks - 5
    assert not set(calls) & set(predicted)

    seg = _read_main(output_path)
    assert seg.dtype == np.uint32
    assert _same_partition(seg, reference)


def test_chunked_decode_shards_then_stitch_matches_single_run(tmp_path):
    from connectomics.runtime.streamed_chunked import run_chunked_affinity_cc_inference

    cfg, image_path, reference = _chunked_decoded_setup(tmp_path)

    def run(output_path):
        return run_chunked_affinity_cc_inference(
            cfg, _affinity_forward, str(image_path), output_path=output_path, device="cpu"
        )

    single = tmp_path / "single" / "decoded.h5"
    run(single)

    sharded = tmp_path / "sharded" / "decoded.h5"
    # Reverse order: no shard may depend on another having run first.
    for shard_id in (2, 1, 0):
        cfg.inference.chunking.shard_id = shard_id
        cfg.inference.chunking.num_shards = 3
        assert run(sharded) == sharded.parent / "decoded_chunks"
        assert not sharded.exists()
    cfg.inference.chunking.shard_id = None
    cfg.inference.chunking.num_shards = None
    assert run(sharded) == sharded

    np.testing.assert_array_equal(_read_main(sharded), _read_main(single))
    assert _same_partition(_read_main(sharded), reference)


def _bit_affinity_forward(x: torch.Tensor) -> torch.Tensor:
    """Per-voxel model: output channel ``c`` is bit ``c`` of the integer image value."""
    return torch.cat([torch.floor(x / 2**c) % 2 for c in range(6)], dim=1)


@pytest.mark.parametrize("edge_offset", [0, 1])
@pytest.mark.parametrize("halo", [1, 0])
def test_chunked_decode_uses_selected_affinity_channels_on_seams(tmp_path, edge_offset, halo):
    """Seams must union along the same channels and voxel pairs as the chunk interiors.

    Six independent channels: 3-5 are decoded, 0-2 are a decoy the stitcher used to read.
    """
    pytest.importorskip("numba")
    from connectomics.decoding.decoders.segmentation import decode_affinity_cc
    from connectomics.inference.output import apply_prediction_transform
    from connectomics.runtime.streamed_chunked import run_chunked_affinity_cc_inference

    chunk_size = (4, 5, 6)
    cfg = _chunked_raw_cfg()
    cfg.inference.chunking.output_mode = "decoded"
    cfg.inference.chunking.chunk_size = list(chunk_size)
    cfg.inference.chunking.halo = [halo] * 3
    decode_kwargs = {
        "threshold": 0.5,
        "backend": "numba",
        "edge_offset": edge_offset,
        "affinity_channels": [3, 4, 5],
    }
    cfg.decoding.steps = [{"name": "decode_affinity_cc", "kwargs": decode_kwargs}]

    rng = np.random.default_rng(1)
    bits = rng.random((6, 9, 11, 13)) < 0.3
    volume = sum(bits[c].astype(np.float32) * 2**c for c in range(6))
    image_path = tmp_path / "bits_input.h5"
    write_hdf5(str(image_path), volume, dataset="main")

    full = np.asarray(
        lazy_predict_volume(cfg, _bit_affinity_forward, str(image_path), device="cpu")
    )
    full = apply_prediction_transform(cfg, full.reshape(full.shape[-4:]))
    np.testing.assert_array_equal(full > 0.5, bits)
    reference = decode_affinity_cc(full, **decode_kwargs)
    decoy = decode_affinity_cc(full, **{**decode_kwargs, "affinity_channels": [0, 1, 2]})
    assert not _same_partition(reference, decoy)
    for axis in range(3):
        for face in range(chunk_size[axis], reference.shape[axis], chunk_size[axis]):
            low = np.take(reference, face - 1, axis=axis)
            high = np.take(reference, face, axis=axis)
            assert ((low == high) & (low > 0)).any(), f"no object crosses axis {axis} at {face}"

    output_path = tmp_path / "decoded.h5"

    def run():
        return run_chunked_affinity_cc_inference(
            cfg, _bit_affinity_forward, str(image_path), output_path=output_path, device="cpu"
        )

    if halo == 0:
        # The voxel across a face is labelled only through an edge the chunk cannot see.
        with pytest.raises(ValueError, match="halo >= 1"):
            run()
        return
    run()
    assert _same_partition(_read_main(output_path), reference)

    cfg.inference.chunking.stitching.edge_offset = 1 - edge_offset
    with pytest.raises(ValueError, match="stitching.edge_offset"):
        run()


def test_chunked_decode_stops_without_numba_instead_of_falling_back(monkeypatch):
    """The cc3d fallback joins touching voxels, so stitched chunks would differ."""
    from connectomics.runtime.streamed_chunked import _resolve_decode_affinity_cc_kwargs
    from connectomics.utils import dependencies

    cfg = _chunked_raw_cfg()
    kwargs = {"threshold": 0.5, "backend": "numba"}
    cfg.decoding.steps = [{"name": "decode_affinity_cc", "kwargs": kwargs}]
    monkeypatch.setattr(dependencies, "is_package_available", lambda name: True)
    assert _resolve_decode_affinity_cc_kwargs(cfg) == kwargs
    monkeypatch.setattr(dependencies, "is_package_available", lambda name: name != "numba")
    with pytest.raises(ImportError, match="numba"):
        _resolve_decode_affinity_cc_kwargs(cfg)


def test_chunked_decode_rejects_backends_that_ignore_affinity_edges(tmp_path):
    from connectomics.runtime.streamed_chunked import run_chunked_affinity_cc_inference

    cfg, image_path, _ = _chunked_decoded_setup(tmp_path)
    cfg.decoding.steps = [{"name": "decode_affinity_cc", "kwargs": {"threshold": 0.5}}]

    with pytest.raises(ValueError, match="affinity edges"):
        run_chunked_affinity_cc_inference(
            cfg, _affinity_forward, str(image_path), output_path=tmp_path / "o.h5", device="cpu"
        )


def test_chunked_decode_rejects_seam_threshold_that_differs_from_decode_threshold(tmp_path):
    """Seams merged at another threshold than chunk interiors depend on the chunk grid."""
    from connectomics.runtime.streamed_chunked import run_chunked_affinity_cc_inference

    cfg, image_path, reference = _chunked_decoded_setup(tmp_path)  # affinities are 0.1 / 0.9
    output_path = tmp_path / "decoded.h5"

    def run():
        return run_chunked_affinity_cc_inference(
            cfg, _affinity_forward, str(image_path), output_path=output_path, device="cpu"
        )

    cfg.inference.chunking.stitching.threshold = 0.95
    with pytest.raises(ValueError, match="stitching.threshold"):
        run()

    cfg.inference.chunking.stitching.threshold = 0.5
    run()
    assert _same_partition(_read_main(output_path), reference)


def test_chunked_decode_rejects_min_contact_above_one(tmp_path):
    """One edge joins voxels inside a chunk; a seam needing more depends on the chunk grid."""
    from connectomics.runtime.streamed_chunked import run_chunked_affinity_cc_inference

    cfg, image_path, _ = _chunked_decoded_setup(tmp_path)
    cfg.inference.chunking.stitching.min_contact = 2

    with pytest.raises(ValueError, match="stitching.min_contact"):
        run_chunked_affinity_cc_inference(
            cfg, _affinity_forward, str(image_path), output_path=tmp_path / "o.h5", device="cpu"
        )


def _zyx_bit_affinity_forward(x: torch.Tensor) -> torch.Tensor:
    """Per-voxel model: channel ``c`` (the edge along axis ``c``) is bit ``c`` of the image."""
    return torch.cat([torch.floor(x / 2**c) % 2 for c in range(3)], dim=1)


@pytest.mark.parametrize("halo", [1, 0])
def test_chunked_abiss_affinity_matches_single_chunk(tmp_path, halo):
    """The ABISS edge shift reads voxel ``v-1``: across a chunk face only a halo has it."""
    pytest.importorskip("numba")
    from connectomics.decoding.decoders.segmentation import decode_affinity_cc

    shape = (9, 11, 13)
    rng = np.random.default_rng(2)
    bits = rng.random((3, *shape)) < 0.3
    for axis in range(3):  # an edge leaving the volume is not an edge in either convention
        np.moveaxis(bits[axis], axis, 0)[-1] = False
    volume = sum(bits[c].astype(np.float32) * 2**c for c in range(3))
    image_path = tmp_path / "bits_input.h5"
    write_hdf5(str(image_path), volume, dataset="main")

    def run(chunk_size, name):
        cfg = _chunked_raw_cfg()
        cfg.inference.chunking.chunk_size = list(chunk_size)
        cfg.inference.chunking.halo = [halo] * 3
        cfg.inference.chunking.precomputed_affinity_convention = "abiss"
        output_path = tmp_path / name / "prediction.h5"
        run_chunked_prediction_inference(
            cfg, _zyx_bit_affinity_forward, str(image_path), output_path=output_path, device="cpu"
        )
        return _read_main(output_path)

    def decode(affinity, **kwargs):
        return decode_affinity_cc(affinity, threshold=0.5, backend="numba", **kwargs)

    # Source-stored [z, y, x] edges (model) vs destination-stored [x, y, z] edges (ABISS).
    reference = decode(bits.astype(np.float32))
    whole = run(shape, "whole")
    assert _same_partition(decode(whole, edge_offset=1, affinity_channels=[2, 1, 0]), reference)
    for axis in range(3):
        low = np.take(reference, 4 + axis - 1, axis=axis)
        high = np.take(reference, 4 + axis, axis=axis)
        assert ((low == high) & (low > 0)).any(), f"no object crosses the axis {axis} face"

    if halo == 0:
        with pytest.raises(ValueError, match="halo >= 1"):
            run((4, 5, 6), "chunked")
        return
    chunked = run((4, 5, 6), "chunked")
    np.testing.assert_array_equal(chunked, whole)
    assert _same_partition(decode(chunked, edge_offset=1, affinity_channels=[2, 1, 0]), reference)


@pytest.mark.parametrize("stitch", ["virtual", "copy"])
def test_stitched_prediction_is_virtual_by_default_and_equals_a_copy(tmp_path, monkeypatch, stitch):
    import h5py

    cfg = _chunked_raw_cfg()
    cfg.inference.chunking.stitch = stitch
    validate_config(cfg)
    image_path = tmp_path / "input.h5"
    output_path = tmp_path / "out" / "prediction.h5"
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    write_hdf5(str(image_path), volume, dataset="main")
    full = lazy_predict_volume(cfg, _patch_mean_forward, str(image_path), device="cpu")

    run_chunked_prediction_inference(
        cfg,
        _patch_mean_forward,
        str(image_path),
        output_path=output_path,
        device="cpu",
        checkpoint_path="checkpoint.ckpt",
    )

    # A reader in another working directory must still resolve the chunk files.
    monkeypatch.chdir(tmp_path.parent)
    with h5py.File(output_path, "r") as handle:
        assert handle["main"].is_virtual is (stitch == "virtual")
        assert handle["main"].attrs["chunk_stitch_mode"] == stitch
        assert handle["main"].attrs["checkpoint_path"] == "checkpoint.ckpt"
        np.testing.assert_allclose(np.asarray(handle["main"]), np.asarray(full)[0])


def test_validate_config_rejects_unknown_chunk_stitch_mode():
    cfg = _chunked_raw_cfg()
    cfg.inference.chunking.stitch = "symlink"
    with pytest.raises(ValueError, match="stitch"):
        validate_config(cfg)
