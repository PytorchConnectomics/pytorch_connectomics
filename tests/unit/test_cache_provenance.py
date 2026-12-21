"""Cached predictions and segmentations are reused only when their provenance matches."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from connectomics.chunked import BlockRunConfigMismatch, ChunkedProcessor, ChunkedProcessorConfig
from connectomics.config import Config
from connectomics.config.schema.decoding import DecodeModeConfig
from connectomics.data.io import read_volume, write_hdf5
from connectomics.inference.chunked import run_chunked_prediction_inference
from connectomics.runtime import cache_resolver
from connectomics.runtime.test_context import PredictionReplayModule
from connectomics.runtime.test_runner import (
    attach_test_runner,
    run_prediction_replay,
    run_test_step,
)
from connectomics.runtime.tune_runner import _resolve_first_complete_tuning_prediction_cache
from connectomics.utils import provenance
from connectomics.utils.output_naming import (
    final_prediction_output_tag,
    intermediate_prediction_cache_suffix,
)
from connectomics.utils.provenance import (
    PROVENANCE_ATTR,
    PROVENANCE_DIGEST_ATTR,
    StaleCacheError,
    final_provenance,
    raw_provenance,
    read_provenance,
    stamp_provenance,
)
from tests.unit.test_pr01_eval_cache_parity import (
    _build_parity_fixture_arrays,
    _make_parity_config,
    _make_parity_module,
)


@pytest.fixture(autouse=True)
def _fresh_process_state():
    """Each test starts like a new process: no memoised weights hash, no warned files."""
    provenance._WEIGHTS_DIGESTS.clear()
    provenance._WARNED.clear()
    yield


class _Run:
    """One cached test volume: config, weights file and counters for model and decode calls."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.raw_aff, _, self.gt = _build_parity_fixture_arrays()
        data_dir = tmp_path / "data"
        self.out_dir = tmp_path / "results"
        data_dir.mkdir()
        self.out_dir.mkdir()
        self.image_path = data_dir / "sample_vol.h5"
        self.label_path = data_dir / "sample_vol_label.h5"
        write_hdf5(str(self.image_path), np.zeros((5, 5, 5), dtype=np.float32), dataset="main")
        write_hdf5(str(self.label_path), self.gt, dataset="main")
        self.weights = tmp_path / "weights.ckpt"
        self.weights.write_bytes(b"a" * 64)

        self.cfg = _make_parity_config(self.out_dir, self.image_path, self.label_path)
        self.cfg.model.external_weights_path = str(self.weights)
        self.cfg.evaluation.enabled = False

        self.decode_calls = 0
        from connectomics.runtime import test_stages

        real_decode = test_stages.run_decoding_stage

        def counting_decode(*args, **kwargs):
            self.decode_calls += 1
            return real_decode(*args, **kwargs)

        monkeypatch.setattr(test_stages, "run_decoding_stage", counting_decode)

    @property
    def raw_file(self) -> Path:
        return (
            self.out_dir
            / "sample_vol"
            / intermediate_prediction_cache_suffix(self.cfg, checkpoint_path=str(self.weights))
        )

    @property
    def final_file(self) -> Path:
        return (
            self.out_dir
            / "sample_vol"
            / final_prediction_output_tag(self.cfg, checkpoint_path=str(self.weights))
        )

    def step(self, cfg: Config | None = None) -> tuple[int, int]:
        """Run one test step; return ``(model calls, decode calls)`` it made."""
        cfg = self.cfg if cfg is None else cfg
        module = _make_parity_module(cfg, self.raw_aff)
        batch = {
            "image": torch.zeros((1, 1, 5, 5, 5), dtype=torch.float32),
            "label": torch.from_numpy(self.gt[np.newaxis, ...]),
            "image_meta_dict": [{"filename_or_obj": str(self.image_path)}],
        }
        decodes_before = self.decode_calls
        run_test_step(module, batch, batch_idx=0)
        return module._inference_manager.predict_calls, self.decode_calls - decodes_before

    def replace_weights(self) -> None:
        """Overwrite the weights in place: same path, same size, different bytes."""
        self.weights.write_bytes(b"b" * 64)
        provenance._WEIGHTS_DIGESTS.clear()  # a later run is a new process


@pytest.fixture
def run(tmp_path, monkeypatch) -> _Run:
    return _Run(tmp_path, monkeypatch)


def test_writers_stamp_raw_and_final_artifacts(run):
    assert run.step() == (1, 1)

    weights = str(run.weights)
    assert read_provenance(run.raw_file) == (
        raw_provenance(run.cfg, checkpoint_path=weights).json,
        raw_provenance(run.cfg, checkpoint_path=weights).digest,
    )
    assert read_provenance(run.final_file)[1] == final_provenance(run.cfg).digest


def test_unchanged_rerun_hits_final_cache(run):
    run.step()
    assert run.step() == (0, 0)
    assert cache_resolver.has_cached_predictions_in_output_dir(run.cfg, "test")


def test_replaced_weights_miss_both_caches_and_rerun_inference(run, caplog):
    run.step()
    raw_name, final_name = run.raw_file.name, run.final_file.name
    old_digest = read_provenance(run.raw_file)[1]

    run.replace_weights()
    assert (run.raw_file.name, run.final_file.name) == (raw_name, final_name)
    with caplog.at_level(logging.WARNING):
        # Dispatch must build the real model, not the prediction-replay module.
        assert not cache_resolver.has_cached_predictions_in_output_dir(run.cfg, "test")
        assert run.step() == (1, 1)
    assert "weights.sha256" in caplog.text
    assert read_provenance(run.raw_file)[1] != old_digest
    assert run.step() == (0, 0)


def test_changed_postprocessing_decodes_again_without_the_model(run):
    run.step()
    final_name = run.final_file.name
    assert len(np.unique(read_volume(str(run.final_file)))) == 3  # background + 2 objects

    run.cfg.decoding.postprocessing.instance_cc3d = {"connectivity": 6, "min_size": 1}
    assert run.final_file.name == final_name  # the file name alone cannot tell them apart
    assert run.step() == (0, 1)
    assert len(np.unique(read_volume(str(run.final_file)))) == 4  # the dust voxel survives
    assert run.step() == (0, 0)


def test_cache_only_execution_decodes_again_after_a_postprocessing_change(run):
    run.step()
    run.cfg.decoding.postprocessing.instance_cc3d = {"connectivity": 6, "min_size": 1}

    # The stale final file leaves a raw cache to decode: not finished, so replay runs.
    assert cache_resolver.try_cache_only_test_execution(run.cfg, "test") is False
    module = PredictionReplayModule(run.cfg)
    attach_test_runner(module)
    batch = {
        "image": torch.zeros((1, 1, 5, 5, 5), dtype=torch.float32),
        "image_meta_dict": [{"filename_or_obj": str(run.image_path)}],
    }
    datamodule = SimpleNamespace(setup=lambda _stage: None, test_dataloader=lambda: [batch])
    assert run_prediction_replay(module, datamodule) == {}
    assert len(np.unique(read_volume(str(run.final_file)))) == 4
    assert read_provenance(run.final_file)[1] == final_provenance(run.cfg).digest


def test_changed_window_is_a_raw_cache_miss(run):
    run.step()
    run.cfg.inference.window.overlap = 0.25
    assert run.step() == (1, 1)


def test_legacy_cache_without_provenance_is_accepted_with_a_warning(run, caplog):
    run.step()
    for path in (run.raw_file, run.final_file):
        with h5py.File(path, "r+") as handle:
            del handle["main"].attrs[PROVENANCE_ATTR]
            del handle["main"].attrs[PROVENANCE_DIGEST_ATTR]

    with caplog.at_level(logging.WARNING):
        assert run.step() == (0, 0)
        run.final_file.unlink()
        assert run.step() == (0, 1)
        run.final_file.unlink()
        run.step()
    unverified = [r for r in caplog.records if "unverified" in r.getMessage()]
    assert [str(run.final_file) in r.getMessage() for r in unverified] == [True, False]


def test_cache_only_run_without_weights_raises_on_a_stale_cache(run):
    run.step()
    run.weights.unlink()
    provenance._WEIGHTS_DIGESTS.clear()

    with pytest.raises(StaleCacheError, match="weights.sha256"):
        cache_resolver.try_cache_only_test_execution(run.cfg, "test")
    with pytest.raises(StaleCacheError, match="weights.sha256"):
        cache_resolver.has_cached_predictions_in_output_dir(run.cfg, "test")


def test_explicitly_named_prediction_is_used_despite_mismatching_provenance(run):
    run.step()
    explicit = _make_parity_config(
        run.out_dir / "explicit",
        run.image_path,
        run.label_path,
        load_prediction_path=run.raw_file,
    )
    explicit.evaluation.enabled = False
    explicit.inference.prediction_transform.enabled = False  # already applied to the file
    explicit.inference.window.overlap = 0.25
    assert raw_provenance(explicit).digest != read_provenance(run.raw_file)[1]

    assert run.step(explicit) == (0, 1)
    assert cache_resolver.try_cache_only_test_execution(explicit, "test") is False


def test_tuning_cache_discovery_rejects_a_stale_prediction(tmp_path):
    image = tmp_path / "seed101.h5"
    write_hdf5(str(image), np.zeros((5, 5, 5), dtype=np.float32), dataset="main")
    weights = tmp_path / "weights.ckpt"
    weights.write_bytes(b"a" * 64)
    cfg = Config()
    cfg.data.val.image = str(image)
    cfg.model.external_weights_path = str(weights)
    suffix = intermediate_prediction_cache_suffix(cfg, checkpoint_path=str(weights))
    pred_file = tmp_path / "predictions" / "seed101" / suffix
    pred_file.parent.mkdir(parents=True)
    write_hdf5(str(pred_file), np.zeros((3, 5, 5, 5), dtype=np.float32), dataset="main")
    stamp_provenance(pred_file, raw_provenance(cfg, mode="tune"))

    def resolve():
        return _resolve_first_complete_tuning_prediction_cache(
            cfg, [tmp_path / "predictions"], suffix, checkpoint_path=str(weights)
        )[0]

    assert resolve() == tmp_path / "predictions"
    cfg.inference.test_time_augmentation.enabled = True
    cfg.inference.test_time_augmentation.ensemble_mode = "min"
    assert pred_file.name == suffix
    assert resolve() is None


# --------------------------------------------------------------------------- records


def test_record_is_stable_and_ignores_scheduling_fields(tmp_path):
    weights = tmp_path / "w.ckpt"
    weights.write_bytes(b"w")

    def build() -> Config:
        cfg = Config()
        cfg.model.external_weights_path = str(weights)
        cfg.data.test.image = "/data/vol.h5"
        cfg.inference.execution.strategy = "chunked"
        cfg.inference.chunking.output_mode = "raw_prediction"
        cfg.inference.chunking.chunk_size = [8, 8, 8]
        cfg.decoding.steps = [
            DecodeModeConfig(name="decode_affinity_cc", kwargs={"threshold": 0.5})
        ]
        return cfg

    base = raw_provenance(build())
    assert raw_provenance(build()) == base
    assert base.json == raw_provenance(build()).json

    scheduling = build()
    scheduling.inference.window.sw_batch_size = 16
    scheduling.inference.window.distributed_sharding = True
    scheduling.inference.chunking.shard_id = 3
    scheduling.inference.chunking.num_shards = 8
    scheduling.inference.chunking.stitch = "copy"
    scheduling.inference.test_time_augmentation.empty_cache_interval = 1
    scheduling.inference.save_path = "/elsewhere"
    scheduling.inference.save_compression = "lzf"
    scheduling.system.num_gpus = 4
    scheduling.data.test.label = "/data/label.h5"
    scheduling.model.compile = True
    assert raw_provenance(scheduling).digest == base.digest
    assert final_provenance(scheduling).digest == final_provenance(build()).digest

    for change in (
        lambda c: setattr(c.inference.window, "overlap", 0.25),
        lambda c: setattr(c.inference.window, "blending", "constant"),
        lambda c: setattr(c.inference.test_time_augmentation, "enabled", True),
        lambda c: setattr(c.inference.chunking, "halo", [4, 4, 4]),
        lambda c: setattr(c.inference.chunking, "precomputed_affinity_convention", "abiss"),
        lambda c: setattr(c.inference, "save_dtype", "float16"),
        lambda c: setattr(c.inference, "checkpoint_weights", "ema"),
        lambda c: setattr(c.inference.model, "select_channel", [0]),
        lambda c: setattr(c.data.test, "image", "/data/other.h5"),
        lambda c: setattr(c.data.test, "mask", "/data/mask.h5"),
        lambda c: setattr(c.data.image_transform, "normalize", "none"),
        lambda c: setattr(c.data.data_transform, "val_transpose", [2, 1, 0]),
        lambda c: setattr(c.model, "external_weights_key_prefix", "net."),
        lambda c: weights.write_bytes(b"x"),
    ):
        cfg = build()
        change(cfg)
        provenance._WEIGHTS_DIGESTS.clear()
        assert raw_provenance(cfg).digest != base.digest
        weights.write_bytes(b"w")
        provenance._WEIGHTS_DIGESTS.clear()

    decode_only = build()
    decode_only.decoding.steps = [
        DecodeModeConfig(name="decode_affinity_cc", kwargs={"threshold": 0.6})
    ]
    assert raw_provenance(decode_only).digest == base.digest
    assert final_provenance(decode_only).digest != final_provenance(build()).digest


def test_weights_are_hashed_once_per_process(tmp_path, monkeypatch):
    weights = tmp_path / "w.ckpt"
    weights.write_bytes(b"w" * 1024)
    opened: list[str] = []
    real_open = open

    def counting_open(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", counting_open)
    cfg = Config()
    cfg.model.external_weights_path = str(weights)
    for _ in range(3):
        raw_provenance(cfg)
        final_provenance(cfg)
    assert opened.count(str(weights)) == 1


# --------------------------------------------------------------------------- chunk resume


class _DoubleProcessor(ChunkedProcessor):
    def process_chunk(self, chunk_data: np.ndarray, chunk) -> np.ndarray:
        return (chunk_data.astype(np.int32) * 2).astype(np.uint16)


def _write_seg(path: Path, seed: int) -> np.ndarray:
    vol = np.random.default_rng(seed).integers(1, 100, size=(16, 16, 16), dtype=np.uint32)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("main", data=vol)
    return vol


def test_chunked_processor_recomputes_every_block_when_the_output_is_gone(tmp_path):
    vol = _write_seg(tmp_path / "in.h5", seed=1)
    out_path = tmp_path / "out.h5"
    config = ChunkedProcessorConfig(
        input_path=str(tmp_path / "in.h5"),
        output_path=str(out_path),
        chunk_shape=(8, 8, 8),
        parallel=0,
        output_dtype="uint16",
    )
    _DoubleProcessor(config).run()
    done_dir = tmp_path / "out.h5.chunks.done"
    assert len(list(done_dir.glob("*.done"))) == 8

    out_path.unlink()
    _DoubleProcessor(config).run()

    with h5py.File(out_path, "r") as handle:
        np.testing.assert_array_equal(handle["main"][...], (vol * 2).astype(np.uint16))


def test_chunked_processor_markers_are_bound_to_the_input(tmp_path):
    _write_seg(tmp_path / "in.h5", seed=1)
    _write_seg(tmp_path / "other.h5", seed=2)

    def config(input_name: str) -> ChunkedProcessorConfig:
        return ChunkedProcessorConfig(
            input_path=str(tmp_path / input_name),
            output_path=str(tmp_path / "out.h5"),
            chunk_shape=(8, 8, 8),
            parallel=0,
            output_dtype="uint16",
        )

    _DoubleProcessor(config("in.h5")).run()
    with pytest.raises(BlockRunConfigMismatch, match="input_path"):
        _DoubleProcessor(config("other.h5")).run()


def test_chunked_raw_inference_resume_rejects_replaced_weights(tmp_path):
    cfg = Config()
    cfg.data.image_transform.normalize = "none"
    cfg.data.dataloader.patch_size = [3, 3, 3]
    cfg.model.output_size = [3, 3, 3]
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.window.window_size = [3, 3, 3]
    cfg.inference.window.blending = "constant"
    cfg.inference.window.snap_to_edge = True
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.inference.chunking.chunk_size = [2, 4, 7]
    cfg.inference.save_compression = "none"

    image_path = tmp_path / "input.h5"
    write_hdf5(
        str(image_path), np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7), dataset="main"
    )
    weights = tmp_path / "last.ckpt"
    weights.write_bytes(b"a" * 64)
    output_path = tmp_path / "prediction.h5"

    def run() -> Path:
        return run_chunked_prediction_inference(
            cfg,
            lambda x: x + x.mean(dim=(2, 3, 4), keepdim=True),
            str(image_path),
            output_path=output_path,
            device="cpu",
            checkpoint_path=str(weights),
        )

    run()
    expected = raw_provenance(cfg, checkpoint_path=str(weights))
    assert read_provenance(output_path) == (expected.json, expected.digest)
    run()  # unchanged: resumes from the markers

    weights.write_bytes(b"b" * 64)
    provenance._WEIGHTS_DIGESTS.clear()
    with pytest.raises(BlockRunConfigMismatch, match="raw_provenance"):
        run()
