"""Provenance stamps, prediction replay and tuned-parameter replay on the less-travelled paths."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from connectomics.config import Config
from connectomics.config.schema.model import ModelHeadConfig
from connectomics.config.schema.stages import TuneConfig
from connectomics.data.io import write_hdf5
from connectomics.decoding import apply_decode_pipeline, get_decoder, remove_small_instances
from connectomics.inference.stage import run_prediction_inference
from connectomics.runtime import dispatch, test_runner
from connectomics.runtime.cache_resolver import create_decode_only_datamodule
from connectomics.runtime.test_context import PredictionReplayModule
from connectomics.runtime.test_runner import run_prediction_replay
from connectomics.runtime.tune_runner import load_and_apply_best_params, run_tuning
from connectomics.utils import provenance
from connectomics.utils.output_naming import intermediate_prediction_cache_suffix
from connectomics.utils.provenance import (
    ProvenanceRecord,
    raw_provenance,
    read_provenance,
    stamp_provenance,
)
from scripts.stitch_chunked_prediction import stitch, virtual_stitch
from tests.unit.test_pr01_eval_cache_parity import (
    _build_parity_fixture_arrays,
    _make_parity_config,
)


@pytest.fixture(autouse=True)
def _fresh_process_state():
    provenance._WEIGHTS_DIGESTS.clear()
    provenance._WARNED.clear()
    yield


# ------------------------------------------------------------------ 1. unstamped writers


class _StaticManager:
    def __init__(self, cfg: Config, prediction: torch.Tensor):
        self.cfg = cfg
        self.prediction = prediction

    def predict_with_tta(
        self, images, *, mask=None, mask_align_to_image=False, requested_head=None
    ):
        return self.prediction


def test_run_prediction_inference_stamps_the_artifact_it_writes(tmp_path):
    weights = tmp_path / "weights.ckpt"
    weights.write_bytes(b"a" * 64)
    cfg = Config()
    output_path = tmp_path / "raw_prediction.h5"

    run_prediction_inference(
        _StaticManager(cfg, torch.zeros(1, 2, 3, 4, 5)),
        torch.zeros(1, 1, 3, 4, 5),
        output_path=output_path,
        checkpoint_path=weights,
    )

    expected = raw_provenance(cfg, checkpoint_path=weights)
    assert read_provenance(output_path) == (expected.json, expected.digest)


def _write_chunk_store(base: Path, records: list[ProvenanceRecord | None]) -> np.ndarray:
    """Two-chunk store split along z; chunk ``i`` carries ``records[i]`` (``None``: no stamp)."""
    chunks_dir = Path(str(base) + ".chunks")
    chunks_dir.mkdir(parents=True)
    full: np.ndarray = np.arange(2 * 4 * 3 * 3, dtype=np.float32).reshape(2, 4, 3, 3)
    entries = []
    for idx, record in enumerate(records):
        chunk_path = chunks_dir / f"chunk_{idx}.h5"
        write_hdf5(str(chunk_path), full[:, 2 * idx : 2 * idx + 2], dataset="main")
        if record is not None:
            stamp_provenance(chunk_path, record)
        entries.append(
            {
                "key": f"z{idx}",
                "path": chunk_path.name,
                "start_zyx": [2 * idx, 0, 0],
                "stop_zyx": [2 * idx + 2, 3, 3],
            }
        )
    Path(str(base) + ".index.json").write_text(
        json.dumps({"final_shape": [4, 3, 3], "chunks": entries})
    )
    return full


@pytest.mark.parametrize("virtual", [False, True])
def test_stitch_carries_over_the_chunk_provenance(tmp_path, virtual):
    record = raw_provenance(Config())
    base = tmp_path / "prediction.h5"
    full = _write_chunk_store(base, [record, record])

    if virtual:
        virtual_stitch(base, base)
    else:
        stitch(base, slab=2)

    with h5py.File(base, "r") as handle:
        np.testing.assert_array_equal(handle["main"][:], full)
    assert read_provenance(base) == (record.json, record.digest)


@pytest.mark.parametrize("virtual", [False, True])
def test_stitch_refuses_chunks_from_different_runs(tmp_path, virtual):
    other_cfg = Config()
    other_cfg.inference.window.overlap = 0.125
    base = tmp_path / "prediction.h5"
    _write_chunk_store(base, [raw_provenance(Config()), raw_provenance(other_cfg)])

    with pytest.raises(SystemExit, match="provenance"):
        if virtual:
            virtual_stitch(base, base)
        else:
            stitch(base, slab=2)
    assert not base.exists()


def test_stitch_refuses_a_mix_of_stamped_and_unstamped_chunks(tmp_path):
    base = tmp_path / "prediction.h5"
    _write_chunk_store(base, [raw_provenance(Config()), None])

    with pytest.raises(SystemExit, match="provenance"):
        stitch(base, slab=2)


def test_stitch_of_unstamped_chunks_stays_unstamped(tmp_path):
    base = tmp_path / "prediction.h5"
    _write_chunk_store(base, [None, None])

    stitch(base, slab=2)

    assert read_provenance(base) is None


# ------------------------------------------------------------------ 2. tuning without a network


def test_run_tuning_replays_predictions_for_a_module_without_a_network(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.inference.save_cache_suffix = "raw_x1.h5"
    cfg.data.val.image = str(tmp_path / "images" / "volume_0_input.h5")
    cfg.data.val.label = str(tmp_path / "labels" / "volume_0_label.h5")
    for path in (cfg.data.val.image, cfg.data.val.label):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).touch()
    prediction_file = str(tmp_path / "results" / "volume_0_input" / "raw_x1.h5")
    loaded_arrays = {
        prediction_file: np.zeros((3, 4, 4, 4), dtype=np.float32),
        cfg.data.val.label: np.zeros((4, 4, 4), dtype=np.uint16),
    }

    model = PredictionReplayModule(cfg)
    replayed = []

    def _fake_replay(module, datamodule):
        replayed.append((module, datamodule, module._tune_mode))
        Path(prediction_file).parent.mkdir(parents=True, exist_ok=True)
        Path(prediction_file).touch()
        return {}

    class _FakeTuner:
        def __init__(self, cfg, predictions, ground_truth, mask=None):
            pass

        def optimize(self):
            return SimpleNamespace(best_value=0.1, best_params={})

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr(
        "connectomics.training.lightning.create_datamodule",
        lambda cfg, mode="tune": {"mode": mode},
    )
    monkeypatch.setattr("connectomics.data.io.read_volume", lambda path: loaded_arrays[path])
    monkeypatch.setattr("connectomics.runtime.tune_runner.OptunaDecodingTuner", _FakeTuner)
    monkeypatch.setattr(test_runner, "run_prediction_replay", _fake_replay)

    run_tuning(
        model,
        lambda: pytest.fail("a module without a network must not be handed to a Trainer"),
        cfg,
    )

    assert replayed == [(model, {"mode": "tune"}, True)]
    assert model._tune_mode is False


# ------------------------------------------------------------------ 3. tuned postprocessing


def test_tuned_postprocessing_is_replayed_by_the_test_decode(tmp_path):
    raw_aff, _, _ = _build_parity_fixture_arrays()
    cfg = Config()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.decoding.steps = [{"name": "decode_affinity_cc", "kwargs": {"threshold": 0.9}}]
    tuning_dir = tmp_path / "tuning"
    tuning_dir.mkdir()
    (tuning_dir / "best_params.yaml").write_text(
        "\n".join(
            [
                "best_value: 0.1",
                "decoding_function: decode_affinity_cc",
                "decoding_params:",
                "  threshold: 0.5",
                "  backend: cc3d",
                "postprocessing_params:",
                "  thres_small: 4",
                "  mode: background",
            ]
        )
    )

    updated = load_and_apply_best_params(cfg)
    # Applying the same file again must not stack a second postprocessing step.
    updated = load_and_apply_best_params(updated)

    # What a tuning trial scores: the decoder, then remove_small_instances.
    decoded = get_decoder("decode_affinity_cc")([raw_aff], threshold=0.5, backend="cc3d")
    tuned = remove_small_instances(decoded, thres_small=4, mode="background")
    assert len(np.unique(tuned)) < len(np.unique(decoded))  # the dust speck is gone

    replayed = apply_decode_pipeline(raw_aff, updated.decoding.steps)
    np.testing.assert_array_equal(np.squeeze(replayed), tuned)


# ------------------------------------------------------------------ 4. decode-only replay


def _decode_only_run(tmp_path, *, crop_pad):
    _, padded_raw_aff, gt = _build_parity_fixture_arrays()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "results"
    data_dir.mkdir()
    out_dir.mkdir()
    image_path = data_dir / "sample_vol.h5"
    label_path = data_dir / "sample_vol_label.h5"
    prediction_path = data_dir / "external_padded_raw.h5"
    write_hdf5(str(image_path), np.zeros((5, 5, 5), dtype=np.float32), dataset="main")
    write_hdf5(str(label_path), gt, dataset="main")
    write_hdf5(str(prediction_path), padded_raw_aff, dataset="main")
    cfg = _make_parity_config(
        out_dir, image_path, label_path, load_prediction_path=prediction_path, crop_pad=crop_pad
    )
    # The image is read with a 1-voxel context border, which the prediction still carries.
    cfg.data.data_transform.pad_size = [1, 1, 1]
    cfg.data.dataloader.patch_size = [5, 5, 5]
    return cfg, prediction_path


def test_decode_only_replay_crops_the_context_border(tmp_path):
    cfg, prediction_path = _decode_only_run(tmp_path, crop_pad=[1, 1, 1])

    metrics = run_prediction_replay(
        PredictionReplayModule(cfg), create_decode_only_datamodule(cfg, str(prediction_path))
    )

    assert metrics["test_jaccard"] == pytest.approx(1.0)
    assert metrics["test_instance_accuracy"] == pytest.approx(1.0)


def test_decode_only_with_crop_pad_needs_the_test_image(tmp_path):
    cfg, prediction_path = _decode_only_run(tmp_path, crop_pad=[1, 1, 1])
    cfg.data.test.image = None

    with pytest.raises(ValueError, match="data.test.image"):
        create_decode_only_datamodule(cfg, str(prediction_path))


@pytest.mark.parametrize("stamped, expected_transforms", [(False, 1), (True, 0)])
def test_decode_only_does_not_retransform_a_pipeline_written_file(
    tmp_path, monkeypatch, stamped, expected_transforms
):
    cfg, prediction_path = _decode_only_run(tmp_path, crop_pad=[1, 1, 1])
    if stamped:
        stamp_provenance(prediction_path, raw_provenance(cfg))
    calls = []
    monkeypatch.setattr(
        test_runner,
        "apply_prediction_transform",
        lambda _cfg, data: calls.append(1) or data,
    )

    run_prediction_replay(
        PredictionReplayModule(cfg), create_decode_only_datamodule(cfg, str(prediction_path))
    )

    assert len(calls) == expected_transforms


@pytest.mark.parametrize("shard_id, expected_replays", [(0, 1), (1, 0)])
def test_decode_only_shards_leave_the_prediction_to_shard_zero(
    tmp_path, monkeypatch, shard_id, expected_replays
):
    cfg, prediction_path = _decode_only_run(tmp_path, crop_pad=None)
    cfg.data.test.image = None  # no volume list to split: every shard reaches the test stage
    replays = []
    monkeypatch.setattr(
        dispatch, "run_prediction_replay", lambda module, dm: replays.append(module)
    )
    args = SimpleNamespace(
        mode="test", checkpoint=None, shard_id=shard_id, num_shards=2, fast_dev_run=0
    )

    dispatch._run_test(
        args,
        cfg,
        PredictionReplayModule(cfg),
        lambda: pytest.fail("decode-only must not build a Trainer"),
        tmp_path,
        None,
        has_saved_prediction=True,
        saved_prediction_path=str(prediction_path),
    )

    assert len(replays) == expected_replays


# ------------------------------------------------------------------ 5. extra-head records


def _two_head_config(tmp_path) -> Config:
    cfg = Config()
    cfg.model.heads = {
        "aff": ModelHeadConfig(out_channels=3),
        "sdt": ModelHeadConfig(out_channels=1),
    }
    cfg.model.primary_head = "aff"
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.inference.save_backend = "h5"
    return cfg


def test_raw_record_names_the_head_that_was_predicted(tmp_path):
    cfg = _two_head_config(tmp_path)
    sdt_cfg = deepcopy(cfg)
    sdt_cfg.inference.model.head = "sdt"

    assert raw_provenance(cfg, output_head="aff").digest == raw_provenance(cfg).digest
    assert raw_provenance(cfg, output_head="sdt").digest != raw_provenance(cfg).digest
    assert raw_provenance(cfg, output_head="sdt").digest == raw_provenance(sdt_cfg).digest


def test_extra_head_file_is_stamped_with_its_own_head(tmp_path, monkeypatch):
    cfg = _two_head_config(tmp_path)
    sdt_cfg = deepcopy(cfg)
    sdt_cfg.inference.model.head = "sdt"
    sdt_file = Path(cfg.inference.save_path) / "vol" / intermediate_prediction_cache_suffix(sdt_cfg)
    sdt_file.parent.mkdir(parents=True)
    monkeypatch.setattr(
        test_runner,
        "_save_intermediate_prediction_outputs",
        lambda module, data, **_kwargs: write_hdf5(str(sdt_file), data, dataset="main"),
    )

    test_runner._save_raw_predictions(
        SimpleNamespace(cfg=cfg),
        np.zeros((1, 2, 2, 2), dtype=np.float32),
        filenames=["vol"],
        mode="test",
        batch_meta=None,
        output_head="sdt",
    )

    # A later run that asks for this head finds its own record on the file.
    assert read_provenance(sdt_file)[1] == raw_provenance(sdt_cfg).digest
