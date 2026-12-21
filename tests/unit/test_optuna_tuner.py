from __future__ import annotations

import logging
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from connectomics.config import Config
from connectomics.config.schema.decoding import TuningParameterConfig
from connectomics.config.schema.stages import TuneConfig
from connectomics.decoding.tuning.optuna_tuner import OptunaDecodingTuner
from connectomics.decoding.tuning.trial_eval import (
    _evaluate_batch_trial_payload,
    _evaluate_standard_trial_payload,
)
from connectomics.decoding.tuning.worker_ipc import (
    TrialEvaluationTimeoutError,
    _get_trial_process_context,
    _run_trial_payload_with_timeout,
)
from connectomics.runtime.tune_runner import load_and_apply_best_params, run_tuning


class _DummyModel:
    def __init__(self, cfg: Config):
        self.cfg = cfg


class _DummyTrainer:
    def __init__(self, on_test=None):
        self.observed = {}
        self.on_test = on_test

    def test(self, model, datamodule=None, ckpt_path=None):
        inference_cfg = model.cfg.inference
        self.observed = {
            "datamodule": datamodule,
            "ckpt_path": ckpt_path,
            "save_enabled": inference_cfg.save_results,
            "cache_suffix": inference_cfg.save_cache_suffix,
            "output_path": inference_cfg.save_path,
            "decoding": model.cfg.decoding,
            "evaluation_enabled": model.cfg.evaluation.enabled,
        }
        if self.on_test is not None:
            self.on_test()
        return [{"status": "ok"}]


class _FakeStudy:
    best_value = 0.1234
    best_params = {"binary_threshold": 0.5}


class _DummyTrial:
    def __init__(self):
        self.user_attrs = {}

    def set_user_attr(self, key, value):
        self.user_attrs[key] = value


def test_run_tuning_uses_intermediate_only_inference_overrides(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.tune.save_predictions_path = str(tmp_path / "tuning" / "predictions")
    cfg.inference.save_results = False
    cfg.inference.save_cache_suffix = "raw_x1.h5"
    cfg.decoding.steps = [{"name": "decode_semantic", "kwargs": {"threshold": 0.8}}]
    cfg.evaluation.enabled = True
    cfg.data.val.image = str(tmp_path / "images" / "volume_0_input.h5")
    cfg.data.val.label = str(tmp_path / "labels" / "volume_0_label.h5")

    model = _DummyModel(cfg)

    image_file = tmp_path / "images" / "volume_0_input.h5"
    image_file.parent.mkdir(parents=True, exist_ok=True)
    image_file.touch()

    prediction_file = str(tmp_path / "results" / "volume_0_input/raw_x1.h5")
    label_file = str(tmp_path / "labels" / "volume_0_label.h5")
    Path(label_file).parent.mkdir(parents=True, exist_ok=True)
    Path(label_file).touch()
    loaded_arrays = {
        prediction_file: np.zeros((3, 4, 4, 4), dtype=np.float32),
        label_file: np.zeros((4, 4, 4), dtype=np.uint16),
    }
    captured = {}
    trainer = _DummyTrainer(
        on_test=lambda: (
            Path(prediction_file).parent.mkdir(parents=True, exist_ok=True),
            Path(prediction_file).touch(),
        )
    )

    class _FakeTuner:
        def __init__(self, cfg, predictions, ground_truth, mask=None):
            captured["cfg"] = cfg
            captured["predictions"] = predictions
            captured["ground_truth"] = ground_truth
            captured["mask"] = mask

        def optimize(self):
            return _FakeStudy()

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr(
        "connectomics.training.lightning.create_datamodule",
        lambda cfg, mode="tune": {"cfg": cfg, "mode": mode},
    )
    monkeypatch.setattr("connectomics.data.io.read_volume", lambda path: loaded_arrays[path])
    monkeypatch.setattr("connectomics.runtime.tune_runner.OptunaDecodingTuner", _FakeTuner)

    run_tuning(model, trainer, cfg, checkpoint_path="checkpoint.ckpt")

    assert trainer.observed["datamodule"]["mode"] == "tune"
    assert trainer.observed["ckpt_path"] == "checkpoint.ckpt"
    assert trainer.observed["save_enabled"] is True
    assert trainer.observed["output_path"] == str(tmp_path / "results")
    assert trainer.observed["cache_suffix"] == "raw_x1.h5"
    assert trainer.observed["decoding"] is None
    assert trainer.observed["evaluation_enabled"] is False

    assert cfg.inference.save_results is False
    assert cfg.inference.save_path == str(tmp_path / "results")
    assert cfg.inference.save_cache_suffix == "raw_x1.h5"
    assert cfg.decoding.steps == [{"name": "decode_semantic", "kwargs": {"threshold": 0.8}}]
    assert cfg.evaluation.enabled is True

    assert len(captured["predictions"]) == 1
    assert len(captured["ground_truth"]) == 1
    assert captured["mask"] is None


def test_run_tuning_nonzero_rank_waits_for_rank_zero_after_inference(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.tune.save_predictions_path = str(tmp_path / "tuning" / "predictions")
    cfg.data.val.image = str(tmp_path / "images" / "volume_input.h5")
    cfg.data.val.label = str(tmp_path / "labels" / "volume_label.h5")

    image_file = Path(cfg.data.val.image)
    image_file.parent.mkdir(parents=True, exist_ok=True)
    image_file.touch()

    trainer = _DummyTrainer()
    barrier_calls = []
    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr(
        "connectomics.training.lightning.create_datamodule",
        lambda cfg, mode="tune": {"cfg": cfg, "mode": mode},
    )
    monkeypatch.setattr(
        "connectomics.runtime.tune_runner._distributed_barrier_rank",
        lambda: barrier_calls.append(True) or 1,
    )
    monkeypatch.setattr(
        "connectomics.runtime.tune_runner.OptunaDecodingTuner",
        lambda *args, **kwargs: pytest.fail("nonzero rank must not run Optuna"),
    )

    run_tuning(_DummyModel(cfg), trainer, cfg, checkpoint_path="checkpoint.ckpt")

    assert trainer.observed["datamodule"]["mode"] == "tune"
    assert len(barrier_calls) == 2


def test_run_tuning_ignores_stale_test_prediction_cache_when_tuning(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.tune.save_predictions_path = str(tmp_path / "tuning" / "predictions")
    cfg.data.val.image = str(tmp_path / "images" / "train-input.tif")
    cfg.data.val.label = str(tmp_path / "labels" / "train-labels.h5")

    model = _DummyModel(cfg)

    image_file = tmp_path / "images" / "train-input.tif"
    image_file.parent.mkdir(parents=True, exist_ok=True)
    image_file.touch()

    stale_prediction_file = tmp_path / "results" / "test-input_z29/raw_x1.h5"
    stale_prediction_file.parent.mkdir(parents=True, exist_ok=True)
    stale_prediction_file.touch()

    expected_prediction_file = tmp_path / "results" / "train-input/raw_x1.h5"
    expected_prediction_file.parent.mkdir(parents=True, exist_ok=True)
    label_file = tmp_path / "labels" / "train-labels.h5"
    label_file.parent.mkdir(parents=True, exist_ok=True)
    label_file.touch()

    stale_prediction = np.ones((3, 4, 4, 4), dtype=np.float32)
    expected_prediction = np.full((3, 4, 4, 4), 7.0, dtype=np.float32)
    loaded_arrays = {
        str(stale_prediction_file): stale_prediction,
        str(expected_prediction_file): expected_prediction,
        str(label_file): np.zeros((4, 4, 4), dtype=np.uint16),
    }
    captured = {}
    trainer = _DummyTrainer(on_test=lambda: expected_prediction_file.touch())

    class _FakeTuner:
        def __init__(self, cfg, predictions, ground_truth, mask=None):
            captured["predictions"] = predictions
            captured["ground_truth"] = ground_truth

        def optimize(self):
            return _FakeStudy()

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr(
        "connectomics.training.lightning.create_datamodule",
        lambda cfg, mode="tune": {"cfg": cfg, "mode": mode},
    )
    monkeypatch.setattr("connectomics.data.io.read_volume", lambda path: loaded_arrays[path])
    monkeypatch.setattr("connectomics.runtime.tune_runner.OptunaDecodingTuner", _FakeTuner)

    run_tuning(model, trainer, cfg, checkpoint_path="checkpoint.ckpt")

    assert trainer.observed["datamodule"]["mode"] == "tune"
    assert len(captured["predictions"]) == 1
    assert np.array_equal(captured["predictions"][0], expected_prediction)
    assert len(captured["ground_truth"]) == 1


def test_run_tuning_uses_result_prediction_cache_when_tuning_folder_missing(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.tune.save_predictions_path = str(tmp_path / "tuning" / "predictions")
    cfg.data.val.image = str(tmp_path / "images" / "train-input.tif")
    cfg.data.val.label = str(tmp_path / "labels" / "train-labels.h5")

    image_file = tmp_path / "images" / "train-input.tif"
    image_file.parent.mkdir(parents=True, exist_ok=True)
    image_file.touch()

    result_prediction_file = tmp_path / "results" / "train-input/raw_x1.h5"
    result_prediction_file.parent.mkdir(parents=True, exist_ok=True)
    result_prediction_file.touch()
    label_file = tmp_path / "labels" / "train-labels.h5"
    label_file.parent.mkdir(parents=True, exist_ok=True)
    label_file.touch()

    expected_prediction = np.full((3, 4, 4, 4), 3.0, dtype=np.float32)
    loaded_arrays = {
        str(result_prediction_file): expected_prediction,
        str(label_file): np.zeros((4, 4, 4), dtype=np.uint16),
    }
    captured = {}

    class _FakeTuner:
        def __init__(self, cfg, predictions, ground_truth, mask=None):
            captured["predictions"] = predictions
            captured["ground_truth"] = ground_truth

        def optimize(self):
            return _FakeStudy()

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr("connectomics.data.io.read_volume", lambda path: loaded_arrays[str(path)])
    monkeypatch.setattr("connectomics.runtime.tune_runner.OptunaDecodingTuner", _FakeTuner)

    run_tuning(
        None,
        lambda: pytest.fail("fallback cache should skip inference"),
        cfg,
        checkpoint_path="checkpoint.ckpt",
    )

    assert len(captured["predictions"]) == 1
    assert np.array_equal(captured["predictions"][0], expected_prediction)
    assert len(captured["ground_truth"]) == 1


def test_run_tuning_crops_model_minimum_size_padding_to_label_shape(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.tune.save_predictions_path = str(tmp_path / "tuning" / "predictions")
    cfg.data.dataloader.patch_size = [4, 2, 2]
    cfg.data.val.image = str(tmp_path / "images" / "train-input.h5")
    cfg.data.val.label = str(tmp_path / "labels" / "train-labels.h5")

    image_file = Path(cfg.data.val.image)
    image_file.parent.mkdir(parents=True, exist_ok=True)
    image_file.touch()
    prediction_file = tmp_path / "results" / "train-input" / "raw_x1.h5"
    prediction_file.parent.mkdir(parents=True, exist_ok=True)
    prediction_file.touch()
    label_file = Path(cfg.data.val.label)
    label_file.parent.mkdir(parents=True, exist_ok=True)
    label_file.touch()

    loaded_arrays = {
        str(prediction_file): np.arange(3 * 4 * 3 * 3, dtype=np.float32).reshape(3, 4, 3, 3),
        str(label_file): np.zeros((2, 3, 3), dtype=np.uint16),
    }
    captured = {}

    class _FakeTuner:
        def __init__(self, cfg, predictions, ground_truth, mask=None):
            captured["predictions"] = predictions

        def optimize(self):
            return _FakeStudy()

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr("connectomics.data.io.read_volume", lambda path: loaded_arrays[str(path)])
    monkeypatch.setattr("connectomics.runtime.tune_runner.OptunaDecodingTuner", _FakeTuner)

    run_tuning(None, lambda: pytest.fail("cache should skip inference"), cfg)

    expected = loaded_arrays[str(prediction_file)][:, 1:3]
    assert np.array_equal(captured["predictions"][0], expected)


def test_run_tuning_uses_checkpoint_test_prediction_cache(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tune = TuneConfig()
    run_dir = tmp_path / "outputs" / "nisb_base_banis" / "20260427_095218"
    cfg.tune.save_path = str(run_dir / "tune_step=00050000")
    cfg.tune.save_predictions_path = str(run_dir / "tune_step=00050000" / "predictions")
    cfg.inference.save_path = cfg.tune.save_predictions_path
    cfg.data.val.image = str(tmp_path / "images" / "train-input.tif")
    cfg.data.val.label = str(tmp_path / "labels" / "train-labels.h5")

    ckpt_path = run_dir / "checkpoints" / "step=00050000.ckpt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.touch()

    image_file = tmp_path / "images" / "train-input.tif"
    image_file.parent.mkdir(parents=True, exist_ok=True)
    image_file.touch()

    test_prediction_file = run_dir / "test_step=00050000" / "train-input" / "raw_x1.h5"
    test_prediction_file.parent.mkdir(parents=True, exist_ok=True)
    test_prediction_file.touch()
    label_file = tmp_path / "labels" / "train-labels.h5"
    label_file.parent.mkdir(parents=True, exist_ok=True)
    label_file.touch()

    expected_prediction = np.full((3, 4, 4, 4), 5.0, dtype=np.float32)
    loaded_arrays = {
        str(test_prediction_file): expected_prediction,
        str(label_file): np.zeros((4, 4, 4), dtype=np.uint16),
    }
    captured = {}

    class _FakeTuner:
        def __init__(self, cfg, predictions, ground_truth, mask=None):
            captured["predictions"] = predictions
            captured["ground_truth"] = ground_truth

        def optimize(self):
            return _FakeStudy()

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr("connectomics.data.io.read_volume", lambda path: loaded_arrays[str(path)])
    monkeypatch.setattr("connectomics.runtime.tune_runner.OptunaDecodingTuner", _FakeTuner)

    run_tuning(
        None,
        lambda: pytest.fail("checkpoint test cache should skip inference"),
        cfg,
        checkpoint_path=str(ckpt_path),
    )

    assert len(captured["predictions"]) == 1
    assert np.array_equal(captured["predictions"][0], expected_prediction)
    assert len(captured["ground_truth"]) == 1


def test_run_tuning_prefers_tuning_prediction_cache_over_result_cache(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.tune.save_predictions_path = str(tmp_path / "tuning" / "predictions")
    cfg.data.val.image = str(tmp_path / "images" / "train-input.tif")
    cfg.data.val.label = str(tmp_path / "labels" / "train-labels.h5")

    image_file = tmp_path / "images" / "train-input.tif"
    image_file.parent.mkdir(parents=True, exist_ok=True)
    image_file.touch()

    result_prediction_file = tmp_path / "results" / "train-input/raw_x1.h5"
    result_prediction_file.parent.mkdir(parents=True, exist_ok=True)
    result_prediction_file.touch()
    tuning_prediction_file = tmp_path / "tuning" / "predictions" / "train-input/raw_x1.h5"
    tuning_prediction_file.parent.mkdir(parents=True, exist_ok=True)
    tuning_prediction_file.touch()
    label_file = tmp_path / "labels" / "train-labels.h5"
    label_file.parent.mkdir(parents=True, exist_ok=True)
    label_file.touch()

    result_prediction = np.full((3, 4, 4, 4), 3.0, dtype=np.float32)
    tuning_prediction = np.full((3, 4, 4, 4), 9.0, dtype=np.float32)
    loaded_arrays = {
        str(result_prediction_file): result_prediction,
        str(tuning_prediction_file): tuning_prediction,
        str(label_file): np.zeros((4, 4, 4), dtype=np.uint16),
    }
    captured = {}

    class _FakeTuner:
        def __init__(self, cfg, predictions, ground_truth, mask=None):
            captured["predictions"] = predictions
            captured["ground_truth"] = ground_truth

        def optimize(self):
            return _FakeStudy()

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr("connectomics.data.io.read_volume", lambda path: loaded_arrays[str(path)])
    monkeypatch.setattr("connectomics.runtime.tune_runner.OptunaDecodingTuner", _FakeTuner)

    run_tuning(
        None,
        lambda: pytest.fail("complete tuning cache should skip inference"),
        cfg,
        checkpoint_path="checkpoint.ckpt",
    )

    assert len(captured["predictions"]) == 1
    assert np.array_equal(captured["predictions"][0], tuning_prediction)
    assert len(captured["ground_truth"]) == 1


def test_run_tuning_requires_val_labels_in_tune_mode(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.data.val.image = str(tmp_path / "images" / "val_input.h5")
    cfg.data.test.label = str(tmp_path / "labels" / "test_*.h5")

    image_file = tmp_path / "images" / "val_input.h5"
    image_file.parent.mkdir(parents=True, exist_ok=True)
    image_file.touch()
    expected_prediction_file = tmp_path / "results" / "val_input/raw_x1.h5"

    model = _DummyModel(cfg)
    trainer = _DummyTrainer(
        on_test=lambda: (
            expected_prediction_file.parent.mkdir(parents=True, exist_ok=True),
            expected_prediction_file.touch(),
        )
    )

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr(
        "connectomics.training.lightning.create_datamodule",
        lambda cfg, mode="tune": {"cfg": cfg, "mode": mode},
    )
    monkeypatch.setattr(
        "connectomics.data.io.read_volume",
        lambda path: np.zeros((3, 4, 4, 4), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="Missing data.val.label in configuration"):
        run_tuning(model, trainer, cfg, checkpoint_path="checkpoint.ckpt")


def test_run_tuning_logs_existing_best_params_yaml(monkeypatch, tmp_path, caplog):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")

    tuning_dir = tmp_path / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    best_params_file = tuning_dir / "best_params_raw_x1.yaml"
    best_params_file.write_text(
        "best_trial: 7\nbest_value: 0.1234\ndecoding_function: decode_waterz\n"
    )

    model = _DummyModel(cfg)
    trainer = _DummyTrainer()

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)

    with caplog.at_level(logging.INFO):
        run_tuning(model, trainer, cfg, checkpoint_path="checkpoint.ckpt")

    assert "BEST PARAMETERS" in caplog.text
    assert str(best_params_file) in caplog.text
    assert "best_trial: 7" in caplog.text
    assert "decode_waterz" in caplog.text
    assert trainer.observed == {}


def test_run_tuning_ignores_nonfinite_existing_best_params(monkeypatch, tmp_path, caplog):
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.data.val.image = str(tmp_path / "images" / "val_input.h5")
    cfg.data.val.label = str(tmp_path / "labels" / "val_label.h5")

    image_file = tmp_path / "images" / "val_input.h5"
    image_file.parent.mkdir(parents=True, exist_ok=True)
    image_file.touch()
    prediction_file = tmp_path / "results" / "val_input" / "raw_x1.h5"
    prediction_file.parent.mkdir(parents=True, exist_ok=True)
    prediction_file.touch()
    label_file = tmp_path / "labels" / "val_label.h5"
    label_file.parent.mkdir(parents=True, exist_ok=True)
    label_file.touch()

    tuning_dir = tmp_path / "tuning" / "val_input"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    (tuning_dir / "best_params_raw_x1.yaml").write_text(
        "best_trial: 1\nbest_value: inf\ndecoding_function: decode_waterz\n"
    )

    loaded_arrays = {
        str(prediction_file): np.zeros((3, 4, 4, 4), dtype=np.float32),
        str(label_file): np.ones((4, 4, 4), dtype=np.uint16),
    }
    captured = {}

    class _FakeTuner:
        def __init__(self, cfg, predictions, ground_truth, mask=None):
            captured["predictions"] = predictions
            captured["ground_truth"] = ground_truth

        def optimize(self):
            return _FakeStudy()

    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)
    monkeypatch.setattr("connectomics.data.io.read_volume", lambda path: loaded_arrays[str(path)])
    monkeypatch.setattr("connectomics.runtime.tune_runner.OptunaDecodingTuner", _FakeTuner)

    with caplog.at_level(logging.WARNING):
        run_tuning(
            None,
            lambda: pytest.fail("prediction cache should skip inference"),
            cfg,
            checkpoint_path="checkpoint.ckpt",
        )

    assert "best_value is non-finite" in caplog.text
    assert len(captured["predictions"]) == 1
    assert len(captured["ground_truth"]) == 1


def test_load_and_apply_best_params_prefers_checkpoint_aware_file(tmp_path):
    cfg = Config()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.decoding.steps = [{"name": "decode_waterz", "kwargs": {"thresholds": 0.4}}]

    tuning_dir = tmp_path / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    best_params_file = tuning_dir / "best_params_raw_x1.yaml"
    best_params_file.write_text(
        "\n".join(
            [
                "best_trial: 1",
                "best_value: 0.12",
                "decoding_function: decode_waterz",
                "decoding_params:",
                "  thresholds: 0.5",
                "  dust_merge: false",
            ]
        )
    )

    updated = load_and_apply_best_params(cfg, checkpoint_path="checkpoint.ckpt")

    assert updated.decoding.steps[0]["kwargs"]["thresholds"] == 0.5
    assert updated.decoding.steps[0]["kwargs"]["dust_merge"] is False


def test_load_and_apply_best_params_falls_back_to_legacy_filename(tmp_path):
    cfg = Config()
    cfg.inference.save_path = str(tmp_path / "results")
    cfg.decoding.steps = [{"name": "decode_waterz", "kwargs": {"thresholds": 0.4}}]

    tuning_dir = tmp_path / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    legacy_file = tuning_dir / "best_params.yaml"
    legacy_file.write_text(
        "\n".join(
            [
                "best_trial: 2",
                "best_value: 0.08",
                "decoding_function: decode_waterz",
                "decoding_params:",
                "  thresholds: 0.6",
            ]
        )
    )

    updated = load_and_apply_best_params(cfg, checkpoint_path="checkpoint.ckpt")

    assert updated.decoding.steps[0]["kwargs"]["thresholds"] == 0.6


def test_standard_trial_payload_applies_spatial_transpose():
    captured = {}

    # Registry decoders follow the graph-op contract: they receive a *list* of
    # input arrays (see connectomics/decoding/graph.py: ``op(op_inputs, ...)``).
    def _fake_decoder(inputs, **_kwargs):
        predictions = inputs[0]
        captured["shape"] = predictions.shape
        return np.ones(predictions.shape[1:], dtype=np.uint64)

    result = _evaluate_standard_trial_payload(
        decoder_fn=_fake_decoder,
        predictions_list=[np.zeros((3, 2, 3, 4), dtype=np.float32)],
        ground_truth_list=[np.ones((2, 3, 4), dtype=np.uint16)],
        mask_list=None,
        decoding_params={"spatial_transpose": [2, 1, 0]},
        postproc_params=None,
        metric_name="adapted_rand",
    )

    assert captured["shape"] == (3, 4, 3, 2)
    assert result["avg_metric"] == 0.0


def test_batch_trial_payload_applies_spatial_transpose():
    captured = {}

    def _fake_decoder(inputs, **_kwargs):
        predictions = inputs[0]
        captured["shape"] = predictions.shape
        return {0.3: np.ones(predictions.shape[1:], dtype=np.uint64)}

    result = _evaluate_batch_trial_payload(
        decoder_fn=_fake_decoder,
        predictions_list=[np.zeros((3, 2, 3, 4), dtype=np.float32)],
        ground_truth_list=[np.ones((2, 3, 4), dtype=np.uint16)],
        mask_list=None,
        batch_params={"spatial_transpose": [2, 1, 0]},
        postproc_params=None,
        metric_name="adapted_rand",
        direction="minimize",
        candidate_values=[0.3],
    )

    assert captured["shape"] == (3, 4, 3, 2)
    assert result["best_metric"] == 0.0
    assert result["best_candidate"] == 0.3


def test_standard_trial_payload_decodes_multichannel_affinity_via_registry():
    """Regression: a real registry decoder must receive the (C, *spatial) array
    as one graph input, not have its channel axis read as the input count.

    Before the fix the tuner called ``decoder_fn(predictions, ...)`` with the
    bare array, so the graph-op wrapper saw ``len(inputs) == C`` and raised
    ``Unary decoder 'decode_affinity_cc' expects exactly one input, got 3``.
    """
    from connectomics.decoding.registry import get_decoder

    rng = np.random.default_rng(0)
    pred = rng.random((3, 6, 6, 6), dtype=np.float32).astype(np.float16)

    result = _evaluate_standard_trial_payload(
        decoder_fn=get_decoder("decode_affinity_cc"),
        predictions_list=[pred],
        ground_truth_list=[np.ones((6, 6, 6), dtype=np.uint16)],
        mask_list=None,
        decoding_params={"threshold": 0.5, "backend": "numba", "edge_offset": 0},
        postproc_params=None,
        metric_name="adapted_rand",
    )

    assert np.isfinite(result["avg_metric"])


def test_spawned_trial_payload_resolves_decoder_by_registry_name(monkeypatch):
    import multiprocessing as mp

    rng = np.random.default_rng(1)
    payload = {
        "decoder_fn_name": "decode_affinity_cc",
        "predictions_list": [rng.random((3, 4, 4, 4), dtype=np.float32)],
        "ground_truth_list": [np.ones((4, 4, 4), dtype=np.uint16)],
        "mask_list": None,
        "decoding_params": {"threshold": 0.5, "backend": "numba", "edge_offset": 0},
        "postproc_params": None,
        "metric_name": "adapted_rand",
        "nerl_context": None,
    }
    monkeypatch.setattr(
        "connectomics.decoding.tuning.worker_ipc._get_trial_process_context",
        lambda: mp.get_context("spawn"),
    )

    result = _run_trial_payload_with_timeout("standard", payload, timeout_sec=60)

    assert np.isfinite(result["avg_metric"])


def test_trial_result_larger_than_pipe_buffer_is_not_a_timeout(monkeypatch):
    # The child blocks in send() until the parent reads, so the parent must read
    # before it joins.
    monkeypatch.setattr(
        "connectomics.decoding.tuning.worker_ipc._get_trial_process_context",
        lambda: mp.get_context("fork"),
    )
    monkeypatch.setattr(
        "connectomics.decoding.tuning.worker_ipc._execute_trial_payload",
        lambda _kind, _payload: {"blob": "x" * 2_000_000},
    )

    result = _run_trial_payload_with_timeout("standard", {}, timeout_sec=10)

    assert len(result["blob"]) == 2_000_000


def test_trial_worker_that_dies_without_result_is_reported(monkeypatch):
    monkeypatch.setattr(
        "connectomics.decoding.tuning.worker_ipc._get_trial_process_context",
        lambda: mp.get_context("fork"),
    )
    monkeypatch.setattr(
        "connectomics.decoding.tuning.worker_ipc._execute_trial_payload",
        lambda _kind, _payload: os._exit(3),
    )

    with pytest.raises(RuntimeError, match="without returning a result"):
        _run_trial_payload_with_timeout("standard", {}, timeout_sec=10)


def test_objective_returns_bad_value_when_standard_trial_times_out(monkeypatch):
    pytest.importorskip("optuna")
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.tune.trial_timeout = 12
    assert cfg.tune is not None
    cfg.tune.parameter_space.decoding.function_name = "decode_instance_binary_contour_distance"

    tuner = OptunaDecodingTuner(
        cfg=cfg,
        predictions=np.zeros((3, 4, 4, 4), dtype=np.float32),
        ground_truth=np.zeros((4, 4, 4), dtype=np.uint16),
    )

    def _raise_timeout(_evaluation_kind, _payload):
        raise TrialEvaluationTimeoutError("standard evaluation exceeded timeout")

    monkeypatch.setattr(tuner, "_execute_evaluation", _raise_timeout)

    trial = _DummyTrial()
    result = tuner._objective(trial)

    assert result == float("inf")
    assert trial.user_attrs["timed_out"] is True
    assert trial.user_attrs["timeout_stage"] == "standard"
    assert trial.user_attrs["trial_timeout"] == 12.0


def test_objective_returns_bad_value_when_waterz_batch_trial_times_out(monkeypatch):
    pytest.importorskip("optuna")
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.tune.trial_timeout = 30
    cfg.tune.parameter_space.decoding.function_name = "decode_waterz"
    cfg.tune.parameter_space.decoding.defaults = {
        "thresholds": 0.4,
        "merge_function": "aff85_his256",
        "aff_threshold": [0.001, 0.999],
    }
    cfg.tune.parameter_space.decoding.parameters = {
        "thresholds": TuningParameterConfig(type="float", range=[0.1, 0.2], step=0.1)
    }

    tuner = OptunaDecodingTuner(
        cfg=cfg,
        predictions=np.zeros((3, 4, 4, 4), dtype=np.float32),
        ground_truth=np.zeros((4, 4, 4), dtype=np.uint16),
    )
    assert tuner._waterz_batch_enabled is True

    def _raise_timeout(_evaluation_kind, _payload):
        raise TrialEvaluationTimeoutError("waterz batch exceeded timeout")

    monkeypatch.setattr(tuner, "_execute_evaluation", _raise_timeout)

    trial = _DummyTrial()
    result = tuner._objective(trial)

    assert result == float("inf")
    assert trial.user_attrs["timed_out"] is True
    assert trial.user_attrs["timeout_stage"] == "waterz_batch"
    assert trial.user_attrs["trial_timeout"] == 30.0


def test_save_results_persists_best_waterz_batch_threshold(tmp_path):
    pytest.importorskip("optuna")
    cfg = Config()
    cfg.tune = TuneConfig()
    cfg.tune.save_path = str(tmp_path)
    cfg.tune.save_study = False
    cfg.tune.parameter_space.decoding.function_name = "decode_waterz"
    cfg.tune.parameter_space.decoding.defaults = {
        "thresholds": 0.5,
        "merge_function": "aff50_his256",
        "aff_threshold": [0.1, 1.0],
    }
    cfg.tune.parameter_space.decoding.parameters = {
        "thresholds": TuningParameterConfig(type="float", range=[0.1, 0.9], step=0.1)
    }

    tuner = OptunaDecodingTuner(
        cfg=cfg,
        predictions=np.zeros((3, 4, 4, 4), dtype=np.float32),
        ground_truth=np.zeros((4, 4, 4), dtype=np.uint16),
    )

    class _BestTrial:
        number = 16
        user_attrs = {
            "best_threshold": 0.7,
            "precision": 0.98,
            "recall": 0.91,
        }

    class _Study:
        best_trial = _BestTrial()
        best_value = 0.05
        best_params = {}

    tuner._save_results(_Study())

    best_params_file = next(tmp_path.glob("best_params*.yaml"))
    saved = OmegaConf.load(best_params_file)
    assert saved.decoding_params.thresholds == 0.7


def test_get_trial_process_context_prefers_spawn_after_cuda_init(monkeypatch):
    observed = []

    class _DummyContext:
        pass

    def _fake_get_context(method=None):
        observed.append(method)
        if method == "spawn":
            return _DummyContext()
        raise ValueError(f"unsupported: {method}")

    monkeypatch.setattr(
        "torch.cuda.is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "torch.cuda.is_initialized",
        lambda: True,
    )
    monkeypatch.setattr("connectomics.decoding.tuning.worker_ipc.mp.get_context", _fake_get_context)

    ctx = _get_trial_process_context()

    assert isinstance(ctx, _DummyContext)
    assert observed == ["spawn"]


def test_get_trial_process_context_prefers_fork_without_cuda_init(monkeypatch):
    observed = []

    class _DummyContext:
        pass

    def _fake_get_context(method=None):
        observed.append(method)
        if method == "fork":
            return _DummyContext()
        raise ValueError(f"unsupported: {method}")

    monkeypatch.setattr(
        "torch.cuda.is_available",
        lambda: False,
    )
    monkeypatch.setattr(
        "torch.cuda.is_initialized",
        lambda: False,
    )
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)
    monkeypatch.setattr("connectomics.decoding.tuning.worker_ipc.mp.get_context", _fake_get_context)

    ctx = _get_trial_process_context()

    assert isinstance(ctx, _DummyContext)
    assert observed == ["fork"]


def test_get_trial_process_context_prefers_spawn_with_mps(monkeypatch):
    observed = []

    class _DummyContext:
        pass

    def _fake_get_context(method=None):
        observed.append(method)
        if method == "spawn":
            return _DummyContext()
        raise ValueError(f"unsupported: {method}")

    monkeypatch.setattr(
        "torch.cuda.is_available",
        lambda: False,
    )
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setattr("connectomics.decoding.tuning.worker_ipc.mp.get_context", _fake_get_context)

    ctx = _get_trial_process_context()

    assert isinstance(ctx, _DummyContext)
    assert observed == ["spawn"]


def _load_tune_config(tmp_path, tune_yaml: str) -> Config:
    """Load a tune section through ``load_config``, the path a user's YAML takes."""
    from connectomics.config import load_config

    config_yaml = tmp_path / "tune.yaml"
    body = "\n".join(f"  {line}" for line in tune_yaml.strip().splitlines())
    config_yaml.write_text("tune:\n" + body + "\n")
    cfg = load_config(config_yaml)
    assert cfg.tune is not None
    cfg.tune.parameter_space.decoding.function_name = "decode_instance_binary_contour_distance"
    return cfg


def _make_tuner(cfg: Config) -> OptunaDecodingTuner:
    return OptunaDecodingTuner(
        cfg=cfg,
        predictions=np.zeros((3, 4, 4, 4), dtype=np.float32),
        ground_truth=np.zeros((4, 4, 4), dtype=np.uint16),
    )


class _RecordingStudy:
    best_value = 0.1

    def __init__(self):
        self.optimize_kwargs = None

    def get_trials(self, **_kwargs):
        return []

    def enqueue_trial(self, _params):
        pass

    def optimize(self, _objective, **kwargs):
        self.optimize_kwargs = kwargs


def test_pruner_enabled_in_yaml_creates_the_configured_pruner(tmp_path):
    optuna = pytest.importorskip("optuna")
    cfg = _load_tune_config(
        tmp_path,
        """
pruner:
  enabled: true
  name: Median
  kwargs:
    n_startup_trials: 3
""",
    )
    pruner = _make_tuner(cfg)._create_pruner()

    assert isinstance(pruner, optuna.pruners.MedianPruner)
    assert pruner._n_startup_trials == 3


def test_pruner_defaults_to_none(tmp_path):
    pytest.importorskip("optuna")
    cfg = _load_tune_config(tmp_path, "n_trials: 1")

    assert _make_tuner(cfg)._create_pruner() is None


@pytest.mark.parametrize("verbose", [True, False])
def test_logging_verbose_in_yaml_controls_per_trial_log(monkeypatch, tmp_path, verbose):
    pytest.importorskip("optuna")
    from connectomics.decoding.tuning import optuna_tuner

    cfg = _load_tune_config(tmp_path, f"logging:\n  verbose: {str(verbose).lower()}")
    tuner = _make_tuner(cfg)
    monkeypatch.setattr(
        tuner,
        "_execute_evaluation",
        lambda _kind, _payload: {
            "avg_metric": 0.2,
            "avg_precision": 0.9,
            "avg_recall": 0.8,
            "per_vol_are": [0.2],
            "per_vol_precision": [0.9],
            "per_vol_recall": [0.8],
        },
    )
    messages = []
    monkeypatch.setattr(optuna_tuner.logger, "info", lambda msg, *_args: messages.append(msg))

    assert tuner._objective(_DummyTrial()) == 0.2
    assert any(msg.startswith("Trial") for msg in messages) is verbose


@pytest.mark.parametrize("show_progress_bar", [True, False])
def test_logging_show_progress_bar_in_yaml_reaches_study(monkeypatch, tmp_path, show_progress_bar):
    pytest.importorskip("optuna")
    cfg = _load_tune_config(
        tmp_path, f"logging:\n  show_progress_bar: {str(show_progress_bar).lower()}"
    )
    tuner = _make_tuner(cfg)
    tuner.best_params_path = tmp_path / "best_params.yaml"
    study = _RecordingStudy()
    monkeypatch.setattr("optuna.create_study", lambda **_kwargs: study)
    monkeypatch.setattr(tuner, "_print_results", lambda _study: None)
    monkeypatch.setattr(tuner, "_save_results", lambda _study: None)

    tuner.optimize()

    assert study.optimize_kwargs["show_progress_bar"] is show_progress_bar


def test_optimize_without_output_location_fails_before_running_trials(monkeypatch, tmp_path):
    pytest.importorskip("optuna")
    cfg = _load_tune_config(tmp_path, "n_trials: 1")
    tuner = _make_tuner(cfg)
    assert cfg.tune.save_path is None and tuner.best_params_path is None

    def _no_study(**_kwargs):
        raise AssertionError("study must not start without a place to save its result")

    monkeypatch.setattr("optuna.create_study", _no_study)

    with pytest.raises(ValueError, match="tune.save_path"):
        tuner.optimize()


def test_save_results_uses_runner_best_params_path_without_save_path(tmp_path):
    pytest.importorskip("optuna")
    cfg = _load_tune_config(tmp_path, "save_study: false")
    tuner = _make_tuner(cfg)
    tuner.best_params_path = tmp_path / "nested" / "best.yaml"

    class _BestTrial:
        number = 0
        user_attrs = {}

    class _Study:
        best_trial = _BestTrial()
        best_value = 0.05
        best_params = {}

    tuner._save_results(_Study())

    assert OmegaConf.load(tuner.best_params_path).best_value == 0.05


def test_parameter_spec_fields_drive_sampling_and_reconstruction(tmp_path):
    pytest.importorskip("optuna")
    cfg = _load_tune_config(
        tmp_path,
        """
parameter_space:
  decoding:
    defaults:
      cli_args:
        ws_high_threshold: 0.8
      binary_threshold: [0.9, 0.85]
      min_instance_size: 30
    parameters:
      ws_high_threshold:
        range: [0.5, 0.9]
        step: 0.1
        nest_under: cli_args
      binary_threshold_seed:
        range: [0.7, 0.99]
        param_group: binary_threshold
        tuple_index: 0
      binary_threshold_fg:
        range: [0.5, 0.95]
        param_group: binary_threshold
        tuple_index: 1
      min_instance_size:
        type: int
        range: [10, 200]
        step: 10
""",
    )
    tuner = _make_tuner(cfg)

    class _Trial:
        def __init__(self):
            self.calls = {}

        def suggest_float(self, name, low, high, *, step, log):
            self.calls[name] = ("float", low, high, step, log)
            return low

        def suggest_int(self, name, low, high, *, step, log):
            self.calls[name] = ("int", low, high, step, log)
            return low

    trial = _Trial()
    sampled = tuner._sample_parameters(trial)

    assert trial.calls["ws_high_threshold"] == ("float", 0.5, 0.9, 0.1, False)
    assert trial.calls["binary_threshold_seed"] == ("float", 0.7, 0.99, None, False)
    assert trial.calls["min_instance_size"] == ("int", 10, 200, 10, False)
    assert isinstance(trial.calls["min_instance_size"][3], int)
    assert tuner._build_default_trial_params() == {
        "ws_high_threshold": 0.8,
        "binary_threshold_seed": 0.9,
        "binary_threshold_fg": 0.85,
        "min_instance_size": 30,
    }
    assert tuner._reconstruct_decoding_params(sampled) == {
        "cli_args": {"ws_high_threshold": 0.5},
        "binary_threshold": (0.7, 0.5),
        "min_instance_size": 10,
    }
