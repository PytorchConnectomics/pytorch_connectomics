"""PR-01 regression tests: 4-path eval parity, tune in-memory cache, and NERL defaults/cache."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from connectomics.config import Config
from connectomics.config.schema.decoding import DecodeModeConfig
from connectomics.config.schema.stages import TuneConfig
from connectomics.data.io import write_hdf5
from connectomics.decoding.tuning.optuna_tuner import OptunaDecodingTuner
from connectomics.decoding.tuning.trial_eval import _compute_segmentation_metric
from connectomics.evaluation.context import EvaluationContext
from connectomics.evaluation.nerl import _resolve_graph_value, compute_nerl_metrics
from connectomics.inference import output as inference_output
from connectomics.runtime import cache_resolver
from connectomics.runtime.dispatch import _create_runtime_model, _run_test
from connectomics.runtime.test_context import PredictionReplayModule
from connectomics.runtime.test_runner import run_prediction_replay, run_test_step
from connectomics.runtime.tune_runner import run_tuning
from connectomics.training.lightning.model import ConnectomicsModule
from connectomics.utils.output_naming import (
    final_prediction_output_tag,
    intermediate_prediction_cache_suffix,
)


def _build_parity_fixture_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(raw_aff, padded_raw_aff, gt_labels)`` with exact hand-calculated scores.

    Spatial grid is (5, 5, 5) with two 26-separated GT objects of 8 voxels each:
      - gt_1: [0:2, 0:2, 0:2] = 1 (8 voxels)
      - gt_2: [0:2, 3:5, 3:5] = 2 (8 voxels)

    Raw 3-channel affinities before ``prediction_transform(intensity_scale=10.0)``:
      - gt_1 and gt_2 regions = 0.9  -> 9.0 after 1x transform (> threshold 2.0)
      - dust speck at [4, 4, 0] = 0.9 (1 voxel) -> survives decode,
        removed by instance_cc3d(min_size=4) postprocessing.
      - double-transform trap at [4, 0, 0:4] = 0.08 (4 voxels):
        * 0x transform: 0.08 < 2.0 (and gt regions 0.9 < 2.0) -> Jaccard = 0.0
        * 1x transform: 0.8 < 2.0 -> ignored; pre-postproc Jaccard = 16/17,
          instance_accuracy = 2/3; postprocessed Jaccard = 1.0, instance_accuracy = 1.0
        * 2x transform: 8.0 > 2.0 (4 voxels survive min_size=4!) -> postprocessed
          Jaccard = 16/20 = 0.8, instance_accuracy = 2/3.

    ``padded_raw_aff`` adds a 1-voxel border of 0.9 around all sides (shape (3, 7, 7, 7))
    so explicit ``decoding.load_prediction_path`` must apply ``crop_pad=[1, 1, 1]``
    before decoding to achieve the same exact scores.
    """
    gt: np.ndarray = np.zeros((5, 5, 5), dtype=np.uint32)
    gt[0:2, 0:2, 0:2] = 1
    gt[0:2, 3:5, 3:5] = 2

    raw: np.ndarray = np.zeros((3, 5, 5, 5), dtype=np.float32)
    raw[:, 0:2, 0:2, 0:2] = 0.9
    raw[:, 0:2, 3:5, 3:5] = 0.9
    raw[:, 4, 4, 0] = 0.9  # 1-voxel dust FP removed by instance_cc3d(min_size=4)
    raw[:, 4, 0, 0:4] = 0.08  # 4-voxel double-transform trap

    padded_raw: np.ndarray = np.full((3, 7, 7, 7), 0.9, dtype=np.float32)
    padded_raw[:, 1:6, 1:6, 1:6] = raw
    return raw, padded_raw, gt


def _make_parity_config(
    output_dir: Path,
    image_path: Path,
    label_path: Path,
    *,
    load_prediction_path: Path | None = None,
    crop_pad: list[int] | None = None,
) -> Config:
    cfg = Config()
    cfg.data.test.image = str(image_path)
    cfg.data.test.label = str(label_path)

    cfg.inference.save_path = str(output_dir)
    cfg.inference.save_results = True
    cfg.inference.save_backend = "h5"
    cfg.inference.prediction_transform.enabled = True
    cfg.inference.prediction_transform.intensity_scale = 10.0
    if crop_pad is not None:
        cfg.inference.model.crop_pad = list(crop_pad)

    cfg.decoding.enabled = True
    cfg.decoding.save_path = str(output_dir)
    cfg.decoding.save_results = True
    cfg.decoding.steps = [
        DecodeModeConfig(
            name="decode_affinity_cc",
            kwargs={
                "threshold": 2.0,
                "backend": "cc3d",
            },
        )
    ]
    cfg.decoding.postprocessing.enabled = True
    cfg.decoding.postprocessing.instance_cc3d = {"connectivity": 6, "min_size": 4}
    if load_prediction_path is not None:
        cfg.decoding.load_prediction_path = str(load_prediction_path)

    cfg.evaluation.enabled = True
    cfg.evaluation.metrics = ["jaccard", "instance_accuracy"]
    cfg.evaluation.instance_iou_threshold = 0.5
    return cfg


class _StaticInferenceManager:
    def __init__(self, raw_prediction: np.ndarray) -> None:
        self._raw_prediction = raw_prediction
        self.predict_calls = 0

    def predict_with_tta(
        self,
        images,
        mask=None,
        mask_align_to_image=False,
        requested_head=None,
    ):
        self.predict_calls += 1
        return torch.from_numpy(self._raw_prediction[np.newaxis, ...].copy())

    def is_distributed_tta_sharding_enabled(self) -> bool:
        return False

    def should_skip_postprocess_on_rank(self) -> bool:
        return False


def _make_parity_module(cfg: Config, raw_prediction: np.ndarray) -> ConnectomicsModule:
    module = ConnectomicsModule(cfg, model=torch.nn.Identity(), skip_loss=True)
    module._inference_manager = _StaticInferenceManager(raw_prediction)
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
    module.log = lambda *_args, **_kwargs: None
    return module


def test_four_path_evaluation_parity_and_transform_counts(tmp_path, monkeypatch):
    raw_aff, padded_raw_aff, gt = _build_parity_fixture_arrays()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "results"
    data_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    image_path = data_dir / "sample_vol.h5"
    label_path = data_dir / "sample_vol_label.h5"
    write_hdf5(str(image_path), np.zeros((5, 5, 5), dtype=np.float32), dataset="main")
    write_hdf5(str(label_path), gt, dataset="main")

    transform_calls = []
    real_apply_transform = inference_output.apply_prediction_transform

    def _counting_transform(cfg, data):
        transform_calls.append(tuple(np.asarray(data).shape))
        return real_apply_transform(cfg, data)

    monkeypatch.setattr(
        "connectomics.runtime.test_runner.apply_prediction_transform",
        _counting_transform,
    )
    monkeypatch.setattr(
        "connectomics.inference.output.apply_prediction_transform",
        _counting_transform,
    )

    recorded_metrics: list[dict] = []
    from connectomics.evaluation import report as eval_report

    real_save_metrics = eval_report.save_metrics_to_file

    def _recording_save_metrics(context, metrics_dict):
        recorded_metrics.append(dict(metrics_dict))
        return real_save_metrics(context, metrics_dict)

    monkeypatch.setattr(
        "connectomics.evaluation.report.save_metrics_to_file",
        _recording_save_metrics,
    )

    cfg = _make_parity_config(out_dir, image_path, label_path)
    raw_suffix = intermediate_prediction_cache_suffix(cfg)
    final_suffix = final_prediction_output_tag(cfg)
    raw_cache_file = out_dir / "sample_vol" / raw_suffix
    final_cache_file = out_dir / "sample_vol" / final_suffix

    batch = {
        "image": torch.zeros((1, 1, 5, 5, 5), dtype=torch.float32),
        "label": torch.from_numpy(gt[np.newaxis, ...]),
        "image_meta_dict": [{"filename_or_obj": str(image_path)}],
    }

    # Verify the fixture itself distinguishes pre-postprocessing from postprocessed outputs.
    cfg_no_post = _make_parity_config(out_dir / "no_post", image_path, label_path)
    cfg_no_post.decoding.postprocessing.enabled = False
    cfg_no_post.inference.save_results = False
    cfg_no_post.decoding.save_results = False
    module_no_post = _make_parity_module(cfg_no_post, raw_aff)
    run_test_step(module_no_post, batch, batch_idx=0)
    assert len(recorded_metrics) == 1
    assert recorded_metrics[-1]["jaccard"] == pytest.approx(16.0 / 17.0)
    assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(2.0 / 3.0)
    transform_calls.clear()
    recorded_metrics.clear()

    # --- Path 1: Cold inference ---
    module_cold = _make_parity_module(cfg, raw_aff)
    run_test_step(module_cold, batch, batch_idx=0)

    assert module_cold._inference_manager.predict_calls == 1
    assert len(transform_calls) == 1
    assert raw_cache_file.exists()
    assert final_cache_file.exists()
    assert len(recorded_metrics) == 1
    assert recorded_metrics[-1]["jaccard"] == pytest.approx(1.0)
    assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(1.0)

    # --- Path 2: Intermediate-only cache. The preflight leaves it to the test step. ---
    final_cache_file.unlink()
    transform_calls.clear()
    recorded_metrics.clear()

    assert cache_resolver.try_cache_only_test_execution(cfg, mode="test") is False
    assert not final_cache_file.exists()
    assert recorded_metrics == []

    transform_calls.clear()
    recorded_metrics.clear()

    module_inter = _make_parity_module(cfg, raw_aff)
    run_test_step(module_inter, batch, batch_idx=0)
    assert module_inter._inference_manager.predict_calls == 0
    assert len(transform_calls) == 0
    assert final_cache_file.exists()
    assert len(recorded_metrics) == 1
    assert recorded_metrics[-1]["jaccard"] == pytest.approx(1.0)
    assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(1.0)

    # --- Path 3: Final-only cache (delete raw cache so fallback is impossible) ---
    raw_cache_file.unlink()
    transform_calls.clear()
    recorded_metrics.clear()

    decode_calls = []
    monkeypatch.setattr(
        "connectomics.runtime.test_stages.run_decoding_stage",
        lambda *_a, **_kw: decode_calls.append(1),
    )

    module_final = _make_parity_module(cfg, raw_aff)
    run_test_step(module_final, batch, batch_idx=0)
    assert module_final._inference_manager.predict_calls == 0
    assert len(transform_calls) == 0
    assert len(decode_calls) == 0
    assert len(recorded_metrics) == 1
    assert recorded_metrics[-1]["jaccard"] == pytest.approx(1.0)
    assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(1.0)

    # Restore real decoding stage for Path 4
    monkeypatch.undo()
    monkeypatch.setattr(
        "connectomics.runtime.test_runner.apply_prediction_transform",
        _counting_transform,
    )
    monkeypatch.setattr(
        "connectomics.inference.output.apply_prediction_transform",
        _counting_transform,
    )
    monkeypatch.setattr(
        "connectomics.evaluation.report.save_metrics_to_file",
        _recording_save_metrics,
    )

    # --- Path 4: Explicit decoding.load_prediction_path with crop_pad + transform ---
    explicit_pred_path = data_dir / "external_padded_raw.h5"
    write_hdf5(str(explicit_pred_path), padded_raw_aff, dataset="main")
    cfg_explicit = _make_parity_config(
        out_dir,
        image_path,
        label_path,
        load_prediction_path=explicit_pred_path,
        crop_pad=[1, 1, 1],
    )

    # Even with final_cache_file still present in out_dir, cache-only preflight must NOT
    # hijack an explicit decoding.load_prediction_path override.
    assert cache_resolver.try_cache_only_test_execution(cfg_explicit, mode="test") is False

    transform_calls.clear()
    recorded_metrics.clear()
    module_explicit = _make_parity_module(cfg_explicit, raw_aff)
    explicit_batch = {
        "image": torch.zeros((1, 1, 7, 7, 7), dtype=torch.float32),
        "label": torch.from_numpy(gt[np.newaxis, ...]),
        "image_meta_dict": [{"filename_or_obj": str(image_path)}],
    }
    run_test_step(module_explicit, explicit_batch, batch_idx=0)

    assert module_explicit._inference_manager.predict_calls == 0
    assert len(transform_calls) == 1
    assert transform_calls[0] == (3, 5, 5, 5)  # cropped from (3, 7, 7, 7) before transform
    assert len(recorded_metrics) == 1
    assert recorded_metrics[-1]["jaccard"] == pytest.approx(1.0)
    assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(1.0)


def _forbid_network_construction(monkeypatch) -> None:
    def _no_module(self, *_args, **_kwargs):
        raise AssertionError("prediction replay must not construct ConnectomicsModule")

    def _no_manager(*_args, **_kwargs):
        raise AssertionError("prediction replay must not build an InferenceManager")

    monkeypatch.setattr(ConnectomicsModule, "__init__", _no_module)
    monkeypatch.setattr("connectomics.runtime.test_context.InferenceManager", _no_manager)


def _attach_single_process_trainer(module) -> list[str]:
    logged_names: list[str] = []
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
    module.log = lambda name, *_args, **_kwargs: logged_names.append(name)
    return logged_names


def test_decode_only_replay_decodes_and_evaluates_without_a_network(tmp_path, monkeypatch):
    _, padded_raw_aff, gt = _build_parity_fixture_arrays()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "results"
    data_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    image_path = data_dir / "sample_vol.h5"
    label_path = data_dir / "sample_vol_label.h5"
    saved_prediction_path = data_dir / "external_padded_raw.h5"
    write_hdf5(str(image_path), np.zeros((5, 5, 5), dtype=np.float32), dataset="main")
    write_hdf5(str(label_path), gt, dataset="main")
    write_hdf5(str(saved_prediction_path), padded_raw_aff, dataset="main")

    recorded_metrics: list[dict] = []
    from connectomics.evaluation import report as eval_report

    real_save_metrics = eval_report.save_metrics_to_file

    def _recording_save_metrics(context, metrics_dict):
        recorded_metrics.append(dict(metrics_dict))
        return real_save_metrics(context, metrics_dict)

    monkeypatch.setattr(
        "connectomics.evaluation.report.save_metrics_to_file",
        _recording_save_metrics,
    )
    _forbid_network_construction(monkeypatch)

    cfg = _make_parity_config(
        out_dir,
        image_path,
        label_path,
        load_prediction_path=saved_prediction_path,
        crop_pad=[1, 1, 1],
    )
    args = SimpleNamespace(mode="test", checkpoint=None, external_prefix=None)
    module, ckpt_path = _create_runtime_model(
        args,
        cfg,
        tmp_path,
        has_saved_prediction=True,
        saved_prediction_path=str(saved_prediction_path),
        tta_cached=True,
    )

    assert type(module) is PredictionReplayModule
    assert ckpt_path is None
    assert not hasattr(module, "model")
    assert list(module.parameters()) == []

    logged_names = _attach_single_process_trainer(module)
    batch = {
        "image": torch.zeros((1, 1, 7, 7, 7), dtype=torch.float32),
        "label": torch.from_numpy(gt[np.newaxis, ...]),
        "image_meta_dict": [{"filename_or_obj": str(image_path)}],
    }
    module.on_test_start()
    module.test_step(batch, 0)
    module.on_test_epoch_end()

    assert getattr(module, "_inference_manager", None) is None
    assert len(recorded_metrics) == 1
    assert recorded_metrics[-1]["jaccard"] == pytest.approx(1.0)
    assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(1.0)
    assert list(out_dir.rglob(final_prediction_output_tag(cfg)))
    assert logged_names == ["test_instance_accuracy", "test_jaccard"]


def test_cached_replay_without_a_cache_file_refuses_to_run_inference(tmp_path, monkeypatch):
    _, _, gt = _build_parity_fixture_arrays()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "results"
    data_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    image_path = data_dir / "sample_vol.h5"
    label_path = data_dir / "sample_vol_label.h5"

    _forbid_network_construction(monkeypatch)
    cfg = _make_parity_config(out_dir, image_path, label_path)
    args = SimpleNamespace(mode="test", checkpoint=None, external_prefix=None)
    module, ckpt_path = _create_runtime_model(
        args,
        cfg,
        tmp_path,
        has_saved_prediction=False,
        saved_prediction_path="",
        tta_cached=True,
    )

    assert type(module) is PredictionReplayModule
    assert ckpt_path is None

    _attach_single_process_trainer(module)
    batch = {
        "image": torch.zeros((1, 1, 5, 5, 5), dtype=torch.float32),
        "label": torch.from_numpy(gt[np.newaxis, ...]),
        "image_meta_dict": [{"filename_or_obj": str(image_path)}],
    }
    module.on_test_start()
    with pytest.raises(RuntimeError, match="No model was built for this run"):
        module.test_step(batch, 0)


def test_tune_in_memory_prediction_cache_hits_under_v3_layout(tmp_path, monkeypatch):
    raw_aff, _, gt = _build_parity_fixture_arrays()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "tune_run"
    pred_dir = out_dir / "predictions"
    data_dir.mkdir(parents=True)
    pred_dir.mkdir(parents=True)

    val_image_path = data_dir / "seed101.h5"
    val_label_path = data_dir / "seed101_label.h5"
    write_hdf5(str(val_image_path), np.zeros((5, 5, 5), dtype=np.float32), dataset="main")
    write_hdf5(str(val_label_path), gt, dataset="main")

    cfg = Config()
    cfg.data.val.image = str(val_image_path)
    cfg.data.val.label = str(val_label_path)
    cfg.inference.save_path = str(pred_dir)
    cfg.inference.save_results = True
    cfg.tune = TuneConfig(
        save_path=str(out_dir),
        save_predictions_path=str(pred_dir),
    )

    module = _make_parity_module(cfg, raw_aff)
    module._tune_mode = True
    batch = {
        "image": torch.zeros((1, 1, 5, 5, 5), dtype=torch.float32),
        "label": torch.from_numpy(gt[np.newaxis, ...]),
        "image_meta_dict": [{"filename_or_obj": str(val_image_path)}],
    }

    # Populate both disk cache (<pred_dir>/seed101/raw_x1.h5) and module._tune_predictions_cache.
    run_test_step(module, batch, batch_idx=0)
    assert "seed101" in module._tune_predictions_cache
    assert module._tune_predictions_cache["seed101"].shape == (3, 5, 5, 5)

    # Verify run_tuning hits the in-memory cache without re-reading the prediction HDF5 from disk.
    from connectomics.data import io as data_io

    real_read_volume = data_io.read_volume
    disk_read_paths: list[str] = []

    def _guarded_read_volume(path, *args, **kwargs):
        disk_read_paths.append(str(path))
        if Path(path).name.startswith("raw_"):
            raise AssertionError(f"Expected in-memory cache hit, not disk read of {path}")
        return real_read_volume(path, *args, **kwargs)

    captured_tuner_predictions: list[np.ndarray] = []

    class _FakeTuner:
        def __init__(self, cfg, predictions, ground_truth, mask=None):
            captured_tuner_predictions.extend(predictions)
            self._prediction_checkpoint_path = None

        def optimize(self):
            return SimpleNamespace(best_value=0.0, best_params={})

    monkeypatch.setattr("connectomics.data.io.read_volume", _guarded_read_volume)
    monkeypatch.setattr("connectomics.runtime.tune_runner.OptunaDecodingTuner", _FakeTuner)
    monkeypatch.setattr("connectomics.runtime.tune_runner.OPTUNA_AVAILABLE", True)

    class _FakeTrainer:
        def test(self, model, datamodule=None, ckpt_path=None):
            # Inference already ran above; simulate post-test state.
            return []

    monkeypatch.setattr(
        "connectomics.training.lightning.create_datamodule",
        lambda *_a, **_kw: SimpleNamespace(),
    )
    # Force the post-inference branch inside run_tuning so it uses module._tune_predictions_cache.
    monkeypatch.setattr(
        "connectomics.runtime.tune_runner._resolve_first_complete_tuning_prediction_cache",
        lambda _cfg, _dirs, _suffix, **_kw: (None, [], [str(pred_dir / "seed101" / "raw_x1.h5")]),
    )

    run_tuning(module, _FakeTrainer(), cfg)

    assert len(captured_tuner_predictions) == 1
    assert captured_tuner_predictions[0].shape == (3, 5, 5, 5)
    np.testing.assert_allclose(captured_tuner_predictions[0], raw_aff)
    assert all(not Path(p).name.startswith("raw_") for p in disk_read_paths)


def test_optuna_tuner_nerl_defaults_to_merge_threshold_50(monkeypatch):
    captured_kwargs = {}

    def _fake_compute_nerl_score(segmentation, skeleton_value, **kwargs):
        captured_kwargs.update(kwargs)
        return (0.75, 7.5, 10.0)

    monkeypatch.setattr("connectomics.metrics.nerl.compute_nerl_score", _fake_compute_nerl_score)

    score = _compute_segmentation_metric(
        np.ones((2, 2, 2), dtype=np.uint32),
        ground_truth=None,
        mask=None,
        metric_name="nerl",
        volume_index=0,
        nerl_context={"skeleton_values": ["dummy_graph.npz"]},
    )
    assert score == (0.75, 7.5, 10.0)
    assert captured_kwargs["merge_threshold"] == 50

    cfg = Config()
    cfg.data.test.skeleton = "dummy_graph.npz"
    cfg.evaluation = SimpleNamespace()  # omit nerl_merge_threshold to exercise fallback default
    cfg.tune = TuneConfig()
    cfg.tune.optimization.single_objective.metric = "nerl"
    tuner = object.__new__(OptunaDecodingTuner)
    tuner.cfg = cfg
    tuner.tune_cfg = cfg.tune
    nerl_ctx = tuner._build_nerl_context()
    assert nerl_ctx is not None
    assert nerl_ctx["merge_threshold"] == 50


def test_nerl_auto_graph_cache_avoids_writing_to_readonly_dataset_dir(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "readonly_dataset"
    output_dir = tmp_path / "outputs"
    dataset_dir.mkdir()
    output_dir.mkdir()

    label_path = dataset_dir / "val_label.h5"
    write_hdf5(str(label_path), np.ones((2, 4, 4), dtype=np.uint32), dataset="main")

    # Make dataset directory read-only so any write attempt into it raises PermissionError.
    dataset_dir.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
    monkeypatch.delenv("PYTC_CACHE_DIR", raising=False)

    created_paths: list[Path] = []

    def _fake_ensure_erl_graph(npz_path, src_label_path, resolution, **_kwargs):
        npz = Path(npz_path)
        npz.parent.mkdir(parents=True, exist_ok=True)
        npz.write_bytes(b"fake-graph")
        created_paths.append(npz)
        return npz

    monkeypatch.setattr(
        "connectomics.metrics.skeleton_build.ensure_erl_graph",
        _fake_ensure_erl_graph,
    )

    try:
        cfg = Config()
        cfg.data.test.label = str(label_path)
        cfg.data.test.resolution = [25.0, 9.0, 9.0]
        cfg.inference.save_path = str(output_dir)
        cfg.evaluation.enabled = True
        cfg.evaluation.metrics = ["nerl"]

        context = EvaluationContext(
            cfg=cfg,
            evaluation_cfg=cfg.evaluation,
            inference_cfg=cfg.inference,
        )

        captured_graph = {}

        def _fake_score(segmentation, graph_value, **kwargs):
            captured_graph["path"] = Path(str(graph_value))
            return SimpleNamespace(
                nerl=1.0,
                pred_erl=10.0,
                gt_erl=10.0,
                num_skeletons=1,
                graph=SimpleNamespace(skeleton_id=np.array([1], dtype=np.uint64)),
                per_gt_erl=np.array([[10.0, 10.0]], dtype=np.float64),
            )

        monkeypatch.setattr(
            "connectomics.evaluation.nerl.compute_nerl_score_details",
            _fake_score,
        )

        compute_nerl_metrics(
            context,
            np.ones((2, 4, 4), dtype=np.uint32),
            "",
            {},
            "val_label",
        )

        assert len(created_paths) == 1
        assert created_paths[0].is_relative_to(output_dir)
        assert not created_paths[0].is_relative_to(dataset_dir)
        assert captured_graph["path"] == created_paths[0]
        assert not (dataset_dir / "val_label.erlgraph.npz").exists()

        # Also verify $PYTC_CACHE_DIR overrides output_dir when set.
        env_cache = tmp_path / "shared_cache"
        monkeypatch.setenv("PYTC_CACHE_DIR", str(env_cache))
        resolved_env = _resolve_graph_value(
            None,
            str(label_path),
            [25.0, 9.0, 9.0],
            "",
            output_dir=output_dir,
        )
        assert Path(resolved_env).is_relative_to(env_cache)
    finally:
        # Restore write permission so pytest tmp_path cleanup succeeds cleanly.
        os.chmod(
            dataset_dir,
            stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP,
        )


def test_nerl_reuses_existing_sidecar_in_readonly_dataset_dir(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "readonly_with_sidecar"
    dataset_dir.mkdir()
    label_path = dataset_dir / "val_label.h5"
    sidecar = dataset_dir / "val_label.erlgraph.npz"
    write_hdf5(str(label_path), np.ones((2, 4, 4), dtype=np.uint32), dataset="main")
    sidecar.write_bytes(b"prebuilt")

    dataset_dir.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)

    def _should_not_build(*_args, **_kwargs):
        raise AssertionError("Should reuse existing sidecar without rebuilding")

    monkeypatch.setattr(
        "connectomics.metrics.skeleton_build.ensure_erl_graph",
        _should_not_build,
    )

    try:
        resolved = _resolve_graph_value(
            None,
            str(label_path),
            [25.0, 9.0, 9.0],
            "",
            output_dir=tmp_path / "outputs",
        )
        assert Path(resolved) == sidecar
    finally:
        os.chmod(dataset_dir, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP)


def test_nerl_auto_graph_cache_reuses_unchanged_and_invalidates_replaced_labels(
    tmp_path, monkeypatch
):
    dataset_dir = tmp_path / "dataset"
    output_dir = tmp_path / "outputs"
    dataset_dir.mkdir()
    output_dir.mkdir()
    monkeypatch.delenv("PYTC_CACHE_DIR", raising=False)

    label_path = dataset_dir / "val_label.h5"
    labels_v1 = np.ones((2, 4, 4), dtype=np.uint32)
    write_hdf5(str(label_path), labels_v1, dataset="main")

    built_paths: list[Path] = []

    def _fake_ensure_erl_graph(npz_path, src_label_path, resolution, **_kwargs):
        npz = Path(npz_path)
        npz.parent.mkdir(parents=True, exist_ok=True)
        npz.write_bytes(f"graph-{len(built_paths)}".encode())
        built_paths.append(npz)
        return npz

    monkeypatch.setattr(
        "connectomics.metrics.skeleton_build.ensure_erl_graph",
        _fake_ensure_erl_graph,
    )

    # First derivation builds the graph.
    first = Path(
        _resolve_graph_value(
            None,
            str(label_path),
            [25.0, 9.0, 9.0],
            "",
            output_dir=output_dir,
        )
    )
    assert len(built_paths) == 1
    assert first == built_paths[0]

    # Unchanged label at same path and resolution hits the derived cache (no rebuild).
    second = Path(
        _resolve_graph_value(
            None,
            str(label_path),
            [25.0, 9.0, 9.0],
            "",
            output_dir=output_dir,
        )
    )
    assert second == first
    assert len(built_paths) == 1

    # Replace label contents at the exact same path and resolution -> must derive new graph.
    labels_v2 = np.full((2, 4, 4), 2, dtype=np.uint32)
    write_hdf5(str(label_path), labels_v2, dataset="main")
    third = Path(
        _resolve_graph_value(
            None,
            str(label_path),
            [25.0, 9.0, 9.0],
            "",
            output_dir=output_dir,
        )
    )
    assert len(built_paths) == 2
    assert third != first
    assert third == built_paths[1]


# ---------------------------------------------------------------------------
# PR-01b (Option B): Storage-only save_dtype contract & HDF5 round-trip gate
# ---------------------------------------------------------------------------


def test_pr01b_storage_dtype_helpers():
    from connectomics.inference.output import (
        is_lossy_storage_dtype,
        resolve_configured_storage_dtype,
        resolve_in_memory_prediction_dtype,
    )

    assert is_lossy_storage_dtype(np.float32, None) is False
    assert is_lossy_storage_dtype(np.float32, "float32") is False
    assert is_lossy_storage_dtype(np.float32, "float64") is False
    assert is_lossy_storage_dtype(np.float16, "float32") is False
    assert is_lossy_storage_dtype(np.float32, "float16") is True
    assert is_lossy_storage_dtype(np.float32, "uint8") is True
    assert is_lossy_storage_dtype(np.float64, "float32") is True

    cfg = Config()
    assert resolve_in_memory_prediction_dtype(cfg) == np.dtype(np.float32)
    assert resolve_configured_storage_dtype(cfg) == np.dtype(np.float32)

    cfg.inference.save_dtype = "float16"
    assert resolve_in_memory_prediction_dtype(cfg) == np.dtype(np.float32)
    assert resolve_configured_storage_dtype(cfg) == np.dtype(np.float16)

    cfg.inference.save_dtype = None
    cfg.inference.model.output_dtype = "float16"
    assert resolve_in_memory_prediction_dtype(cfg) == np.dtype(np.float16)
    assert resolve_configured_storage_dtype(cfg) == np.dtype(np.float16)


@pytest.mark.parametrize(
    "output_dtype, transform, save_dtype, expected",
    [
        # output_dtype aliases accepted by resolve_model_output_dtype
        ("half", None, None, np.float16),
        ("fp16", None, None, np.float16),
        ("torch.float16", None, None, np.float16),
        ("bf16", None, None, np.float32),  # widened to float32 before leaving torch
        # enabled prediction_transform: scaling computes in float32 unless a dtype is set
        ("float16", (255.0, None), None, np.float32),
        ("float16", (1.0, None), None, np.float32),
        ("float16", (-1.0, None), None, np.float16),
        ("float16", (255.0, "uint8"), None, np.uint8),
        (None, (1.0, "Float16"), None, np.float16),
        # save_dtype always wins on disk
        ("half", (255.0, None), "float32", np.float32),
        (None, None, "float16", np.float16),
    ],
)
def test_pr01b_expected_storage_dtype_matches_written_dtype(
    output_dtype, transform, save_dtype, expected
):
    """The dtype a cache is validated against is the dtype the writer really produces."""
    from connectomics.inference.output import (
        apply_prediction_transform,
        apply_storage_dtype_transform,
        resolve_configured_storage_dtype,
    )
    from connectomics.inference.window import resolve_model_output_dtype

    cfg = Config()
    cfg.inference.model.output_dtype = output_dtype
    cfg.inference.save_dtype = save_dtype
    if transform is not None:
        cfg.inference.prediction_transform.enabled = True
        cfg.inference.prediction_transform.intensity_scale = transform[0]
        cfg.inference.prediction_transform.intensity_dtype = transform[1]

    # Same tensor -> numpy hand-off as run_test_step (bfloat16 has no numpy dtype).
    prediction = torch.full((2, 2), 0.5, dtype=resolve_model_output_dtype(cfg))
    if prediction.dtype == torch.bfloat16:
        prediction = prediction.float()
    written = apply_storage_dtype_transform(
        cfg, apply_prediction_transform(cfg, prediction.numpy())
    )

    assert written.dtype == np.dtype(expected)
    assert resolve_configured_storage_dtype(cfg) == written.dtype


def _build_threshold_crossing_fixture() -> tuple[np.ndarray, np.ndarray]:
    """Build a (3, 6, 6, 6) float32 affinity volume with a float16 threshold-crossing object.

    - Object at [0:2, 0:2, 0:2] (8 voxels, survives min_size=2 dust filter) has
      affinity 0.5001 in float32, which passes strict ``> 0.5`` in float32 but
      rounds to exact ``0.5`` in float16 (failing ``> 0.5``).
    - 1-voxel dust speck at [5, 5, 5] = 0.9 is removed by min_size=2.
    """
    assert np.float32(0.5001) > np.float32(0.5)
    assert np.float16(0.5001) == np.float16(0.5)

    gt: np.ndarray = np.zeros((6, 6, 6), dtype=np.uint32)
    gt[0:2, 0:2, 0:2] = 1

    raw: np.ndarray = np.zeros((3, 6, 6, 6), dtype=np.float32)
    raw[:, 0:2, 0:2, 0:2] = np.float32(0.5001)
    raw[:, 5, 5, 5] = np.float32(0.9)
    return raw, gt


def _make_threshold_crossing_cfg(
    output_dir: Path,
    image_path: Path,
    label_path: Path,
    *,
    save_dtype: str | None,
) -> Config:
    cfg = Config()
    cfg.data.test.image = str(image_path)
    cfg.data.test.label = str(label_path)
    cfg.data.val.image = str(image_path)
    cfg.data.val.label = str(label_path)

    cfg.inference.save_path = str(output_dir)
    cfg.inference.save_results = True
    cfg.inference.save_backend = "h5"
    cfg.inference.save_dtype = save_dtype
    cfg.inference.prediction_transform.enabled = False

    cfg.decoding.enabled = True
    cfg.decoding.save_path = str(output_dir)
    cfg.decoding.save_results = True
    cfg.decoding.steps = [
        DecodeModeConfig(
            name="decode_affinity_cc",
            kwargs={"threshold": 0.5, "backend": "cc3d"},
        )
    ]
    cfg.decoding.postprocessing.enabled = True
    cfg.decoding.postprocessing.instance_cc3d = {"connectivity": 6, "min_size": 2}

    cfg.evaluation.enabled = True
    cfg.evaluation.metrics = ["jaccard", "instance_accuracy"]
    cfg.evaluation.instance_iou_threshold = 0.5
    return cfg


def test_pr01b_hdf5_roundtrip_threshold_crossing_option_b_contract(tmp_path, monkeypatch, caplog):
    import h5py

    from connectomics.data.io import read_volume
    from connectomics.evaluation import report as eval_report
    from connectomics.runtime.tune_runner import _resolve_first_complete_tuning_prediction_cache

    raw_aff, gt = _build_threshold_crossing_fixture()
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    image_path = data_dir / "thresh_vol.h5"
    label_path = data_dir / "thresh_vol_label.h5"
    write_hdf5(str(image_path), np.zeros((6, 6, 6), dtype=np.float32), dataset="main")
    write_hdf5(str(label_path), gt, dataset="main")

    batch = {
        "image": torch.zeros((1, 1, 6, 6, 6), dtype=torch.float32),
        "label": torch.from_numpy(gt[np.newaxis, ...]),
        "image_meta_dict": [{"filename_or_obj": str(image_path)}],
    }

    recorded_metrics: list[dict] = []
    real_save_metrics = eval_report.save_metrics_to_file

    def _recording_save_metrics(context, metrics_dict):
        recorded_metrics.append(dict(metrics_dict))
        return real_save_metrics(context, metrics_dict)

    monkeypatch.setattr(
        "connectomics.evaluation.report.save_metrics_to_file",
        _recording_save_metrics,
    )

    # --- Part A: Lossless save_dtype (None and "float32") -> bit-exact HDF5 round-trip ---
    for lossless_dtype in (None, "float32"):
        out_dir = tmp_path / f"lossless_{lossless_dtype or 'none'}"
        out_dir.mkdir(parents=True)
        cfg = _make_threshold_crossing_cfg(
            out_dir, image_path, label_path, save_dtype=lossless_dtype
        )
        raw_suffix = intermediate_prediction_cache_suffix(cfg)
        final_suffix = final_prediction_output_tag(cfg)
        raw_cache_file = out_dir / "thresh_vol" / raw_suffix
        final_cache_file = out_dir / "thresh_vol" / final_suffix

        recorded_metrics.clear()
        caplog.clear()
        with caplog.at_level("WARNING"):
            module_cold = _make_parity_module(cfg, raw_aff)
            run_test_step(module_cold, batch, batch_idx=0)

        assert not any("is lossy relative to" in rec.message for rec in caplog.records)
        assert raw_cache_file.exists() and final_cache_file.exists()
        with h5py.File(raw_cache_file, "r") as fh:
            assert fh["main"].dtype == np.dtype(np.float32)

        cold_seg = read_volume(str(final_cache_file), dataset="main")
        assert np.array_equal((cold_seg > 0), (gt > 0))
        assert recorded_metrics[-1]["jaccard"] == pytest.approx(1.0)
        assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(1.0)

        # Replay via run_test_step from real HDF5 intermediate cache -> identical seg + scores.
        final_cache_file.unlink()
        recorded_metrics.clear()
        assert cache_resolver.try_cache_only_test_execution(cfg, mode="test") is False
        module_inter = _make_parity_module(cfg, raw_aff)
        run_test_step(module_inter, batch, batch_idx=0)
        assert module_inter._inference_manager.predict_calls == 0
        inter_seg = read_volume(str(final_cache_file), dataset="main")
        np.testing.assert_array_equal(inter_seg, cold_seg)
        assert recorded_metrics[-1]["jaccard"] == pytest.approx(1.0)
        assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(1.0)

    # --- Part B: Lossy save_dtype="float16" (Option B storage-only contract) ---
    lossy_dir = tmp_path / "lossy_float16"
    lossy_dir.mkdir(parents=True)
    cfg_f16 = _make_threshold_crossing_cfg(lossy_dir, image_path, label_path, save_dtype="float16")
    raw_suffix = intermediate_prediction_cache_suffix(cfg_f16)
    final_suffix = final_prediction_output_tag(cfg_f16)
    raw_cache_f16 = lossy_dir / "thresh_vol" / raw_suffix
    final_cache_f16 = lossy_dir / "thresh_vol" / final_suffix

    recorded_metrics.clear()
    caplog.clear()
    with caplog.at_level("WARNING"):
        module_f16_cold = _make_parity_module(cfg_f16, raw_aff)
        run_test_step(module_f16_cold, batch, batch_idx=0)

    # Cold decoding stays on in-memory float32 (storage-only save_dtype) and logs warning.
    assert any("is lossy relative to" in rec.message for rec in caplog.records)
    cold_f16_seg = read_volume(str(final_cache_f16), dataset="main")
    assert np.array_equal((cold_f16_seg > 0), (gt > 0))
    assert recorded_metrics[-1]["jaccard"] == pytest.approx(1.0)
    assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(1.0)

    # Persisted intermediate HDF5 is float16 where 0.5001 rounded to 0.5.
    with h5py.File(raw_cache_f16, "r") as fh:
        assert fh["main"].dtype == np.dtype(np.float16)
        assert float(fh["main"][0, 0, 0, 0]) == 0.5

    # Replaying that persisted float16 cache reflects the quantized float16 file.
    final_cache_f16.unlink()
    recorded_metrics.clear()
    caplog.clear()
    with caplog.at_level("WARNING"):
        module_f16_inter = _make_parity_module(cfg_f16, raw_aff)
        run_test_step(module_f16_inter, batch, batch_idx=0)
    assert module_f16_inter._inference_manager.predict_calls == 0
    assert any("lossy storage dtype float16" in rec.message for rec in caplog.records)
    inter_f16_seg = read_volume(str(final_cache_f16), dataset="main")
    assert int(inter_f16_seg.max()) == 0
    assert recorded_metrics[-1]["jaccard"] == pytest.approx(0.0)
    assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(0.0)

    # --- Part C: Storage-dtype compatibility invalidates stale float16 cache on dtype change ---
    final_cache_f16.unlink()
    cfg_f32_after_f16 = _make_threshold_crossing_cfg(
        lossy_dir, image_path, label_path, save_dtype="float32"
    )
    # Tune cache resolver rejects float16 file when float32 is requested, accepts for float16.
    found_dir_f16, found_files_f16, _ = _resolve_first_complete_tuning_prediction_cache(
        cfg_f16, [lossy_dir], raw_suffix
    )
    assert found_dir_f16 == lossy_dir and len(found_files_f16) == 1
    found_dir_f32, found_files_f32, _ = _resolve_first_complete_tuning_prediction_cache(
        cfg_f32_after_f16, [lossy_dir], raw_suffix
    )
    assert found_dir_f32 is None and found_files_f32 == []

    # Test cache resolvers reject the incompatible float16 intermediate cache for both
    # save_dtype="float32" and save_dtype=None.
    for requested_dtype in ("float32", None):
        cfg_req = _make_threshold_crossing_cfg(
            lossy_dir, image_path, label_path, save_dtype=requested_dtype
        )
        assert cache_resolver.has_cached_predictions_in_output_dir(cfg_req, [lossy_dir]) is False
        assert cache_resolver.try_cache_only_test_execution(cfg_req, mode="test") is False

    # Running run_test_step with save_dtype="float32" misses the stale float16 cache,
    # recomputes float32, overwrites the cache, and restores exact segmentation & scores.
    recorded_metrics.clear()
    module_recompute = _make_parity_module(cfg_f32_after_f16, raw_aff)
    run_test_step(module_recompute, batch, batch_idx=0)
    assert module_recompute._inference_manager.predict_calls == 1
    with h5py.File(raw_cache_f16, "r") as fh:
        assert fh["main"].dtype == np.dtype(np.float32)
    recomputed_seg = read_volume(str(final_cache_f16), dataset="main")
    np.testing.assert_array_equal(recomputed_seg, cold_f16_seg)
    assert recorded_metrics[-1]["jaccard"] == pytest.approx(1.0)
    assert recorded_metrics[-1]["instance_accuracy"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Prediction replay: one driver, no Trainer, labels loaded like the test step
# ---------------------------------------------------------------------------


def _record_saved_metrics(monkeypatch) -> list[dict]:
    recorded: list[dict] = []
    from connectomics.evaluation import report as eval_report

    real_save_metrics = eval_report.save_metrics_to_file

    def _recording_save_metrics(context, metrics_dict):
        recorded.append(dict(metrics_dict))
        return real_save_metrics(context, metrics_dict)

    monkeypatch.setattr(
        "connectomics.evaluation.report.save_metrics_to_file", _recording_save_metrics
    )
    return recorded


def _replay_module(cfg: Config, tmp_path: Path, *, saved_prediction_path: str = ""):
    args = SimpleNamespace(mode="test", checkpoint=None, external_prefix=None)
    module, _ = _create_runtime_model(
        args,
        cfg,
        tmp_path,
        has_saved_prediction=bool(saved_prediction_path),
        saved_prediction_path=saved_prediction_path,
        tta_cached=True,
    )
    assert type(module) is PredictionReplayModule
    return module


def _forbid_trainer(monkeypatch) -> None:
    import pytorch_lightning as pl

    def _no_trainer(self, *_args, **_kwargs):
        raise AssertionError("prediction replay must not construct a Trainer")

    monkeypatch.setattr(pl.Trainer, "__init__", _no_trainer)


def _dispatch_replay(cfg: Config, tmp_path: Path, *, saved_prediction_path: str = "") -> None:
    """The test branch of ``dispatch_runtime`` for a run whose predictions are on disk."""

    def _no_trainer_factory():
        raise AssertionError("prediction replay must not ask for a Trainer")

    args = SimpleNamespace(
        mode="test",
        checkpoint=None,
        external_prefix=None,
        shard_id=None,
        num_shards=None,
        fast_dev_run=0,
    )
    _run_test(
        args,
        cfg,
        _replay_module(cfg, tmp_path, saved_prediction_path=saved_prediction_path),
        _no_trainer_factory,
        tmp_path,
        None,
        has_saved_prediction=bool(saved_prediction_path),
        saved_prediction_path=saved_prediction_path,
    )


def test_replay_scores_match_cold_run_under_a_test_transpose(tmp_path, monkeypatch):
    """A label read without the configured transpose has a valid shape and a wrong score."""
    from connectomics.training.lightning import create_datamodule

    raw_aff, _, gt = _build_parity_fixture_arrays()
    transpose = [2, 1, 0]
    disk_label = np.ascontiguousarray(gt.transpose(transpose))
    assert disk_label.shape == gt.shape and not np.array_equal(disk_label, gt)

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "results"
    data_dir.mkdir()
    out_dir.mkdir()
    image_path = data_dir / "sample_vol.h5"
    label_path = data_dir / "sample_vol_label.h5"
    write_hdf5(str(image_path), np.zeros((5, 5, 5), dtype=np.float32), dataset="main")
    write_hdf5(str(label_path), disk_label, dataset="main")

    recorded = _record_saved_metrics(monkeypatch)
    cfg = _make_parity_config(out_dir, image_path, label_path)
    cfg.data.data_transform.val_transpose = transpose
    cfg.data.dataloader.patch_size = [5, 5, 5]
    cfg.system.num_workers = 0
    raw_cache_file = out_dir / "sample_vol" / intermediate_prediction_cache_suffix(cfg)
    final_cache_file = out_dir / "sample_vol" / final_prediction_output_tag(cfg)

    def last_scores() -> tuple[float, float]:
        assert len(recorded) == 1
        scores = recorded.pop()
        return scores["jaccard"], scores["instance_accuracy"]

    # Cold run: the test datamodule loads the label through the configured transpose.
    cold_module = _make_parity_module(cfg, raw_aff)
    datamodule = create_datamodule(cfg, mode="test")
    datamodule.setup("test")
    for batch_idx, batch in enumerate(datamodule.test_dataloader()):
        run_test_step(cold_module, batch, batch_idx)
    assert cold_module._inference_manager.predict_calls == 1
    assert raw_cache_file.exists() and final_cache_file.exists()
    cold = last_scores()
    assert cold == (pytest.approx(1.0), pytest.approx(1.0))

    _forbid_network_construction(monkeypatch)
    _forbid_trainer(monkeypatch)

    # Intermediate-cache replay.
    final_cache_file.unlink()
    assert cache_resolver.try_cache_only_test_execution(cfg, mode="test") is False
    assert cache_resolver.has_cached_predictions_in_output_dir(cfg, "test")
    _dispatch_replay(cfg, tmp_path)
    assert final_cache_file.exists()
    intermediate = last_scores()

    # Final-cache replay: nothing is decoded, the cached segmentation is scored.
    raw_bytes = raw_cache_file.read_bytes()
    raw_cache_file.unlink()
    assert cache_resolver.try_cache_only_test_execution(cfg, mode="test") is False
    assert cache_resolver.has_cached_final_predictions(cfg)
    _dispatch_replay(cfg, tmp_path)
    assert not raw_cache_file.exists()
    final = last_scores()
    raw_cache_file.write_bytes(raw_bytes)

    # Decode-only replay of the same raw prediction.
    cfg_decode = _make_parity_config(
        out_dir / "decode_only", image_path, label_path, load_prediction_path=raw_cache_file
    )
    cfg_decode.data.data_transform.val_transpose = transpose
    cfg_decode.data.dataloader.patch_size = [5, 5, 5]
    cfg_decode.inference.prediction_transform.enabled = False  # already applied to the file
    _dispatch_replay(cfg_decode, tmp_path, saved_prediction_path=str(raw_cache_file))
    decode_only = last_scores()

    assert (intermediate, final, decode_only) == (cold, cold, cold)


def test_final_cache_hit_without_evaluation_returns_without_reading(tmp_path, monkeypatch):
    raw_aff, _, gt = _build_parity_fixture_arrays()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "results"
    data_dir.mkdir()
    out_dir.mkdir()
    image_path = data_dir / "sample_vol.h5"
    label_path = data_dir / "sample_vol_label.h5"
    write_hdf5(str(image_path), np.zeros((5, 5, 5), dtype=np.float32), dataset="main")
    write_hdf5(str(label_path), gt, dataset="main")

    cfg = _make_parity_config(out_dir, image_path, label_path)
    cfg.evaluation.enabled = False
    batch = {
        "image": torch.zeros((1, 1, 5, 5, 5), dtype=torch.float32),
        "image_meta_dict": [{"filename_or_obj": str(image_path)}],
    }
    run_test_step(_make_parity_module(cfg, raw_aff), batch, batch_idx=0)
    assert (out_dir / "sample_vol" / final_prediction_output_tag(cfg)).exists()

    def _no_read(*_args, **_kwargs):
        raise AssertionError("a finished run must not read any volume")

    monkeypatch.setattr("connectomics.data.io.read_volume", _no_read)
    monkeypatch.setattr("connectomics.data.io.io.read_volume", _no_read)
    monkeypatch.setattr("connectomics.runtime.prediction_cache.read_volume", _no_read)

    assert cache_resolver.try_cache_only_test_execution(cfg, mode="test") is True

    # With a score asked for, the same cache is left to the replay driver.
    cfg.evaluation.enabled = True
    assert cache_resolver.try_cache_only_test_execution(cfg, mode="test") is False


def test_replay_driver_returns_the_metrics_lightning_logs(tmp_path):
    import pytorch_lightning as pl

    from connectomics.training.lightning import create_datamodule

    raw_aff, _, gt = _build_parity_fixture_arrays()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "results"
    data_dir.mkdir()
    out_dir.mkdir()
    labels = {"vol_a": gt, "vol_b": np.where(gt == 2, 0, gt)}  # vol_b scores below 1
    for name, label in labels.items():
        write_hdf5(str(data_dir / f"{name}.h5"), np.zeros((5, 5, 5), dtype=np.float32))
        write_hdf5(str(data_dir / f"{name}_label.h5"), label.astype(np.uint32))

    cfg = _make_parity_config(out_dir, data_dir / "vol_a.h5", data_dir / "vol_a_label.h5")
    cfg.data.test.image = [str(data_dir / f"{name}.h5") for name in labels]
    cfg.data.test.label = [str(data_dir / f"{name}_label.h5") for name in labels]
    cfg.data.dataloader.patch_size = [5, 5, 5]
    cfg.system.num_workers = 0
    cfg.evaluation.metrics = ["jaccard", "dice", "adapted_rand", "voi", "instance_accuracy"]
    for name in labels:
        batch = {
            "image": torch.zeros((1, 1, 5, 5, 5), dtype=torch.float32),
            "image_meta_dict": [{"filename_or_obj": str(data_dir / f"{name}.h5")}],
        }
        run_test_step(_make_parity_module(cfg, raw_aff), batch, batch_idx=0)

    # Lightning path: the same module type under a real single-process Trainer.
    lightning_module = _replay_module(cfg, tmp_path)
    # Log through Lightning, not into the replay module's own collector.
    lightning_module.log = MethodType(pl.LightningModule.log, lightning_module)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    (lightning_metrics,) = trainer.test(lightning_module, create_datamodule(cfg, mode="test"))

    replay_metrics = run_prediction_replay(
        _replay_module(cfg, tmp_path), create_datamodule(cfg, mode="test")
    )

    assert set(replay_metrics) == set(lightning_metrics)
    assert {"test_jaccard", "test_voi_split", "test_adapted_rand"} <= set(replay_metrics)
    assert replay_metrics == pytest.approx(lightning_metrics)
    assert replay_metrics["test_jaccard"] < 1.0
