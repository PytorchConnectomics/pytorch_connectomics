"""Regression tests for multi-volume evaluation in test pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from connectomics.config import Config
from connectomics.evaluation import EvaluationContext, compute_test_metrics, run_evaluation_stage
from connectomics.inference.output import resolve_output_filenames
from connectomics.metrics.nerl import import_em_erl
from connectomics.runtime.test_runner import run_test_step
from connectomics.runtime.test_stages import _evaluate_decoded_predictions, _predict_output_head
from connectomics.training.lightning.prediction_crops import _apply_predecode_prediction_crops


@pytest.fixture(autouse=True)
def _dummy_modules_own_cache_lookup(monkeypatch):
    """The dummy modules below stub cache lookup, output naming and the TTA summary as methods."""
    from connectomics.runtime import test_context, test_runner

    monkeypatch.setattr(
        test_context,
        "_resolve_test_output_config",
        lambda module, batch: module._resolve_test_output_config(batch),
    )
    monkeypatch.setattr(
        test_runner,
        "load_cached_predictions",
        lambda module, *args: module._load_cached_predictions(*args),
    )
    monkeypatch.setattr(
        test_runner,
        "_summarize_tta_plan",
        lambda module, image_ndim: module._summarize_tta_plan(image_ndim),
    )


class _DummyInferenceManager:
    def predict_with_tta(
        self,
        images,
        mask=None,
        mask_align_to_image=False,
        requested_head=None,
    ):
        return torch.ones_like(images)

    def is_distributed_tta_sharding_enabled(self):
        return False

    def should_skip_postprocess_on_rank(self):
        return False


class _DummyModule:
    def __init__(self):
        self.device = torch.device("cpu")
        self.cfg = Config()
        self._inference_manager = _DummyInferenceManager()

    def _get_runtime_inference_config(self):
        return self.cfg.inference

    def _get_test_evaluation_config(self):
        return None

    def _resolve_test_output_config(self, _batch):
        return "test", "/tmp/results", "_x1_prediction.h5", ["train-input", "test-input_z29"]

    def _load_cached_predictions(self, _output_dir, _filenames, _cache_suffix, _mode):
        pred = np.zeros((2, 1, 4, 4, 4), dtype=np.uint16)
        return pred, True, "_x1_prediction.h5"

    def _is_test_evaluation_enabled(self):
        return True


def test_predict_output_head_preserves_model_output_dtype():
    class _HalfInferenceManager:
        def predict_with_tta(
            self,
            images,
            mask=None,
            mask_align_to_image=False,
            requested_head=None,
        ):
            return torch.ones((1, 1, 2, 2, 2), dtype=torch.float16)

    module = _DummyModule()
    module._inference_manager = _HalfInferenceManager()

    predictions, reference_shape = _predict_output_head(
        module,
        lazy_sample=False,
        images=torch.zeros((1, 1, 2, 2, 2), dtype=torch.float32),
        mask=None,
        image_path=None,
        mask_path=None,
        mask_align_to_image=False,
        reference_image_shape=(1, 1, 2, 2, 2),
    )

    assert predictions.dtype == np.float16
    assert reference_shape == (2, 2, 2)


def test_run_test_step_evaluates_each_volume_in_multi_volume_batch(monkeypatch):
    module = _DummyModule()
    batch = {
        "image": torch.zeros((2, 1, 4, 4, 4), dtype=torch.float32),
        "label": torch.zeros((2, 1, 4, 4, 4), dtype=torch.float32),
    }

    called_names = []

    def _fake_compute_test_metrics(_module, _decoded_predictions, _labels, volume_name=None):
        called_names.append(volume_name)

    monkeypatch.setattr(
        "connectomics.evaluation.stage.compute_test_metrics",
        _fake_compute_test_metrics,
    )

    out = run_test_step(module, batch, batch_idx=0)
    assert isinstance(out, torch.Tensor)
    assert called_names == ["train-input", "test-input_z29"]


class _NerlModule:
    def __init__(self, graph_path):
        self.device = torch.device("cpu")
        self.cfg = Config()
        self.cfg.evaluation.enabled = True
        self.cfg.evaluation.metrics = ["nerl"]
        self.cfg.data.test.skeleton = str(graph_path)
        self._inference_manager = _DummyInferenceManager()
        self.saved_metrics = None

    def _get_runtime_inference_config(self):
        return self.cfg.inference

    def _get_test_evaluation_config(self):
        return self.cfg.evaluation

    def _is_test_evaluation_enabled(self):
        return True

    def _cfg_value(self, cfg, key, default=None):
        return getattr(cfg, key, default)

    def _cfg_float(self, cfg, key, default):
        return float(getattr(cfg, key, default))

    def _save_metrics_to_file(self, metrics_dict):
        self.saved_metrics = dict(metrics_dict)

    def log(self, *args, **kwargs):
        return None


def _evaluation_context(module, *, metrics_sink=None):
    return EvaluationContext(
        cfg=module.cfg,
        evaluation_cfg=module._get_test_evaluation_config(),
        inference_cfg=module._get_runtime_inference_config(),
        device=module.device,
        enabled=module._is_test_evaluation_enabled(),
        metrics_sink=metrics_sink,
        log_fn=getattr(module, "log", None),
    )


def test_run_evaluation_stage_accepts_plain_context_and_arrays():
    cfg = Config()
    cfg.evaluation.enabled = True
    cfg.evaluation.metrics = ["accuracy"]
    saved_metrics = []
    context = EvaluationContext(
        cfg=cfg,
        evaluation_cfg=cfg.evaluation,
        inference_cfg=cfg.inference,
        enabled=True,
        metrics_sink=lambda metrics: saved_metrics.append(dict(metrics)),
    )
    decoded = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    labels = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)

    result = run_evaluation_stage(
        context,
        decoded,
        labels,
        filenames=["plain"],
        batch_idx=0,
    )

    assert result.computed is True
    assert saved_metrics[0]["volume_name"] == "plain"
    assert saved_metrics[0]["accuracy"] == 1.0


@pytest.mark.parametrize("metric", ["tube", "morphology"])
def test_test_pipeline_dispatches_gt_free_evaluation_without_labels(monkeypatch, metric):
    module = _DummyModule()
    module.cfg.evaluation.enabled = True
    module.cfg.evaluation.metrics = [metric]
    module._get_test_evaluation_config = lambda: module.cfg.evaluation
    captured = {}

    def fake_run_evaluation_stage(
        context,
        decoded_predictions,
        labels,
        *,
        filenames,
        batch_idx,
    ):
        captured["metrics"] = context.requested_metrics
        captured["shape"] = decoded_predictions.shape
        captured["labels"] = labels
        captured["filenames"] = filenames
        captured["batch_idx"] = batch_idx
        return type("Result", (), {"duration_s": 0.0})()

    monkeypatch.setattr(
        "connectomics.runtime.test_stages.run_evaluation_stage",
        fake_run_evaluation_stage,
    )

    _evaluate_decoded_predictions(
        module,
        np.zeros((4, 4, 4), dtype=np.uint16),
        labels=None,
        filenames=["vol0"],
        batch_idx=3,
    )

    assert captured == {
        "metrics": {metric},
        "shape": (4, 4, 4),
        "labels": None,
        "filenames": ["vol0"],
        "batch_idx": 3,
    }


def test_compute_test_metrics_supports_nerl_without_dense_labels(tmp_path):
    pytest.importorskip("em_erl")
    ERLGraph, _, _ = import_em_erl()
    graph_path = tmp_path / "gt_graph.npz"
    graph = ERLGraph(
        skeleton_id=np.array([10, 20], dtype=np.uint64),
        skeleton_len=np.array([1.0, 1.0], dtype=np.float64),
        node_skeleton_index=np.array([0, 0, 1, 1], dtype=np.uint32),
        node_coords_zyx=np.array(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
            ],
            dtype=np.float32,
        ),
        edge_u=np.array([0, 2], dtype=np.uint32),
        edge_v=np.array([1, 3], dtype=np.uint32),
        edge_len=np.array([1.0, 1.0], dtype=np.float32),
        edge_ptr=np.array([0, 1, 2], dtype=np.uint64),
    )
    graph.save_npz(graph_path)

    module = _NerlModule(graph_path)
    decoded = np.zeros((1, 2, 2), dtype=np.uint32)
    decoded[0, 0, :] = 1
    decoded[0, 1, :] = 2

    compute_test_metrics(
        _evaluation_context(module, metrics_sink=module._save_metrics_to_file),
        decoded,
        labels=None,
        volume_name="sample",
    )

    assert module.saved_metrics is not None
    assert module.saved_metrics["volume_name"] == "sample"
    assert module.saved_metrics["nerl"] == 1.0
    assert module.saved_metrics["nerl_erl"] == 1.0
    assert module.saved_metrics["nerl_max_erl"] == 1.0
    assert module.saved_metrics["nerl_pred_erl"] == 1.0
    assert module.saved_metrics["nerl_gt_erl"] == 1.0
    np.testing.assert_allclose(
        module.saved_metrics["nerl_per_gt_erl"],
        np.array([[1.0, 1.0], [1.0, 1.0]]),
    )
    np.testing.assert_array_equal(
        module.saved_metrics["nerl_gt_segment_ids"],
        np.array([10, 20], dtype=np.uint64),
    )


def test_compute_test_metrics_supports_banis_skeleton_pickle(tmp_path):
    pytest.importorskip("em_erl")
    nx = pytest.importorskip("networkx")
    import pickle

    skeleton_path = tmp_path / "skeleton.pkl"
    skeleton = nx.Graph()
    skeleton.add_node(0, id=10, index_position=(0, 0, 0))
    skeleton.add_node(1, id=10, index_position=(0, 0, 1))
    skeleton.add_node(2, id=20, index_position=(0, 1, 0))
    skeleton.add_node(3, id=20, index_position=(0, 1, 1))
    skeleton.add_edge(0, 1, edge_length=1.0)
    skeleton.add_edge(2, 3, edge_length=1.0)
    with open(skeleton_path, "wb") as f:
        pickle.dump(skeleton, f)

    module = _NerlModule(skeleton_path)
    decoded = np.zeros((1, 2, 2), dtype=np.uint32)
    decoded[0, 0, :] = 1
    decoded[0, 1, :] = 2

    compute_test_metrics(
        _evaluation_context(module, metrics_sink=module._save_metrics_to_file),
        decoded,
        labels=None,
        volume_name="sample",
    )

    assert module.saved_metrics is not None
    assert module.saved_metrics["nerl"] == 1.0
    np.testing.assert_allclose(
        module.saved_metrics["nerl_per_gt_erl"],
        np.array([[1.0, 1.0], [1.0, 1.0]]),
    )


class _CroppingModule:
    def __init__(self):
        self.device = torch.device("cpu")
        self.cfg = Config()
        self.cfg.inference.model.crop_pad = [1, 2, 3]
        self._inference_manager = _DummyInferenceManager()

    def _get_runtime_inference_config(self):
        return self.cfg.inference

    def _get_test_evaluation_config(self):
        return None

    def _resolve_test_output_config(self, _batch):
        return "test", "/tmp/results", "_x1_prediction.h5", ["sample"]

    def _load_cached_predictions(self, _output_dir, _filenames, _cache_suffix, _mode):
        return None, False, ""

    def _summarize_tta_plan(self, _image_ndim):
        return "disabled"

    def _is_test_evaluation_enabled(self):
        return True


def test_run_test_step_crops_predictions_by_postprocessing_crop_pad(monkeypatch):
    module = _CroppingModule()
    batch = {
        "image": torch.zeros((1, 1, 6, 8, 10), dtype=torch.float32),
        "label": torch.zeros((1, 1, 4, 4, 4), dtype=torch.float32),
    }

    captured = {}

    def _fake_process_decoding_postprocessing(
        _module,
        predictions_np,
        *,
        filenames,
        mode,
        batch_meta,
        save_final_predictions,
    ):
        captured["predictions_shape"] = tuple(predictions_np.shape)
        return predictions_np

    def _fake_evaluate_decoded_predictions(
        _module,
        decoded_predictions,
        labels,
        *,
        filenames,
        batch_idx,
    ):
        captured["decoded_shape"] = tuple(decoded_predictions.shape)
        captured["label_shape"] = tuple(labels.shape)

    monkeypatch.setattr(
        "connectomics.runtime.test_runner._process_decoding_postprocessing",
        _fake_process_decoding_postprocessing,
    )
    monkeypatch.setattr(
        "connectomics.runtime.test_runner._evaluate_decoded_predictions",
        _fake_evaluate_decoded_predictions,
    )

    out = run_test_step(module, batch, batch_idx=0)

    assert isinstance(out, torch.Tensor)
    assert captured["predictions_shape"] == (1, 1, 4, 4, 4)
    assert captured["decoded_shape"] == (1, 1, 4, 4, 4)
    assert captured["label_shape"] == (1, 1, 4, 4, 4)


def test_predecode_crop_compacts_prediction_storage():
    module = _CroppingModule()
    predictions = np.arange(1 * 1 * 6 * 8 * 10, dtype=np.float32).reshape(1, 1, 6, 8, 10)

    cropped, reference_shape = _apply_predecode_prediction_crops(
        module,
        predictions,
        reference_image_shape=(1, 1, 6, 8, 10),
        item_name="predictions",
    )

    assert tuple(cropped.shape) == (1, 1, 4, 4, 4)
    assert reference_shape == (4, 4, 4)
    assert not np.shares_memory(cropped, predictions)
    assert cropped.flags.c_contiguous


class _AffinityCroppingModule:
    def __init__(self):
        self.device = torch.device("cpu")
        self.cfg = Config()
        self.cfg.data.label_transform.targets = [
            {
                "name": "affinity",
                "kwargs": {
                    "offsets": ["1-0-0", "0-1-0", "0-0-1"],
                    "affinity_mode": "deepem",
                },
            }
        ]
        self._inference_manager = _DummyInferenceManager()

    def _get_runtime_inference_config(self):
        return self.cfg.inference

    def _get_test_evaluation_config(self):
        return None

    def _resolve_test_output_config(self, _batch):
        return "test", "/tmp/results", "_x1_prediction.h5", ["sample"]

    def _load_cached_predictions(self, _output_dir, _filenames, _cache_suffix, _mode):
        return None, False, ""

    def _summarize_tta_plan(self, _image_ndim):
        return "disabled"

    def _is_test_evaluation_enabled(self):
        return True


def test_run_test_step_crops_affinity_predictions_and_labels(monkeypatch):
    module = _AffinityCroppingModule()
    batch = {
        "image": torch.zeros((1, 3, 5, 5, 5), dtype=torch.float32),
        "label": torch.zeros((1, 3, 5, 5, 5), dtype=torch.float32),
    }

    captured = {}

    def _fake_process_decoding_postprocessing(
        _module,
        predictions_np,
        *,
        filenames,
        mode,
        batch_meta,
        save_final_predictions,
    ):
        captured["predictions_shape"] = tuple(predictions_np.shape)
        return predictions_np

    def _fake_evaluate_decoded_predictions(
        _module,
        decoded_predictions,
        labels,
        *,
        filenames,
        batch_idx,
    ):
        captured["decoded_shape"] = tuple(decoded_predictions.shape)
        captured["label_shape"] = tuple(labels.shape)

    monkeypatch.setattr(
        "connectomics.runtime.test_runner._process_decoding_postprocessing",
        _fake_process_decoding_postprocessing,
    )
    monkeypatch.setattr(
        "connectomics.runtime.test_runner._evaluate_decoded_predictions",
        _fake_evaluate_decoded_predictions,
    )

    out = run_test_step(module, batch, batch_idx=0)

    assert isinstance(out, torch.Tensor)
    assert captured["predictions_shape"] == (1, 3, 4, 4, 4)
    assert captured["decoded_shape"] == (1, 3, 4, 4, 4)
    assert captured["label_shape"] == (1, 3, 4, 4, 4)


class _SelectedBanisAffinityCroppingModule(_AffinityCroppingModule):
    def __init__(self):
        super().__init__()
        self.cfg.inference.model.select_channel = [2, 1, 0]
        self.cfg.data.label_transform.targets = [
            {
                "name": "affinity",
                "kwargs": {
                    "offsets": [
                        "0-0-1",
                        "0-1-0",
                        "1-0-0",
                        "0-0-10",
                        "0-10-0",
                        "10-0-0",
                    ],
                    "affinity_mode": "banis",
                },
            }
        ]


def test_run_test_step_banis_affinity_keeps_full_shape(monkeypatch):
    module = _SelectedBanisAffinityCroppingModule()
    batch = {
        "image": torch.zeros((1, 3, 5, 5, 5), dtype=torch.float32),
        "label": torch.zeros((1, 3, 5, 5, 5), dtype=torch.float32),
    }

    captured = {}

    def _fake_process_decoding_postprocessing(
        _module,
        predictions_np,
        *,
        filenames,
        mode,
        batch_meta,
        save_final_predictions,
    ):
        captured["predictions_shape"] = tuple(predictions_np.shape)
        return predictions_np

    def _fake_evaluate_decoded_predictions(
        _module,
        decoded_predictions,
        labels,
        *,
        filenames,
        batch_idx,
    ):
        captured["label_shape"] = tuple(labels.shape)

    monkeypatch.setattr(
        "connectomics.runtime.test_runner._process_decoding_postprocessing",
        _fake_process_decoding_postprocessing,
    )
    monkeypatch.setattr(
        "connectomics.runtime.test_runner._evaluate_decoded_predictions",
        _fake_evaluate_decoded_predictions,
    )

    out = run_test_step(module, batch, batch_idx=0)

    assert isinstance(out, torch.Tensor)
    assert captured["predictions_shape"] == (1, 3, 5, 5, 5)
    assert captured["label_shape"] == (1, 3, 5, 5, 5)


class _AsymmetricPostprocessAffinityModule:
    def __init__(self):
        self.device = torch.device("cpu")
        self.cfg = Config()
        self.cfg.inference.model.crop_pad = [0, 1, 1, 2, 1, 2]
        self.cfg.data.label_transform.targets = [
            {
                "name": "affinity",
                "kwargs": {
                    "offsets": ["1-0-0", "0-1-0", "0-0-1"],
                    "affinity_mode": "deepem",
                },
            }
        ]
        self._inference_manager = _DummyInferenceManager()

    def _get_runtime_inference_config(self):
        return self.cfg.inference

    def _get_test_evaluation_config(self):
        return None

    def _resolve_test_output_config(self, _batch):
        return "test", "/tmp/results", "_x1_prediction.h5", ["sample"]

    def _load_cached_predictions(self, _output_dir, _filenames, _cache_suffix, _mode):
        return None, False, ""

    def _summarize_tta_plan(self, _image_ndim):
        return "disabled"

    def _is_test_evaluation_enabled(self):
        return True


def test_run_test_step_combines_asymmetric_crop_pad_with_affinity_crop(monkeypatch):
    module = _AsymmetricPostprocessAffinityModule()
    batch = {
        "image": torch.zeros((1, 3, 6, 8, 8), dtype=torch.float32),
        "label": torch.zeros((1, 3, 4, 4, 4), dtype=torch.float32),
    }

    captured = {}

    def _fake_process_decoding_postprocessing(
        _module,
        predictions_np,
        *,
        filenames,
        mode,
        batch_meta,
        save_final_predictions,
    ):
        captured["predictions_shape"] = tuple(predictions_np.shape)
        return predictions_np

    def _fake_evaluate_decoded_predictions(
        _module,
        decoded_predictions,
        labels,
        *,
        filenames,
        batch_idx,
    ):
        captured["decoded_shape"] = tuple(decoded_predictions.shape)
        captured["label_shape"] = tuple(labels.shape)

    monkeypatch.setattr(
        "connectomics.runtime.test_runner._process_decoding_postprocessing",
        _fake_process_decoding_postprocessing,
    )
    monkeypatch.setattr(
        "connectomics.runtime.test_runner._evaluate_decoded_predictions",
        _fake_evaluate_decoded_predictions,
    )

    out = run_test_step(module, batch, batch_idx=0)

    assert isinstance(out, torch.Tensor)
    assert captured["predictions_shape"] == (1, 3, 4, 4, 4)
    assert captured["decoded_shape"] == (1, 3, 4, 4, 4)
    assert captured["label_shape"] == (1, 3, 4, 4, 4)


class _SavedPredictionPathCroppingModule:
    def __init__(self):
        self.device = torch.device("cpu")
        self.cfg = Config()
        self.cfg.inference.model.crop_pad = [1, 2, 3]
        self.cfg.decoding.load_prediction_path = "/tmp/raw_affinity_prediction.h5"
        self._inference_manager = _DummyInferenceManager()

    def _get_runtime_inference_config(self):
        return self.cfg.inference

    def _get_test_evaluation_config(self):
        return None

    def _resolve_test_output_config(self, _batch):
        return "test", "/tmp/results", "_x1_prediction.h5", ["sample"]

    def _load_cached_predictions(self, _output_dir, _filenames, _cache_suffix, _mode):
        pred = np.zeros((1, 1, 6, 8, 10), dtype=np.uint16)
        return pred, True, "_prediction.h5"

    def _is_test_evaluation_enabled(self):
        return True


def test_run_test_step_crops_input_prediction_path_before_decode(monkeypatch):
    module = _SavedPredictionPathCroppingModule()
    batch = {
        "image": torch.zeros((1, 1, 6, 8, 10), dtype=torch.float32),
        "label": torch.zeros((1, 1, 4, 4, 4), dtype=torch.float32),
    }

    captured = {}

    def _fake_process_decoding_postprocessing(
        _module,
        predictions_np,
        *,
        filenames,
        mode,
        batch_meta,
        save_final_predictions,
    ):
        captured["predictions_shape"] = tuple(predictions_np.shape)
        return predictions_np

    def _fake_evaluate_decoded_predictions(
        _module,
        decoded_predictions,
        labels,
        *,
        filenames,
        batch_idx,
    ):
        captured["decoded_shape"] = tuple(decoded_predictions.shape)
        captured["label_shape"] = tuple(labels.shape)

    monkeypatch.setattr(
        "connectomics.runtime.test_runner._process_decoding_postprocessing",
        _fake_process_decoding_postprocessing,
    )
    monkeypatch.setattr(
        "connectomics.runtime.test_runner._evaluate_decoded_predictions",
        _fake_evaluate_decoded_predictions,
    )

    out = run_test_step(module, batch, batch_idx=0)

    assert isinstance(out, torch.Tensor)
    assert captured["predictions_shape"] == (1, 1, 4, 4, 4)
    assert captured["decoded_shape"] == (1, 1, 4, 4, 4)
    assert captured["label_shape"] == (1, 1, 4, 4, 4)


class _ListBatchModule:
    def __init__(self):
        self.device = torch.device("cpu")
        self.cfg = Config()
        self._inference_manager = _DummyInferenceManager()

    def _get_runtime_inference_config(self):
        return self.cfg.inference

    def _get_test_evaluation_config(self):
        return None

    def _resolve_test_output_config(self, batch):
        filenames = resolve_output_filenames(self.cfg, batch, global_step=0)
        return "test", "/tmp/results", "_x1_prediction.h5", filenames

    def _load_cached_predictions(self, _output_dir, _filenames, _cache_suffix, _mode):
        return None, False, ""

    def _summarize_tta_plan(self, _image_ndim):
        return "disabled"

    def _is_test_evaluation_enabled(self):
        return False


def test_run_test_step_handles_unstacked_list_batches(monkeypatch):
    module = _ListBatchModule()
    batch = {
        "image": [
            torch.zeros((1, 4, 4, 4), dtype=torch.float32),
            torch.zeros((1, 5, 6, 6), dtype=torch.float32),
        ],
        "label": [
            torch.zeros((1, 4, 4, 4), dtype=torch.float32),
            torch.zeros((1, 5, 6, 6), dtype=torch.float32),
        ],
        "image_meta_dict": [
            {"filename_or_obj": "/tmp/vol_a.h5"},
            {"filename_or_obj": "/tmp/vol_b.h5"},
        ],
    }

    seen = []

    def _fake_process_decoding_postprocessing(
        _module,
        predictions_np,
        *,
        filenames,
        mode,
        batch_meta,
        save_final_predictions,
    ):
        assert mode == "test"
        assert batch_meta and len(batch_meta) == 1
        seen.append(("decode", filenames[0], tuple(predictions_np.shape)))
        return predictions_np

    def _fake_evaluate_decoded_predictions(
        _module,
        decoded_predictions,
        labels,
        *,
        filenames,
        batch_idx,
    ):
        seen.append(
            ("eval", filenames[0], tuple(decoded_predictions.shape), tuple(labels.shape), batch_idx)
        )

    monkeypatch.setattr(
        "connectomics.runtime.test_runner._process_decoding_postprocessing",
        _fake_process_decoding_postprocessing,
    )
    monkeypatch.setattr(
        "connectomics.runtime.test_runner._evaluate_decoded_predictions",
        _fake_evaluate_decoded_predictions,
    )

    out = run_test_step(module, batch, batch_idx=3)

    assert isinstance(out, torch.Tensor)
    assert seen == [
        ("decode", "vol_a", (1, 1, 4, 4, 4)),
        ("eval", "vol_a", (1, 1, 4, 4, 4), (1, 1, 4, 4, 4), 6),
        ("decode", "vol_b", (1, 1, 5, 6, 6)),
        ("eval", "vol_b", (1, 1, 5, 6, 6), (1, 1, 5, 6, 6), 7),
    ]


class _MaskCheckingInferenceManager(_DummyInferenceManager):
    def predict_with_tta(
        self,
        images,
        mask=None,
        mask_align_to_image=False,
        requested_head=None,
    ):
        assert torch.is_tensor(mask)
        assert mask.ndim in (images.ndim - 1, images.ndim)
        return torch.ones_like(images)


class _MaskListBatchModule(_ListBatchModule):
    def __init__(self):
        super().__init__()
        self._inference_manager = _MaskCheckingInferenceManager()


def test_run_test_step_coerces_singleton_list_masks(monkeypatch):
    module = _MaskListBatchModule()
    batch = {
        "image": [torch.zeros((1, 4, 4, 4), dtype=torch.float32)],
        "mask": [[torch.ones((1, 4, 4, 4), dtype=torch.float32)]],
        "image_meta_dict": [{"filename_or_obj": "/tmp/vol_mask.h5"}],
    }

    monkeypatch.setattr(
        "connectomics.runtime.test_runner._process_decoding_postprocessing",
        lambda _module, predictions_np, **kwargs: predictions_np,
    )
    monkeypatch.setattr(
        "connectomics.runtime.test_runner._evaluate_decoded_predictions",
        lambda *_args, **_kwargs: None,
    )

    out = run_test_step(module, batch, batch_idx=0)
    assert isinstance(out, torch.Tensor)


class _SaveAllHeadsInferenceManager:
    def __init__(self):
        self.requested_heads = []

    def predict_with_tta(
        self,
        images,
        mask=None,
        mask_align_to_image=False,
        requested_head=None,
    ):
        self.requested_heads.append(requested_head)
        if requested_head == "sdt":
            return torch.full((images.shape[0], 1, *images.shape[2:]), 7.0, dtype=images.dtype)
        return torch.full((images.shape[0], 2, *images.shape[2:]), 3.0, dtype=images.dtype)

    def is_distributed_tta_sharding_enabled(self):
        return False

    def should_skip_postprocess_on_rank(self):
        return False


class _SaveAllHeadsModule:
    def __init__(self):
        self.device = torch.device("cpu")
        self.cfg = Config()
        self.cfg.model.out_channels = 3
        self.cfg.model.primary_head = "affinity"
        self.cfg.model.heads = {
            "affinity": {"out_channels": 2, "num_blocks": 0},
            "sdt": {"out_channels": 1, "num_blocks": 0},
        }
        self.cfg.inference.model.head = "affinity"
        self.cfg.inference.save_results = True
        self.cfg.inference.save_all_heads = True
        self._inference_manager = _SaveAllHeadsInferenceManager()

    def _get_runtime_inference_config(self):
        return self.cfg.inference

    def _get_test_evaluation_config(self):
        return None

    def _resolve_test_output_config(self, _batch):
        return "test", "/tmp/results", "_x1_prediction.h5", ["sample"]

    def _load_cached_predictions(self, _output_dir, _filenames, _cache_suffix, _mode):
        return None, False, ""

    def _summarize_tta_plan(self, _image_ndim):
        return "disabled"

    def _is_test_evaluation_enabled(self):
        return False


def test_run_test_step_saves_all_named_output_heads(monkeypatch):
    module = _SaveAllHeadsModule()
    batch = {
        "image": torch.zeros((1, 1, 4, 4, 4), dtype=torch.float32),
    }

    saved = []

    def _fake_write_outputs(_cfg, predictions_np, filenames, *, suffix, mode, batch_meta):
        saved.append((tuple(predictions_np.shape), tuple(filenames), suffix, mode))

    monkeypatch.setattr(
        "connectomics.runtime.test_stages.write_outputs",
        _fake_write_outputs,
    )
    monkeypatch.setattr(
        "connectomics.runtime.test_runner._process_decoding_postprocessing",
        lambda _module, predictions_np, **kwargs: predictions_np,
    )
    monkeypatch.setattr(
        "connectomics.runtime.test_runner._evaluate_decoded_predictions",
        lambda *_args, **_kwargs: None,
    )

    out = run_test_step(module, batch, batch_idx=0)

    assert isinstance(out, torch.Tensor)
    assert module._inference_manager.requested_heads == ["affinity", "sdt"]
    assert saved == [
        ((1, 2, 4, 4, 4), ("sample",), "raw_x1_head-affinity.h5", "test"),
        ((1, 1, 4, 4, 4), ("sample",), "raw_x1_head-sdt.h5", "test"),
    ]
