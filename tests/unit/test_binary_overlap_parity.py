"""Numpy binary scores and the count-based aggregator must match torchmetrics."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torchmetrics
import torchmetrics.functional as F

from connectomics.evaluation import EvaluationContext
from connectomics.evaluation.metric_execution import compute_binary_metrics
from connectomics.metrics.metrics_seg import BinaryOverlap

NAMES = ("jaccard", "dice", "accuracy")
REFERENCE = {"jaccard": F.jaccard_index, "dice": F.f1_score, "accuracy": F.accuracy}


def _context(metrics=None):
    return EvaluationContext(
        cfg=SimpleNamespace(),
        evaluation_cfg=SimpleNamespace(enabled=True, metrics=list(NAMES)),
        enabled=True,
        metrics=metrics or {},
    )


def _volumes(seed, logits):
    rng = np.random.default_rng(seed)
    labels = (rng.random((6, 12, 12)) > 0.6).astype(np.uint8)
    pred = rng.random((6, 12, 12)).astype(np.float32)
    if logits:
        pred = (pred - 0.5) * 8
    return pred, labels


@pytest.mark.parametrize("logits", [False, True])
def test_per_volume_scores_match_torchmetrics(logits):
    pred, labels = _volumes(0, logits)
    out = {}
    compute_binary_metrics(_context(), pred, labels, "", out, prediction_threshold=0.5)
    pred_t = torch.from_numpy(pred)
    pred_binary = ((torch.sigmoid(pred_t) if logits else pred_t) > 0.5).long()
    for name in NAMES:
        expected = REFERENCE[name](pred_binary, torch.from_numpy(labels).long(), task="binary")
        assert out[name] == pytest.approx(expected.item(), abs=1e-6)


def test_empty_masks_score_zero_overlap_like_torchmetrics():
    zeros = np.zeros((2, 4, 4), dtype=np.float32)
    out = {}
    compute_binary_metrics(_context(), zeros, zeros, "", out, prediction_threshold=0.5)
    assert out == {"jaccard": 0.0, "dice": 0.0, "accuracy": 1.0}


def test_aggregate_over_volumes_matches_torchmetrics_pooling():
    ours = {name: BinaryOverlap(name) for name in NAMES}
    reference = {
        "jaccard": torchmetrics.JaccardIndex(task="binary"),
        "dice": torchmetrics.F1Score(task="binary"),
        "accuracy": torchmetrics.Accuracy(task="binary"),
    }
    context = _context(ours)
    for seed in (1, 2):
        pred, labels = _volumes(seed, logits=False)
        compute_binary_metrics(context, pred, labels, "", {}, prediction_threshold=0.5)
        for metric in reference.values():
            metric.update(torch.from_numpy(pred > 0.5).long(), torch.from_numpy(labels).long())
    for name in NAMES:
        assert ours[name].compute().item() == pytest.approx(
            reference[name].compute().item(), abs=1e-6
        )


def test_update_counts_invalidates_cached_compute():
    metric = BinaryOverlap("jaccard")
    metric.update_counts(1, 1, 0, 0)
    assert metric.compute().item() == pytest.approx(0.5)
    metric.update_counts(2, 0, 0, 0)
    assert metric.compute().item() == pytest.approx(0.75)
