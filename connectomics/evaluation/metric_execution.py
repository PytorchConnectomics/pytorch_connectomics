"""Evaluation metric execution helpers."""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np

from .context import EvaluationContext

logger = logging.getLogger(__name__)


def align_metric_arrays(
    pred: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.squeeze(pred)
    labels = np.squeeze(labels)

    if pred.shape == labels.shape:
        return pred, labels

    logger.warning("Shape mismatch: pred=%s, labels=%s", pred.shape, labels.shape)
    if pred.ndim == labels.ndim - 1:
        pred = pred[np.newaxis]
    elif labels.ndim == pred.ndim - 1:
        labels = labels[np.newaxis]

    if pred.shape != labels.shape:
        raise ValueError(
            "Cannot compute metrics: incompatible shapes after alignment, "
            f"pred={tuple(pred.shape)}, labels={tuple(labels.shape)}"
        )

    return pred, labels


def is_instance_segmentation(pred: np.ndarray) -> bool:
    return np.issubdtype(pred.dtype, np.integer) or (
        pred.dtype == np.float32 and float(pred.max()) > 1.0
    )


def compute_instance_metrics(
    context: EvaluationContext,
    pred: np.ndarray,
    labels: np.ndarray,
    volume_prefix: str,
    metrics_dict: Dict[str, Any],
    instance_iou_threshold: float,
) -> None:
    from connectomics.utils.dependencies import require_optional_packages

    if context.requested_metrics & {
        "adapted_rand",
        "voi",
        "instance_accuracy",
        "instance_accuracy_detail",
    }:
        require_optional_packages("compute_instance_metrics", [("scipy", "scipy")])
    from ..metrics.segmentation_numpy import (
        adapted_rand_and_voi,
        instance_matching,
        instance_matching_simple,
        voi,
    )

    want_are = context.metric_requested("adapted_rand")
    want_voi = context.metric_requested("voi")
    if want_are or want_voi:
        # The label-overlap table dominates both metrics; build it once when both are on.
        if want_are and want_voi:
            are_raw, prec_raw, rec_raw, split, merge = adapted_rand_and_voi(pred, labels)
        elif want_are:
            from ..metrics.segmentation_numpy import adapted_rand

            are_raw, prec_raw, rec_raw = adapted_rand(pred, labels, all_stats=True)
        else:
            split, merge = voi(pred, labels)

    adapted_rand_metric = context.metric("adapted_rand")
    if want_are:
        are_score = float(are_raw)
        are_prec = float(prec_raw)
        are_rec = float(rec_raw)
        logger.info("%sAdapted Rand Error: %.6f", volume_prefix, are_score)
        logger.info("%s  adapted_rand_error: %.6f", volume_prefix, are_score)
        logger.info("%s  adapted_rand_precision: %.6f", volume_prefix, are_prec)
        logger.info("%s  adapted_rand_recall: %.6f", volume_prefix, are_rec)

        metrics_dict["adapted_rand_error"] = are_score
        if adapted_rand_metric is not None:
            adapted_rand_metric.update_scores(are_score, are_prec, are_rec)

    voi_metric = context.metric("voi")
    if want_voi:
        logger.info("%sVOI Split: %.6f", volume_prefix, split)
        logger.info("%sVOI Merge: %.6f", volume_prefix, merge)
        logger.info("%sVOI Total: %.6f", volume_prefix, split + merge)

        metrics_dict["voi_split"] = split
        metrics_dict["voi_merge"] = merge
        metrics_dict["voi_total"] = split + merge

        if voi_metric is not None:
            voi_metric.update_scores(split, merge)

    if context.metric_requested("instance_accuracy") or context.metric_requested(
        "instance_accuracy_detail"
    ):
        # Instance matching counts label overlaps in the native integer dtype; only a
        # non-integer array (float instance IDs) is converted.
        pred_np = pred if np.issubdtype(pred.dtype, np.integer) else pred.astype(np.int64)
        labels_np = labels if np.issubdtype(labels.dtype, np.integer) else labels.astype(np.int64)

    instance_accuracy_metric = context.metric("instance_accuracy")
    if context.metric_requested("instance_accuracy"):
        stats = instance_matching(
            labels_np,
            pred_np,
            thresh=instance_iou_threshold,
            criterion="iou",
        )
        logger.info("%sInstance Accuracy: %.6f", volume_prefix, stats["accuracy"])
        metrics_dict["instance_accuracy"] = stats["accuracy"]

        if instance_accuracy_metric is not None:
            instance_accuracy_metric.update_counts(stats["tp"], stats["fp"], stats["fn"])

    instance_accuracy_detail_metric = context.metric("instance_accuracy_detail")
    if context.metric_requested("instance_accuracy_detail"):
        stats_simple = instance_matching_simple(
            labels_np,
            pred_np,
            thresh=instance_iou_threshold,
            criterion="iou",
        )
        logger.info(
            "%sInstance Accuracy (Detail): %.6f [relaxed, non-Hungarian]",
            volume_prefix,
            stats_simple["accuracy"],
        )
        logger.info("%s  Precision: %.6f", volume_prefix, stats_simple["precision"])
        logger.info("%s  Recall: %.6f", volume_prefix, stats_simple["recall"])
        logger.info("%s  F1: %.6f", volume_prefix, stats_simple["f1"])

        metrics_dict["instance_accuracy_detail"] = stats_simple["accuracy"]
        metrics_dict["instance_precision_detail"] = stats_simple["precision"]
        metrics_dict["instance_recall_detail"] = stats_simple["recall"]
        metrics_dict["instance_f1_detail"] = stats_simple["f1"]

        if instance_accuracy_detail_metric is not None:
            instance_accuracy_detail_metric.update_counts(
                stats_simple["tp"], stats_simple["fp"], stats_simple["fn"]
            )


def compute_binary_metrics(
    context: EvaluationContext,
    pred: np.ndarray,
    labels: np.ndarray,
    volume_prefix: str,
    metrics_dict: Dict[str, Any],
    prediction_threshold: float,
) -> None:
    requested = [name for name in ("jaccard", "dice", "accuracy") if context.metric_requested(name)]
    if not requested:
        return

    if float(pred.min()) >= 0.0 and float(pred.max()) <= 1.0:
        pred_binary = pred > prediction_threshold
    else:
        from ..utils.dependencies import is_package_available

        logits: np.ndarray = pred.astype(np.float32, copy=False)
        if is_package_available("scipy"):
            from scipy.special import expit

            probabilities = expit(logits)
        else:
            probabilities = np.exp(-np.logaddexp(0, -logits))
        pred_binary = probabilities > prediction_threshold
    labels_binary = labels > prediction_threshold if float(labels.max()) <= 1.0 else labels > 0

    # One pass over the volume serves all three scores.
    tp = int(np.count_nonzero(pred_binary & labels_binary))
    fp = int(np.count_nonzero(pred_binary)) - tp
    fn = int(np.count_nonzero(labels_binary)) - tp
    tn = pred_binary.size - tp - fp - fn

    def _ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    scores = {
        "jaccard": _ratio(tp, tp + fp + fn),
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": _ratio(tp + tn, pred_binary.size),
    }
    for name in requested:
        logger.info("%s%s: %.6f", volume_prefix, name.capitalize(), scores[name])
        metrics_dict[name] = scores[name]
        metric = context.metric(name)
        if metric is not None:
            metric.update_counts(tp, fp, fn, tn)


__all__ = [
    "align_metric_arrays",
    "compute_binary_metrics",
    "compute_instance_metrics",
    "is_instance_segmentation",
]
