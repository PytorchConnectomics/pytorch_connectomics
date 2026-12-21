"""Epoch-end Lightning logging of the aggregated test metrics.

Evaluation computes per-volume scores in numpy and feeds them to the torchmetrics
aggregators owned by ``ConnectomicsModule``; logging those aggregators (and syncing them
across ranks) is Lightning's business, so it lives here and not in ``connectomics.evaluation``.
"""

from __future__ import annotations

from typing import Any

import torch
import torchmetrics

from ..evaluation import EvaluationContext


def _compute_metric_without_dist_sync(metric: torchmetrics.Metric) -> Any:
    """Compute a ``torchmetrics.Metric`` locally without distributed collectives."""
    prev_to_sync = getattr(metric, "_to_sync", None)
    prev_sync_on_compute = getattr(metric, "sync_on_compute", None)
    try:
        if prev_to_sync is not None:
            metric._to_sync = False
        if prev_sync_on_compute is not None:
            metric.sync_on_compute = False
        return metric.compute()
    finally:
        if prev_to_sync is not None:
            metric._to_sync = prev_to_sync
        if prev_sync_on_compute is not None:
            metric.sync_on_compute = prev_sync_on_compute


def _metric_value_for_logging(metric: Any, *, sync_dist: bool) -> Any:
    if not sync_dist and isinstance(metric, torchmetrics.Metric):
        return _compute_metric_without_dist_sync(metric)
    return metric


def log_test_epoch_metrics(context: EvaluationContext) -> None:
    """Log aggregated test metrics once after all ranks finish processing."""
    if not context.is_enabled:
        return

    is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_dist else 0
    if context.distributed_single_volume_sharding and rank != 0:
        return
    sync_dist = not context.distributed_single_volume_sharding

    adapted_rand_metric = context.metric("adapted_rand")
    if isinstance(adapted_rand_metric, torchmetrics.Metric):
        epoch_stats = (
            _compute_metric_without_dist_sync(adapted_rand_metric)
            if not sync_dist
            else adapted_rand_metric.compute()
        )
        if isinstance(epoch_stats, dict):
            context.log_metric(
                "test_adapted_rand",
                epoch_stats["adapted_rand_error"],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=sync_dist,
            )
            context.log_metric(
                "test_adapted_rand_precision",
                epoch_stats["adapted_rand_precision"],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=sync_dist,
            )
            context.log_metric(
                "test_adapted_rand_recall",
                epoch_stats["adapted_rand_recall"],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=sync_dist,
            )
        else:
            context.log_metric(
                "test_adapted_rand",
                epoch_stats,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                sync_dist=sync_dist,
            )

    voi_metric = context.metric("voi")
    if isinstance(voi_metric, torchmetrics.Metric):
        context.log_metric(
            "test_voi",
            _metric_value_for_logging(voi_metric, sync_dist=sync_dist),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=sync_dist,
        )
        context.log_metric(
            "test_voi_split",
            voi_metric.compute_split(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=sync_dist,
        )
        context.log_metric(
            "test_voi_merge",
            voi_metric.compute_merge(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=sync_dist,
        )

    instance_accuracy_metric = context.metric("instance_accuracy")
    if isinstance(instance_accuracy_metric, torchmetrics.Metric):
        context.log_metric(
            "test_instance_accuracy",
            _metric_value_for_logging(instance_accuracy_metric, sync_dist=sync_dist),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=sync_dist,
        )

    instance_accuracy_detail_metric = context.metric("instance_accuracy_detail")
    if isinstance(instance_accuracy_detail_metric, torchmetrics.Metric):
        context.log_metric(
            "test_instance_accuracy_detail",
            _metric_value_for_logging(instance_accuracy_detail_metric, sync_dist=sync_dist),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=sync_dist,
        )
        context.log_metric(
            "test_instance_precision_detail",
            instance_accuracy_detail_metric.compute_precision(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=sync_dist,
        )
        context.log_metric(
            "test_instance_recall_detail",
            instance_accuracy_detail_metric.compute_recall(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=sync_dist,
        )
        context.log_metric(
            "test_instance_f1_detail",
            instance_accuracy_detail_metric.compute_f1(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=sync_dist,
        )

    jaccard_metric = context.metric("jaccard")
    if jaccard_metric is not None:
        context.log_metric(
            "test_jaccard",
            _metric_value_for_logging(jaccard_metric, sync_dist=sync_dist),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=sync_dist,
        )

    dice_metric = context.metric("dice")
    if dice_metric is not None:
        context.log_metric(
            "test_dice",
            _metric_value_for_logging(dice_metric, sync_dist=sync_dist),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=sync_dist,
        )

    accuracy_metric = context.metric("accuracy")
    if accuracy_metric is not None:
        context.log_metric(
            "test_accuracy",
            _metric_value_for_logging(accuracy_metric, sync_dist=sync_dist),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=sync_dist,
        )


__all__ = ["log_test_epoch_metrics"]
