"""Trial evaluation for decoding tuning: decode one payload and score it."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from connectomics.metrics.segmentation_numpy import adapted_rand

from ..registry import get_decoder
from ..utils import remove_small_instances

logger = logging.getLogger(__name__)


def _bad_objective_value(direction: str) -> float:
    """Return the worst possible objective value for the given direction."""
    return float("inf") if direction == "minimize" else float("-inf")


def _compute_segmentation_metric(
    segmentation: np.ndarray,
    ground_truth: np.ndarray | None,
    mask: np.ndarray | None,
    metric_name: str,
    *,
    nerl_context: Optional[Dict[str, Any]] = None,
    volume_index: int = 0,
) -> tuple[float, float, float]:
    """Compute a metric triplet for one volume.

    Returns ``(metric, precision, recall)`` for ``adapted_rand`` and
    ``(nerl, pred_erl, gt_erl)`` for ``nerl``.
    """
    if metric_name == "nerl":
        if nerl_context is None:
            raise ValueError("metric='nerl' requires a nerl_context payload entry")
        from connectomics.metrics.nerl import compute_nerl_score

        skeletons = nerl_context["skeleton_values"]
        skeleton_value = skeletons[volume_index] if skeletons else None
        masks = nerl_context.get("skeleton_mask_values")
        skeleton_mask_value = masks[volume_index] if masks else None
        return compute_nerl_score(
            segmentation,
            skeleton_value,
            skeleton_mask_value=skeleton_mask_value,
            resolution=nerl_context.get("resolution"),
            merge_threshold=nerl_context.get("merge_threshold", 50),
            chunk_num=nerl_context.get("chunk_num", 1),
            num_workers=nerl_context.get("num_workers", 1),
            graph_options=nerl_context.get("graph_options"),
        )

    if ground_truth is None:
        raise ValueError(f"metric={metric_name!r} requires ground-truth labels")

    gt_masked = ground_truth * mask if mask is not None else ground_truth
    seg_masked = segmentation * mask if mask is not None else segmentation

    if metric_name == "adapted_rand":
        are_val, prec_val, rec_val = adapted_rand(seg_masked, gt_masked, all_stats=True)
        return float(are_val), float(prec_val), float(rec_val)

    raise ValueError(f"Unknown metric: {metric_name}")


def _decode_with_pipeline_spatial_transpose(
    decoder_fn,
    predictions: np.ndarray,
    decoding_params: Dict[str, Any],
) -> np.ndarray | Dict[float, np.ndarray]:
    """Run a decoder while honoring the pipeline-level spatial_transpose kwarg."""
    params = dict(decoding_params)
    spatial_transpose = params.pop("spatial_transpose", None)
    # ``decoder_fn`` comes from ``get_decoder`` and follows the graph-op call
    # contract: it takes a *list* of input arrays (a unary decoder asserts
    # ``len(inputs) == 1`` then calls ``fn(inputs[0])``). Passing the bare
    # (C, *spatial) array makes the wrapper read the channel dim as the input
    # count and reject multi-channel affinity. Wrap it like ``run_decode_graph``.
    if spatial_transpose is None:
        return decoder_fn([predictions], **params)

    from ..pipeline import _apply_spatial_transpose, _invert_axis_permutation

    transposed = _apply_spatial_transpose(predictions, spatial_transpose)
    result = decoder_fn([transposed], **params)
    inverse = _invert_axis_permutation(spatial_transpose)
    if isinstance(result, dict):
        return {
            threshold: _apply_spatial_transpose(segmentation, inverse)
            for threshold, segmentation in result.items()
        }
    return _apply_spatial_transpose(result, inverse)


def _evaluate_standard_trial_payload(
    *,
    decoder_fn=None,
    decoder_fn_name: str | None = None,
    predictions_list: list[np.ndarray],
    ground_truth_list: list[np.ndarray] | None,
    mask_list: list[np.ndarray] | None,
    decoding_params: Dict[str, Any],
    postproc_params: Optional[Dict[str, Any]],
    metric_name: str,
    nerl_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one standard decoding trial and return aggregate metrics."""
    if decoder_fn is None:
        if not decoder_fn_name:
            raise ValueError("Trial payload requires decoder_fn or decoder_fn_name")
        decoder_fn = get_decoder(decoder_fn_name)
    metric_values: list[float] = []
    precision_values: list[float] = []
    recall_values: list[float] = []

    for vol_idx, pred_vol in enumerate(predictions_list):
        gt_vol = ground_truth_list[vol_idx] if ground_truth_list else None
        mask_vol = mask_list[vol_idx] if mask_list else None

        try:
            decoded = _decode_with_pipeline_spatial_transpose(
                decoder_fn,
                pred_vol,
                decoding_params,
            )
            if isinstance(decoded, dict):
                raise TypeError("Decoder returned a dict for a standard trial")
            segmentation = decoded
        except Exception as exc:
            raise RuntimeError(
                f"Decoding failed for volume {vol_idx} with params={decoding_params!r}"
            ) from exc

        if postproc_params is not None:
            try:
                segmentation = remove_small_instances(segmentation, **postproc_params)
            except Exception as exc:
                raise RuntimeError(
                    f"Post-processing failed for volume {vol_idx} with params={postproc_params!r}"
                ) from exc

        try:
            are_val, prec_val, rec_val = _compute_segmentation_metric(
                segmentation,
                gt_vol,
                mask_vol,
                metric_name,
                nerl_context=nerl_context,
                volume_index=vol_idx,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Metric computation failed for volume {vol_idx} "
                f"(metric={metric_name}, seg_shape={segmentation.shape}, "
                f"dtype={segmentation.dtype})"
            ) from exc

        metric_values.append(are_val)
        precision_values.append(prec_val)
        recall_values.append(rec_val)

    return {
        "avg_metric": float(np.mean(metric_values)),
        "avg_precision": float(np.mean(precision_values)) if precision_values else 0.0,
        "avg_recall": float(np.mean(recall_values)) if recall_values else 0.0,
        "per_vol_are": metric_values,
        "per_vol_precision": precision_values,
        "per_vol_recall": recall_values,
    }


def _evaluate_batch_trial_payload(
    *,
    decoder_fn=None,
    decoder_fn_name: str | None = None,
    predictions_list: list[np.ndarray],
    ground_truth_list: list[np.ndarray] | None,
    mask_list: list[np.ndarray] | None,
    batch_params: Dict[str, Any],
    postproc_params: Optional[Dict[str, Any]],
    metric_name: str,
    direction: str,
    candidate_values: list[float],
    nerl_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one batch-decoder trial and return aggregate metrics."""
    if decoder_fn is None:
        if not decoder_fn_name:
            raise ValueError("Trial payload requires decoder_fn or decoder_fn_name")
        decoder_fn = get_decoder(decoder_fn_name)
    candidate_are: Dict[float, List[float]] = {val: [] for val in candidate_values}
    candidate_prec: Dict[float, List[float]] = {val: [] for val in candidate_values}
    candidate_rec: Dict[float, List[float]] = {val: [] for val in candidate_values}

    for vol_idx, pred_vol in enumerate(predictions_list):
        gt_vol = ground_truth_list[vol_idx] if ground_truth_list else None
        mask_vol = mask_list[vol_idx] if mask_list else None

        try:
            results = _decode_with_pipeline_spatial_transpose(
                decoder_fn,
                pred_vol,
                batch_params,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Batch decoding failed for volume {vol_idx} with params={batch_params!r}"
            ) from exc

        if not isinstance(results, dict):
            raise TypeError("Decoder did not return a dict in batch mode")

        for candidate in candidate_values:
            seg = results.get(round(candidate, 10))
            if seg is None:
                continue

            if postproc_params is not None:
                try:
                    seg = remove_small_instances(seg, **postproc_params)
                except Exception as exc:
                    logger.warning(
                        "remove_small_instances failed for candidate=%s volume=%d: %s",
                        candidate,
                        vol_idx,
                        exc,
                        exc_info=True,
                    )
                    continue

            are_val, prec_val, rec_val = _compute_segmentation_metric(
                seg,
                gt_vol,
                mask_vol,
                metric_name,
                nerl_context=nerl_context,
                volume_index=vol_idx,
            )
            candidate_are[candidate].append(are_val)
            candidate_prec[candidate].append(prec_val)
            candidate_rec[candidate].append(rec_val)

    best_candidate = candidate_values[0]
    best_metric = _bad_objective_value(direction)
    for candidate in candidate_values:
        if not candidate_are[candidate]:
            continue
        finite_values = [value for value in candidate_are[candidate] if np.isfinite(value)]
        if not finite_values:
            continue
        avg_metric = float(np.mean(finite_values))
        if (direction == "minimize" and avg_metric < best_metric) or (
            direction == "maximize" and avg_metric > best_metric
        ):
            best_metric = avg_metric
            best_candidate = candidate

    best_prec_values = candidate_prec.get(best_candidate, [])
    best_rec_values = candidate_rec.get(best_candidate, [])

    return {
        "best_metric": best_metric,
        "best_candidate": best_candidate,
        "avg_precision": float(np.mean(best_prec_values)) if best_prec_values else 0.0,
        "avg_recall": float(np.mean(best_rec_values)) if best_rec_values else 0.0,
        "per_vol_are": list(candidate_are.get(best_candidate, [])),
        "per_vol_precision": list(candidate_prec.get(best_candidate, [])),
        "per_vol_recall": list(candidate_rec.get(best_candidate, [])),
        "per_candidate_metric": {
            candidate: float(np.mean([value for value in values if np.isfinite(value)]))
            for candidate, values in candidate_are.items()
            if values and any(np.isfinite(value) for value in values)
        },
    }


def _execute_trial_payload(evaluation_kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one tuning trial payload in-process."""
    if evaluation_kind == "standard":
        return _evaluate_standard_trial_payload(**payload)
    if evaluation_kind in {"abiss_batch", "waterz_batch"}:
        return _evaluate_batch_trial_payload(**payload)
    raise ValueError(f"Unknown evaluation kind: {evaluation_kind}")
