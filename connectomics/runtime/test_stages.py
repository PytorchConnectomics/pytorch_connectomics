"""Per-stage helpers of the test step: batch coercion, prediction, decoding, evaluation."""

from __future__ import annotations

import gc
import logging
import os
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

from ..config.hardware import empty_accelerator_cache
from ..decoding import run_decoding_stage, write_decoded_outputs
from ..evaluation import evaluation_metric_requested, run_evaluation_stage
from ..inference import run_prediction_inference, write_outputs
from ..inference.lazy import lazy_predict_volume, lazy_predict_volume_heads
from ..inference.lazy_readers import load_lazy_volume
from ..training.lightning.prediction_crops import _apply_predecode_prediction_crops
from ..utils.channel_slices import resolve_channel_indices
from ..utils.model_outputs import get_inference_channel_activations, get_inference_select_channel
from ..utils.output_naming import (
    final_prediction_output_tag,
    intermediate_decode_step_output_tag,
    intermediate_prediction_cache_suffix,
)
from ..utils.tta_combinations import _resolve_spatial_dims, resolve_tta_augmentation_combinations
from .test_context import (
    _evaluation_context_from_module,
    _get_prediction_checkpoint_path,
    _should_skip_postprocess_on_rank,
    get_inference_manager,
    resolve_runtime_forward_fn,
)

logger = logging.getLogger(__name__)


def _tta_cfg_len(value: Any) -> int:
    """Return sequence length for TTA config lists (supports OmegaConf ListConfig)."""
    if value is None or isinstance(value, str):
        return 0
    try:
        return len(value)
    except TypeError:
        return 0


def _summarize_tta_plan(module: Any, image_ndim: int) -> str:
    """Build a concise, accurate TTA summary for inference logs."""
    inference_cfg = module._get_runtime_inference_config()
    tta_cfg = getattr(inference_cfg, "test_time_augmentation", None)

    if tta_cfg is None:
        return "Disabled"

    if not bool(getattr(tta_cfg, "enabled", False)):
        return "Disabled"

    channel_activations_cfg = get_inference_channel_activations(module.cfg)
    views = resolve_tta_augmentation_combinations(
        tta_cfg, spatial_dims=_resolve_spatial_dims(image_ndim)
    )
    channel_activation_groups = _tta_cfg_len(channel_activations_cfg)

    if len(views) > 1:
        return f"Enabled ({len(views)} distinct passes)"
    if views and views[0] != ([], None, 0):
        return "Enabled (single pass)"
    if channel_activation_groups > 0:
        return f"Enabled (0 geometric transforms; channel_activations={channel_activation_groups})"
    return "Enabled (0 transforms; single pass)"


def _resolve_streaming_qc_channel_count(cfg: Any, *, selected_output_head: Optional[str]) -> int:
    """Resolve the exact post-selection channel width for streaming affinity QC."""
    base_channels = int(cfg.model.out_channels)
    if selected_output_head:
        heads = getattr(cfg.model, "heads", None) or {}
        if selected_output_head in heads:
            head_cfg = heads[selected_output_head]
            head_out = (
                head_cfg.get("out_channels")
                if isinstance(head_cfg, dict)
                else getattr(head_cfg, "out_channels", None)
            )
            if head_out is not None:
                base_channels = int(head_out)

    select_channel = get_inference_select_channel(cfg)
    if select_channel is not None:
        return len(
            resolve_channel_indices(
                select_channel,
                num_channels=base_channels,
                context="inference.model.select_channel",
            )
        )
    return base_channels


def _cleanup_inference_memory(module, stage: str, *, release_model: bool = False) -> None:
    """Release temporary inference memory according to inference.memory_cleanup."""
    inference_cfg = getattr(getattr(module, "cfg", None), "inference", None)
    cleanup_cfg = getattr(inference_cfg, "memory_cleanup", None)
    if cleanup_cfg is not None and not bool(getattr(cleanup_cfg, "enabled", True)):
        return

    release_model_requested = release_model and bool(
        getattr(cleanup_cfg, "release_model_after_inference", False)
        if cleanup_cfg is not None
        else False
    )
    if release_model_requested and hasattr(module, "model"):
        try:
            module.model.to("cpu")
            get_inference_manager(module).model = module.model
            logger.info("Moved model to CPU after inference to free accelerator memory.")
        except Exception as exc:
            logger.warning(f"Model CPU release failed after inference: {exc}")

    if cleanup_cfg is None or bool(getattr(cleanup_cfg, "gc_collect", True)):
        gc.collect()

    if cleanup_cfg is None or bool(getattr(cleanup_cfg, "empty_accelerator_cache", True)):
        cleared_backend = empty_accelerator_cache()
        if cleared_backend is not None:
            logger.info(f"Cleared {cleared_backend.upper()} cache after {stage}.")


def _is_unstacked_test_batch(batch: Dict[str, Any]) -> bool:
    """Return True when collate preserved per-sample tensors as a Python list."""
    return isinstance(batch.get("image"), (list, tuple))


def _wrap_single_sample_value(value: Any) -> Any:
    """Convert a collated list entry back into a singleton batch value."""
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        return value
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(value)
    if torch.is_tensor(value):
        return value.unsqueeze(0)
    return [value]


def _extract_single_sample_batch(batch: Dict[str, Any], sample_idx: int) -> Dict[str, Any]:
    """Slice a list-collated test batch into a regular singleton batch."""
    sample_batch: Dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, (list, tuple)):
            if sample_idx >= len(value):
                continue
            sample_batch[key] = _wrap_single_sample_value(value[sample_idx])
        else:
            sample_batch[key] = value
    return sample_batch


def _coerce_singleton_batch_tensor(value: Any) -> Any:
    """Normalize singleton list wrappers around image/label/mask tensors."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    if torch.is_tensor(value):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 1:
        inner = _coerce_singleton_batch_tensor(value[0])
        if torch.is_tensor(inner):
            return inner if inner.ndim > 0 and inner.shape[0] == 1 else inner.unsqueeze(0)
    return value


def _is_lazy_test_sample(batch: Dict[str, Any]) -> bool:
    image = batch.get("image")
    return isinstance(image, (str, os.PathLike))


def _maybe_load_lazy_labels(
    module,
    label_value: Any,
    *,
    mode: str,
) -> Optional[torch.Tensor]:
    if label_value is None:
        return None
    if not isinstance(label_value, (str, os.PathLike)):
        return _coerce_singleton_batch_tensor(label_value)

    label_np = load_lazy_volume(module.cfg, str(label_value), kind="label", mode=mode)
    if label_np.dtype in (np.uint16, np.uint32):
        # Integer labels keep their dtype; widen the unsigned ones older torch cannot hold.
        label_np = label_np.astype(np.int32 if label_np.dtype == np.uint16 else np.int64)
    return torch.from_numpy(label_np[np.newaxis, ...])


def _resolve_mask_align_to_image(module) -> bool:
    mask_transform_cfg = getattr(module.cfg.data, "mask_transform", None) or getattr(
        module.cfg.data, "data_transform", None
    )
    if mask_transform_cfg is None:
        return False
    return bool(getattr(mask_transform_cfg, "align_to_image", False))


def _log_volume_header(volume_name: str, title: str) -> None:
    logger.info(f"{'=' * 70}")
    logger.info(f"{title}: {volume_name}")
    logger.info(f"{'=' * 70}")


def _process_decoding_postprocessing(
    module,
    predictions_np: np.ndarray,
    *,
    filenames: list[str],
    mode: str,
    batch_meta: Any,
    save_final_predictions: bool,
) -> np.ndarray:
    logger.info("[STAGE: Decoding Instances]")
    decoding_cfg = getattr(module.cfg, "decoding", None)
    save_intermediate = bool(getattr(decoding_cfg, "save_intermediate", False))
    save_results = bool(getattr(decoding_cfg, "save_results", True))

    on_step_complete = None
    if save_intermediate:
        ckpt_path = _get_prediction_checkpoint_path(module)

        def _on_decode_step_complete(batch_idx: int, step: Any, sample: np.ndarray) -> None:
            suffix = intermediate_decode_step_output_tag(
                module.cfg, step, checkpoint_path=ckpt_path
            )
            write_decoded_outputs(module.cfg, sample, filenames, suffix=suffix)

        on_step_complete = _on_decode_step_complete

    result = run_decoding_stage(module.cfg, predictions_np, on_step_complete=on_step_complete)
    decoded_predictions = result.decoded
    logger.info(f"Decoding completed ({result.duration_s:.1f}s)")

    if not result.has_decoding_config:
        logger.info("Skipping postprocessing (no decoding configuration)")
        logger.info("Skipping decoded segmentation summary (no decoding configuration)")
        logger.info("Skipping final prediction save (no decoding configuration)")
        return decoded_predictions

    postprocessed_predictions = result.postprocessed
    logger.info("Decoded Segmentation Summary:")
    logger.info(f"    Shape:      {postprocessed_predictions.shape}")
    logger.info(f"    Dtype:      {postprocessed_predictions.dtype}")
    max_label = postprocessed_predictions.max()
    logger.info(f"    Instances:  {max_label} (max label)")
    max_summary_voxels = 100_000_000
    if postprocessed_predictions.size <= max_summary_voxels:
        logger.info(f"    Unique IDs: {len(np.unique(postprocessed_predictions))}")
    else:
        logger.info(
            "    Unique IDs: skipped for large volume (%d voxels > %d)",
            postprocessed_predictions.size,
            max_summary_voxels,
        )

    if save_final_predictions and save_results:
        logger.info("[STAGE: Saving Final Predictions]")
        save_start = time.time()
        write_decoded_outputs(
            module.cfg,
            postprocessed_predictions,
            filenames,
            suffix=final_prediction_output_tag(
                module.cfg,
                checkpoint_path=_get_prediction_checkpoint_path(module),
            ),
        )
        logger.info(f"Final predictions saved ({time.time() - save_start:.1f}s)")

    return postprocessed_predictions


def _evaluate_decoded_predictions(
    module,
    decoded_predictions: np.ndarray,
    labels: Optional[torch.Tensor],
    *,
    filenames: list[str],
    batch_idx: int,
) -> None:
    evaluation_context = _evaluation_context_from_module(module)
    evaluation_enabled = evaluation_context.is_enabled
    gt_free_metric_requested = evaluation_enabled and any(
        evaluation_metric_requested(evaluation_context, metric_name)
        for metric_name in ("nerl", "tube", "morphology")
    )

    if evaluation_enabled and (labels is not None or gt_free_metric_requested):
        logger.info("[STAGE: Computing Evaluation Metrics]")
        result = run_evaluation_stage(
            evaluation_context,
            decoded_predictions,
            labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else labels,
            filenames=filenames,
            batch_idx=batch_idx,
        )
        logger.info(f"Evaluation completed ({result.duration_s:.1f}s)")
        return

    if labels is None:
        logger.info("[STAGE: Evaluation] Skipped (no ground truth labels or GT-free metric)")
    else:
        logger.info("[STAGE: Evaluation] Skipped (evaluation disabled)")


def _predict_output_head(
    module,
    *,
    lazy_sample: bool,
    images: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    image_path: Optional[str],
    mask_path: Optional[str],
    mask_align_to_image: bool,
    reference_image_shape: tuple[int, ...],
    requested_head: Optional[str] = None,
    affinity_crop_output_head: Optional[str] = None,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Run inference for one selected head and apply the standard prediction crops."""
    if lazy_sample:
        if image_path is None:
            raise ValueError("lazy_sample=True requires image_path to be provided.")
        predictions = lazy_predict_volume(
            module.cfg,
            resolve_runtime_forward_fn(module),
            image_path,
            mask_path=mask_path,
            mask_align_to_image=mask_align_to_image,
            device=module.device,
            requested_head=requested_head,
        )
    else:
        if images is None:
            raise ValueError("lazy_sample=False requires images to be provided.")
        predictions = run_prediction_inference(
            get_inference_manager(module),
            images,
            mask=mask,
            mask_align_to_image=mask_align_to_image,
            requested_head=requested_head,
        )

    return _crop_head_prediction(
        module,
        predictions,
        reference_image_shape=reference_image_shape,
        affinity_crop_output_head=affinity_crop_output_head,
    )


def _predict_output_heads(
    module,
    heads: list[str],
    *,
    lazy_sample: bool,
    images: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    image_path: Optional[str],
    mask_path: Optional[str],
    mask_align_to_image: bool,
    reference_image_shape: tuple[int, ...],
) -> list[tuple[np.ndarray, tuple[int, ...]]]:
    """``_predict_output_head`` for several heads, sharing the network forwards.

    Distributed TTA / window sharding keeps the per-head loop: the shared pass is
    not exercised under DDP reduction.
    """
    manager = get_inference_manager(module)
    if (
        manager.is_distributed_tta_sharding_enabled()
        or manager.is_distributed_window_sharding_enabled()
    ):
        return [
            _predict_output_head(
                module,
                lazy_sample=lazy_sample,
                images=images,
                mask=mask,
                image_path=image_path,
                mask_path=mask_path,
                mask_align_to_image=mask_align_to_image,
                reference_image_shape=reference_image_shape,
                requested_head=head,
            )
            for head in heads
        ]
    if lazy_sample:
        if image_path is None:
            raise ValueError("lazy_sample=True requires image_path to be provided.")
        by_head = lazy_predict_volume_heads(
            module.cfg,
            resolve_runtime_forward_fn(module),
            image_path,
            heads=heads,
            mask_path=mask_path,
            mask_align_to_image=mask_align_to_image,
            device=module.device,
        )
    else:
        if images is None:
            raise ValueError("lazy_sample=False requires images to be provided.")
        by_head = manager.predict_named_heads_with_tta(
            images, heads, mask=mask, mask_align_to_image=mask_align_to_image
        )
    return [
        _crop_head_prediction(
            module,
            by_head.pop(head),
            reference_image_shape=reference_image_shape,
            affinity_crop_output_head=None,
        )
        for head in heads
    ]


def _crop_head_prediction(
    module,
    predictions: torch.Tensor,
    *,
    reference_image_shape: tuple[int, ...],
    affinity_crop_output_head: Optional[str],
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Move one head's prediction to numpy and apply the standard prediction crops."""
    predictions_cpu = predictions.detach().cpu()
    if predictions_cpu.dtype == torch.bfloat16:
        predictions_cpu = predictions_cpu.float()
    predictions_np = predictions_cpu.numpy()
    del predictions
    if predictions_np.size == 0:
        if _should_skip_postprocess_on_rank(module):
            logger.info(
                "Skipping prediction crop/postprocessing on this rank after distributed "
                "inference aggregation."
            )
            return predictions_np, ()
        raise RuntimeError(
            "Inference returned an empty prediction tensor unexpectedly. "
            "This is only expected on nonzero ranks during distributed single-volume "
            "inference sharding."
        )
    predictions_np, reference_spatial_shape = _apply_predecode_prediction_crops(
        module,
        predictions_np,
        reference_image_shape=reference_image_shape,
        item_name="predictions",
        output_head=affinity_crop_output_head,
    )
    return predictions_np, reference_spatial_shape


def _save_intermediate_prediction_outputs(
    module,
    predictions_np: np.ndarray,
    *,
    filenames: list[str],
    mode: str,
    batch_meta: Any,
    output_head: Optional[str] = None,
) -> None:
    """Persist one intermediate prediction tensor using the configured cache suffix."""
    cache_suffix = intermediate_prediction_cache_suffix(
        module.cfg,
        checkpoint_path=_get_prediction_checkpoint_path(module),
        output_head=output_head,
    )
    write_outputs(
        module.cfg,
        predictions_np,
        filenames,
        suffix=cache_suffix,
        mode=mode,
        batch_meta=batch_meta,
    )
