"""Test-time orchestration: Lightning test hooks, and the Trainer-free replay loop."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, NamedTuple

import numpy as np
import torch
import torchmetrics
from pytorch_lightning.utilities.types import STEP_OUTPUT

from ..decoding.qc import begin_streaming_qc, finish_streaming_qc
from ..inference import (
    apply_prediction_transform,
    is_chunked_inference_enabled,
    is_external_chunk_sharding_enabled,
    run_chunked_prediction_inference,
)
from ..inference.chunk_grid import resolve_global_prediction_crop
from ..inference.lazy_readers import get_lazy_image_reference_shape
from ..inference.output import (
    apply_storage_dtype_transform,
    is_lossy_storage_dtype,
    resolve_in_memory_prediction_dtype,
)
from ..training.lightning.prediction_crops import (
    _apply_affinity_inference_crop_if_needed,
    _apply_predecode_prediction_crops,
    _resolve_inference_crop_pad,
)
from ..utils.model_outputs import get_model_head_names, resolve_output_heads
from ..utils.output_naming import (
    final_prediction_output_tag,
    intermediate_prediction_cache_suffix,
    is_raw_cache_suffix,
)
from ..utils.provenance import raw_provenance, read_provenance, stamp_volume_artifacts
from .cache_resolver import stamp_final_outputs
from .prediction_cache import load_cached_predictions
from .streamed_chunked import run_chunked_affinity_cc_inference
from .test_context import (
    TestContext,
    _distributed_tta_barrier,
    _evaluation_context_from_module,
    _get_prediction_checkpoint_path,
    _has_network,
    _is_distributed_single_volume_sharding_active,
    _setup_test_metrics,
    _should_skip_postprocess_on_rank,
    resolve_runtime_forward_fn,
)
from .test_metrics import log_test_epoch_metrics
from .test_stages import (
    _cleanup_inference_memory,
    _coerce_singleton_batch_tensor,
    _evaluate_decoded_predictions,
    _extract_single_sample_batch,
    _is_lazy_test_sample,
    _is_unstacked_test_batch,
    _log_volume_header,
    _maybe_load_lazy_labels,
    _predict_output_head,
    _predict_output_heads,
    _process_decoding_postprocessing,
    _resolve_mask_align_to_image,
    _resolve_streaming_qc_channel_count,
    _save_intermediate_prediction_outputs,
    _summarize_tta_plan,
)

logger = logging.getLogger(__name__)


def run_test_start(module) -> None:
    """Called at the beginning of testing to initialize metrics and inferer."""
    _setup_test_metrics(module)
    inference_cfg = module._get_runtime_inference_config()

    # Explicitly set eval mode if configured (Lightning does this by default, but be explicit)
    if getattr(getattr(inference_cfg, "execution", None), "do_eval", True):
        module.eval()
    else:
        # Keep in training mode (e.g., for Monte Carlo Dropout uncertainty estimation)
        module.train()

    window_cfg = getattr(inference_cfg, "window", None)
    if bool(getattr(window_cfg, "keep_input_on_cpu", False)):
        logger.debug(
            "Sliding-window CPU input mode enabled: keeping test image tensors on CPU "
            "and letting MONAI move window batches to the configured sw_device."
        )


def run_test_epoch_end(module) -> None:
    """Log aggregated test metrics after all ranks finish their assigned volumes."""
    log_test_epoch_metrics(_evaluation_context_from_module(module))


class TestRunner(NamedTuple):
    """The Lightning test hooks ``ConnectomicsModule`` delegates to."""

    on_test_start: Callable[[Any], None]
    test_step: Callable[[Any, Any, int], STEP_OUTPUT]
    on_test_epoch_end: Callable[[Any], None]


def attach_test_runner(module) -> None:
    """Give ``module`` the test/decode/evaluate orchestration its test hooks call."""
    module._test_runner = TestRunner(
        on_test_start=run_test_start,
        test_step=run_test_step,
        on_test_epoch_end=run_test_epoch_end,
    )


def run_prediction_replay(module, datamodule) -> Dict[str, float]:
    """Decode and/or evaluate predictions already on disk; return the aggregated test metrics.

    The same start/step/epoch-end functions Lightning calls for a network-backed module,
    run here as a plain loop in this process: no Trainer, no DDP ranks, batches stay on
    CPU. ``module`` is a ``PredictionReplayModule``, which keeps what the runner logs.
    """
    datamodule.setup("test")
    module.logged_metrics.clear()
    run_test_start(module)
    for batch_idx, batch in enumerate(datamodule.test_dataloader()):
        run_test_step(module, batch, batch_idx)
    run_test_epoch_end(module)

    # What Lightning reports at epoch end: an aggregator's compute(), or the mean of the
    # per-volume values logged under one name.
    metrics = {
        name: (
            float(values[-1].compute())
            if isinstance(values[-1], torchmetrics.Metric)
            else float(np.mean([float(value) for value in values]))
        )
        for name, values in module.logged_metrics.items()
    }
    if metrics:
        print("\nTEST METRICS")
        for name, value in metrics.items():
            print(f"  {name}: {value:.6f}")
    print("[OK]Test completed successfully (prediction replay).")
    return metrics


def _save_raw_predictions(
    module,
    predictions_np: np.ndarray,
    *,
    filenames: list[str],
    mode: str,
    batch_meta: Any,
    output_head: str | None,
) -> None:
    """Save one raw prediction and record what it was computed from."""
    _save_intermediate_prediction_outputs(
        module,
        predictions_np,
        filenames=filenames,
        mode=mode,
        batch_meta=batch_meta,
        output_head=output_head,
    )
    inference_cfg = module.cfg.inference
    if str(inference_cfg.save_backend).lower() != "h5":
        return  # no attrs to carry the record; such a cache is reused unverified
    checkpoint_path = _get_prediction_checkpoint_path(module)
    stamp_volume_artifacts(
        inference_cfg.save_path,
        filenames,
        intermediate_prediction_cache_suffix(
            module.cfg, checkpoint_path=checkpoint_path, output_head=output_head
        ),
        raw_provenance(
            module.cfg, checkpoint_path=checkpoint_path, mode=mode, output_head=output_head
        ),
    )


def _decode_and_save_final(
    module,
    predictions_np: np.ndarray,
    *,
    filenames: list[str],
    mode: str,
    batch_meta: Any,
) -> np.ndarray:
    """Decode, save the final segmentation and record what it was decoded from."""
    decoded = _process_decoding_postprocessing(
        module,
        predictions_np,
        filenames=filenames,
        mode=mode,
        batch_meta=batch_meta,
        save_final_predictions=True,
    )
    # Same condition under which the decode step writes the final artifact.
    decoding_cfg = getattr(module.cfg, "decoding", None)
    if getattr(decoding_cfg, "save_results", False) and (
        getattr(decoding_cfg, "graph", None) is not None or getattr(decoding_cfg, "steps", None)
    ):
        checkpoint_path = _get_prediction_checkpoint_path(module)
        stamp_final_outputs(
            module.cfg,
            filenames,
            final_prediction_output_tag(module.cfg, checkpoint_path=checkpoint_path),
            checkpoint_path=checkpoint_path,
            mode=mode,
        )
    return decoded


def run_test_step(module, batch: Dict[str, torch.Tensor], batch_idx: int) -> STEP_OUTPUT:
    """End-to-end test-step workflow with cache reuse and staged processing."""
    if _is_unstacked_test_batch(batch):
        images = batch.get("image") or []
        num_samples = len(images)
        if num_samples == 0:
            return torch.tensor(0.0, device=module.device)

        base_batch_idx = batch_idx * num_samples
        for sample_idx in range(num_samples):
            sample_batch = _extract_single_sample_batch(batch, sample_idx)
            run_test_step(module, sample_batch, batch_idx=base_batch_idx + sample_idx)
        return torch.tensor(0.0, device=module.device)

    # Build explicit context from module (single point of private method access)
    ctx = TestContext.from_module(module, batch)

    filenames = ctx.filenames
    output_dir_value = ctx.output_dir_value
    cache_suffix = ctx.cache_suffix
    mode = "tune" if getattr(module, "_tune_mode", False) else "test"
    lazy_sample = _is_lazy_test_sample(batch)

    if lazy_sample:
        image_path = str(batch["image"])
        mask_path = (
            str(batch["mask"]) if isinstance(batch.get("mask"), (str, os.PathLike)) else None
        )
        labels = None
        reference_image_shape = get_lazy_image_reference_shape(module.cfg, image_path, mode=mode)
        crop_pad = _resolve_inference_crop_pad(module)
        images = None
        mask = None
    else:
        images = _coerce_singleton_batch_tensor(batch["image"])
        # A decode-only batch names its label by path; that goes through the lazy loader.
        labels = _maybe_load_lazy_labels(module, batch.get("label"), mode=mode)
        mask = _coerce_singleton_batch_tensor(batch.get("mask"))
        crop_pad = _resolve_inference_crop_pad(module)
        reference_image_shape = tuple(int(v) for v in images.shape)

    bucket_uri = getattr(getattr(ctx.inference_cfg, "chunking", None), "store_uri", "")
    if bucket_uri:
        if not is_chunked_inference_enabled(module.cfg) or not lazy_sample:
            raise ValueError("Bucket CC requires chunked inference and lazy test data.")
        if module.cfg.decoding.load_prediction_path:
            raise ValueError("Bucket CC cannot replay local predictions.")
        # The bucket manifest and range records own resume for this run.
        predictions_np, loaded_from_file, loaded_suffix = None, False, None
    else:
        predictions_np, loaded_from_file, loaded_suffix = load_cached_predictions(
            module,
            output_dir_value,
            filenames,
            cache_suffix,
            mode,
        )

    # Determine whether loaded predictions need decoding:
    # - decoding.load_prediction_path -> always run decoding (it's raw affinity)
    # - *_decoding*.h5 → already decoded, skip decoding
    # - *_prediction*.h5 with TTA suffix → intermediate, run decoding
    # - other → final, skip decoding
    _saved_pred = getattr(getattr(module.cfg, "decoding", None), "load_prediction_path", "")
    _from_saved_path = bool(loaded_from_file and _saved_pred)
    _is_decoding_file = loaded_from_file and "_decoding" in (loaded_suffix or "")
    loaded_final_predictions = (
        loaded_from_file
        and not _from_saved_path
        and (_is_decoding_file or not is_raw_cache_suffix(loaded_suffix))
    )
    loaded_intermediate_predictions = loaded_from_file and not loaded_final_predictions
    volume_name = filenames[0] if filenames else f"volume_{batch_idx}"
    try:
        trainer = module.trainer
    except (AttributeError, RuntimeError):  # Lightning raises RuntimeError when unattached
        trainer = None
    is_global_zero = bool(getattr(trainer, "is_global_zero", True))
    distributed_single_volume_sharding = _is_distributed_single_volume_sharding_active(module)
    configured_heads = resolve_output_heads(module.cfg, purpose="test-time inference")
    merge_heads = len(configured_heads) > 1
    selected_output_head = (
        None if merge_heads else (configured_heads[0] if configured_heads else None)
    )
    if (
        distributed_single_volume_sharding
        and not merge_heads
        and bool(getattr(ctx.inference_cfg, "save_all_heads", False))
    ):
        extra_head_names = [
            head_name
            for head_name in get_model_head_names(module.cfg)
            if head_name != selected_output_head
        ]
        if extra_head_names:
            raise RuntimeError(
                "Distributed single-volume inference sharding does not support "
                "inference.save_all_heads=true unless all requested heads "
                "are included in inference.output_heads for merged inference."
            )

    if loaded_final_predictions:
        if predictions_np is None:
            raise RuntimeError("Final cache hit returned no segmentation.")
        if distributed_single_volume_sharding and not is_global_zero:
            logger.info("Nonzero rank skipping cached final prediction postprocessing.")
            _distributed_tta_barrier(module)
            return torch.tensor(0.0, device=module.device)
        logger.info(
            "Loaded final predictions from disk, skipping inference/decoding/postprocessing"
        )
        if lazy_sample:
            labels = _maybe_load_lazy_labels(module, batch.get("label"), mode=mode)
        # Final predictions were saved after crop_pad and affinity crop were
        # already applied, so skip both spatial crops — go straight to evaluation.
        if isinstance(predictions_np, list):
            for idx_item, (pred_item, fname_item) in enumerate(zip(predictions_np, filenames)):
                label_item = (
                    labels[idx_item : idx_item + 1]
                    if isinstance(labels, (list, tuple, torch.Tensor)) and len(labels) > idx_item
                    else labels
                )
                _evaluate_decoded_predictions(
                    module,
                    pred_item,
                    label_item,
                    filenames=[fname_item],
                    batch_idx=batch_idx,
                )
        else:
            _evaluate_decoded_predictions(
                module,
                predictions_np,
                labels,
                filenames=filenames,
                batch_idx=batch_idx,
            )
        del predictions_np
        _cleanup_inference_memory(module, "cached final evaluation")
        _distributed_tta_barrier(module)
        return torch.tensor(0.0, device=module.device)

    if loaded_intermediate_predictions:
        if predictions_np is None:
            raise RuntimeError("Intermediate cache hit returned no predictions.")
        if distributed_single_volume_sharding and not is_global_zero:
            logger.info("Nonzero rank skipping cached intermediate postprocessing.")
            _distributed_tta_barrier(module)
            return torch.tensor(0.0, device=module.device)
        logger.info("Loaded intermediate predictions from disk, skipping inference")
        if lazy_sample:
            labels = _maybe_load_lazy_labels(module, batch.get("label"), mode=mode)
        # In tune mode, the Optuna tuner handles decoding — skip it here.
        if mode == "tune":
            logger.info("Tune mode: skipping decoding (Optuna tuner will handle it)")
            del predictions_np
            _cleanup_inference_memory(module, "cached tune prediction")
            _distributed_tta_barrier(module)
            return torch.tensor(0.0, device=module.device)
        _log_volume_header(volume_name, "PROCESSING VOLUME")
        if _from_saved_path:
            logger.info("Applying pre-decode crop_pad/affinity_crop to input_prediction_path data")
            predictions_np, reference_spatial_shape = _apply_predecode_prediction_crops(
                module,
                predictions_np,
                reference_image_shape=reference_image_shape,
                item_name="saved predictions",
                output_head=selected_output_head,
            )
            if read_provenance(_saved_pred) is None:
                predictions_np = apply_prediction_transform(module.cfg, predictions_np)
            else:
                # Stamped files are written by this pipeline, after the transform.
                logger.info("Saved prediction carries a provenance stamp: transform not reapplied")
        else:
            logger.info(
                "Skipping crop_pad/affinity_crop for cached intermediate predictions "
                "(already saved after those crops)"
            )
            sample_ref = predictions_np[0] if isinstance(predictions_np, list) else predictions_np
            reference_spatial_shape = tuple(int(v) for v in sample_ref.shape[-3:])
            in_memory_dtype = resolve_in_memory_prediction_dtype(module.cfg)
            if is_lossy_storage_dtype(in_memory_dtype, sample_ref.dtype):
                logger.warning(
                    "Cached intermediate prediction has lossy storage dtype %s "
                    "(vs in-memory %s): decoded segmentation/scores reflect the persisted %s "
                    "representation and may differ from cold in-memory decoding near strict "
                    "thresholds.",
                    sample_ref.dtype,
                    in_memory_dtype,
                    sample_ref.dtype,
                )
        decode_after = bool(getattr(getattr(module.cfg, "decoding", None), "enabled", True))
        if not decode_after:
            if _evaluation_context_from_module(module).is_enabled:
                logger.warning(
                    "Skipping evaluation because decoding.enabled=false produced "
                    "only raw predictions."
                )
            del predictions_np
            _log_volume_header(volume_name, "VOLUME COMPLETE")
            _cleanup_inference_memory(module, "cached intermediate prediction", release_model=True)
            _distributed_tta_barrier(module)
            return torch.tensor(0.0, device=module.device)
        if isinstance(predictions_np, list):
            batch_meta = batch.get("image_meta_dict")
            for idx_item, (pred_item, fname_item) in enumerate(zip(predictions_np, filenames)):
                item_meta = (
                    [batch_meta[idx_item]]
                    if isinstance(batch_meta, list) and len(batch_meta) > idx_item
                    else batch_meta
                )
                decoded_item = _decode_and_save_final(
                    module,
                    pred_item,
                    filenames=[fname_item],
                    mode=mode,
                    batch_meta=item_meta,
                )
                label_item = (
                    labels[idx_item : idx_item + 1]
                    if isinstance(labels, (list, tuple, torch.Tensor)) and len(labels) > idx_item
                    else labels
                )
                _evaluate_decoded_predictions(
                    module,
                    decoded_item,
                    label_item,
                    filenames=[fname_item],
                    batch_idx=batch_idx,
                )
            del predictions_np
            _cleanup_inference_memory(module, "cached intermediate evaluation")
            _log_volume_header(volume_name, "VOLUME COMPLETE")
            _distributed_tta_barrier(module)
            return torch.tensor(0.0, device=module.device)
        decoded_predictions = _decode_and_save_final(
            module,
            predictions_np,
            filenames=filenames,
            mode=mode,
            batch_meta=batch.get("image_meta_dict"),
        )
        del predictions_np
        _cleanup_inference_memory(module, "cached intermediate decoding")
        _evaluate_decoded_predictions(
            module,
            decoded_predictions,
            (
                _apply_affinity_inference_crop_if_needed(
                    module,
                    labels,
                    reference_spatial_shape=reference_spatial_shape,
                    item_name="labels",
                    output_head=selected_output_head,
                )
                if labels is not None and _from_saved_path
                else labels
            ),
            filenames=filenames,
            batch_idx=batch_idx,
        )
        _log_volume_header(volume_name, "VOLUME COMPLETE")
        del decoded_predictions
        _cleanup_inference_memory(module, "cached intermediate evaluation")
        _distributed_tta_barrier(module)
        return torch.tensor(0.0, device=module.device)

    logger.info("No cached predictions found, running inference")

    # A prediction-replay module was built because predictions were found on disk;
    # it has no network to fall back on.
    if not _has_network(module):
        raise RuntimeError(
            "Cached predictions expected but not found for this volume. "
            "No model was built for this run, so inference cannot run. "
            "Re-run with the real model checkpoint to generate predictions first."
        )

    mask_align_to_image = _resolve_mask_align_to_image(module)
    if is_chunked_inference_enabled(module.cfg):
        if not lazy_sample:
            raise RuntimeError(
                "inference.execution.strategy=chunked requires lazy test data "
                "(set data.dataloader.profile=lazy)."
            )
        if mode == "tune":
            raise RuntimeError(
                "Chunked inference+decoding is not integrated with tune mode yet; "
                "run mode=test with fixed decoding parameters."
            )
        if merge_heads:
            raise RuntimeError("Chunked inference does not support merged multi-head outputs yet.")
        chunking_cfg = module.cfg.inference.chunking
        chunk_output_mode = str(getattr(chunking_cfg, "output_mode", "decoded")).lower()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            if world_size > 1 and chunk_output_mode != "raw_prediction":
                raise RuntimeError(
                    "Distributed chunked inference currently requires "
                    "inference.chunking.output_mode=raw_prediction."
                )
        if not output_dir_value and not bucket_uri:
            raise RuntimeError(
                "Chunked inference writes a streamed final volume and requires inference.save_path."
            )

        _log_volume_header(volume_name, "CHUNKED INFERENCE PLAN")
        logger.info(f"Input source:      {image_path}")
        logger.info(f"Input shape:       {reference_image_shape}")
        logger.info("Input device:      [lazy disk-backed volume]")
        output_dir = Path(output_dir_value or ".")
        if not bucket_uri:
            output_dir.mkdir(parents=True, exist_ok=True)
        inference_start = time.time()

        if chunk_output_mode == "raw_prediction":
            # Per-volume layout: <save_path>/<volume_stem>/<artifact>.h5
            raw_filename = intermediate_prediction_cache_suffix(
                module.cfg,
                checkpoint_path=_get_prediction_checkpoint_path(module),
                output_head=selected_output_head,
            )
            volume_dir = output_dir / filenames[0]
            volume_dir.mkdir(parents=True, exist_ok=True)
            output_path = volume_dir / raw_filename
            crop_pad = resolve_global_prediction_crop(module.cfg)
            external_chunk_shard = is_external_chunk_sharding_enabled(module.cfg)
            qc_channel_count = _resolve_streaming_qc_channel_count(
                module.cfg, selected_output_head=selected_output_head
            )
            qc_acc = (
                None
                if external_chunk_shard
                else begin_streaming_qc(
                    module.cfg,
                    channel_count=qc_channel_count,
                    z_extent=int(reference_image_shape[-3])
                    - int(crop_pad[0][0])
                    - int(crop_pad[0][1]),
                )
            )
            output_path = run_chunked_prediction_inference(
                module.cfg,
                resolve_runtime_forward_fn(module),
                image_path,
                output_path=output_path,
                device=module.device,
                checkpoint_path=_get_prediction_checkpoint_path(module),
                mask_path=mask_path,
                mask_align_to_image=mask_align_to_image,
                requested_head=selected_output_head,
                qc_streaming_callback=qc_acc,
            )
            if external_chunk_shard:
                logger.info(
                    "Naive chunk shard completed; wrote assigned chunk files under %s. "
                    "Run scripts/stitch_chunked_prediction.py after all shards finish.",
                    output_path,
                )
                _cleanup_inference_memory(module, "naive chunk raw shard", release_model=True)
                _log_volume_header(volume_name, "VOLUME COMPLETE")
                return torch.tensor(0.0, device=module.device)
            should_finalize_qc = True
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                if torch.distributed.get_world_size() > 1 and torch.distributed.get_rank() != 0:
                    should_finalize_qc = False
            if qc_acc is not None and should_finalize_qc:
                finish_streaming_qc(module.cfg, qc_acc)
            inference_duration = time.time() - inference_start
            logger.info(
                "Chunked raw prediction inference completed in %.2f minutes (%.1fs)",
                inference_duration / 60.0,
                inference_duration,
            )
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
                if torch.distributed.get_world_size() > 1 and rank != 0:
                    logger.info(
                        "Completed local chunked raw inference shard; rank 0 stitched "
                        "the raw prediction and will perform decode/evaluation."
                    )
                    _cleanup_inference_memory(
                        module, "distributed chunked raw shard", release_model=True
                    )
                    _log_volume_header(volume_name, "VOLUME COMPLETE")
                    return torch.tensor(0.0, device=module.device)

            _cleanup_inference_memory(module, "chunked raw inference", release_model=True)

            decode_after = bool(getattr(getattr(module.cfg, "decoding", None), "enabled", True))
            if not decode_after:
                if _evaluation_context_from_module(module).is_enabled:
                    logger.warning(
                        "Skipping evaluation because decoding.enabled=false produced "
                        "only raw predictions."
                    )
                _log_volume_header(volume_name, "VOLUME COMPLETE")
                _cleanup_inference_memory(module, "chunked raw inference", release_model=True)
                _distributed_tta_barrier(module)
                return torch.tensor(0.0, device=module.device)

            from ..data.io import read_volume

            logger.info("[STAGE: Loading Chunked Raw Prediction For Whole-Volume Decode]")
            predictions_np = read_volume(str(output_path), dataset="main")
            reference_spatial_shape = tuple(int(v) for v in predictions_np.shape[-3:])
            if lazy_sample:
                labels = _maybe_load_lazy_labels(module, batch.get("label"), mode=mode)
            decoded_predictions = _decode_and_save_final(
                module,
                predictions_np,
                filenames=filenames,
                mode=mode,
                batch_meta=batch.get("image_meta_dict"),
            )
            del predictions_np
            _cleanup_inference_memory(module, "chunked raw decoding")
            _evaluate_decoded_predictions(
                module,
                decoded_predictions,
                (
                    _apply_affinity_inference_crop_if_needed(
                        module,
                        labels,
                        reference_spatial_shape=reference_spatial_shape,
                        item_name="labels",
                        output_head=selected_output_head,
                    )
                    if labels is not None
                    else None
                ),
                filenames=filenames,
                batch_idx=batch_idx,
            )
            del decoded_predictions
            _cleanup_inference_memory(module, "chunked raw evaluation")
        else:
            # Per-volume layout: final_prediction_output_tag returns a full
            # filename including the .h5 extension.
            output_filename = final_prediction_output_tag(
                module.cfg,
                checkpoint_path=_get_prediction_checkpoint_path(module),
                output_head=selected_output_head,
            )
            volume_dir = output_dir / filenames[0]
            evaluation = _evaluation_context_from_module(module)
            if bucket_uri:
                if evaluation.is_enabled and (
                    not isinstance(batch.get("label"), (str, os.PathLike))
                    or not evaluation.requested_metrics
                    or evaluation.requested_metrics - {"adapted_rand", "voi"}
                ):
                    raise ValueError(
                        "Bucket evaluation requires lazy truth and adapted_rand or voi."
                    )
            else:
                volume_dir.mkdir(parents=True, exist_ok=True)
            output_path = volume_dir / output_filename
            artifact = run_chunked_affinity_cc_inference(
                module.cfg,
                resolve_runtime_forward_fn(module),
                image_path,
                output_path=output_path,
                device=module.device,
                checkpoint_path=_get_prediction_checkpoint_path(module),
                mask_path=mask_path,
                mask_align_to_image=mask_align_to_image,
                requested_head=selected_output_head,
            )
            inference_duration = time.time() - inference_start
            logger.info(
                "Chunked inference+decoding completed in %.2f minutes (%.1fs)",
                inference_duration / 60.0,
                inference_duration,
            )
            _cleanup_inference_memory(module, "chunked inference decoding", release_model=True)
            if bucket_uri:
                logger.info("Published segmentation at %s", artifact)
                if evaluation.is_enabled:
                    from .bucket_evaluation import evaluate_bucket_labels

                    evaluate_bucket_labels(evaluation, str(batch["label"]))
            elif evaluation.is_enabled:
                logger.warning(
                    "Skipping evaluation for chunked inference; streaming metrics are not "
                    "implemented and loading the full label defeats this mode's memory goal."
                )
        _log_volume_header(volume_name, "VOLUME COMPLETE")
        _distributed_tta_barrier(module)
        return torch.tensor(0.0, device=module.device)

    _log_volume_header(volume_name, "INFERENCE PLAN")
    if lazy_sample:
        logger.info(f"Input source:      {image_path}")
        logger.info(f"Input shape:       {reference_image_shape}")
        logger.info("Input device:      [lazy disk-backed volume]")
        image_ndim = len(reference_image_shape)
    else:
        if images is None:
            raise RuntimeError("Non-lazy test samples require an image tensor.")
        logger.info(f"Input shape:       {tuple(images.shape)}")
        logger.info(f"Input device:      {images.device}")
        image_ndim = images.ndim
    if crop_pad is not None:
        logger.info(f"Inference crop:    {list(crop_pad)}")

    inference_cfg = module._get_runtime_inference_config()
    sw_cfg = getattr(inference_cfg, "window", None)
    if sw_cfg is not None:
        roi_size = getattr(sw_cfg, "window_size", "N/A")
        overlap = getattr(sw_cfg, "overlap", "N/A")
        sw_batch = getattr(sw_cfg, "sw_batch_size", "N/A")
        blending = getattr(sw_cfg, "blending", "bump")
        logger.info(f"Sliding window ROI: {roi_size}")
        logger.info(f"Overlap:            {overlap}")
        logger.info(f"SW batch size:      {sw_batch}")
        logger.info(f"Blending mode:      {blending}")
    else:
        logger.info("Sliding window:     [Direct inference, no sliding window]")
    logger.info(f"TTA:                {_summarize_tta_plan(module, image_ndim)}")
    logger.info(f"{'=' * 70}")

    inference_start = time.time()
    logger.info("Starting sliding-window inference...")

    if merge_heads:
        selected_output_head = "+".join(configured_heads)
        per_head_preds: list[np.ndarray] = []
        reference_spatial_shape = ()
        skip_local_distributed_shard = False
        for head_pred_np, head_spatial_shape in _predict_output_heads(
            module,
            list(configured_heads),
            lazy_sample=lazy_sample,
            images=images,
            mask=mask,
            image_path=image_path if lazy_sample else None,
            mask_path=mask_path if lazy_sample else None,
            mask_align_to_image=mask_align_to_image,
            reference_image_shape=reference_image_shape,
        ):
            reference_spatial_shape = head_spatial_shape
            if head_pred_np.size == 0:
                skip_local_distributed_shard = True
                continue
            per_head_preds.append(head_pred_np)
        if skip_local_distributed_shard and _should_skip_postprocess_on_rank(module):
            logger.info(
                "Completed local distributed inference shard; rank 0 will perform postprocessing."
            )
            del images, mask
            _cleanup_inference_memory(module, "distributed inference shard", release_model=True)
            _distributed_tta_barrier(module)
            return torch.tensor(0.0, device=module.device)
        if not per_head_preds:
            raise RuntimeError("Merged-head inference produced no predictions on rank 0.")
        # Predictions are (B, C, ...) — concat along channel axis preserving head order.
        predictions_np = np.concatenate(per_head_preds, axis=1)
        del per_head_preds
        _cleanup_inference_memory(module, "merged head concatenation")
        logger.info(
            f"Merged heads {configured_heads} along channel axis → shape {predictions_np.shape}"
        )
    else:
        selected_output_head = configured_heads[0] if configured_heads else None
        predictions_np, reference_spatial_shape = _predict_output_head(
            module,
            lazy_sample=lazy_sample,
            images=images,
            mask=mask,
            image_path=image_path if lazy_sample else None,
            mask_path=mask_path if lazy_sample else None,
            mask_align_to_image=mask_align_to_image,
            reference_image_shape=reference_image_shape,
            requested_head=selected_output_head,
            affinity_crop_output_head=selected_output_head,
        )
    if distributed_single_volume_sharding and _should_skip_postprocess_on_rank(module):
        logger.info(
            "Completed local distributed inference shard; rank 0 will perform postprocessing."
        )
        del predictions_np, images, mask
        _cleanup_inference_memory(module, "distributed inference shard", release_model=True)
        _distributed_tta_barrier(module)
        return torch.tensor(0.0, device=module.device)
    if lazy_sample:
        labels = _maybe_load_lazy_labels(module, batch.get("label"), mode=mode)

    inference_duration = time.time() - inference_start
    logger.info(
        f"Inference completed in {inference_duration / 60:.2f} minutes ({inference_duration:.1f}s)"
    )
    predictions_np = apply_prediction_transform(module.cfg, predictions_np)

    logger.info("Prediction Summary:")
    logger.info(f"    Shape:  {predictions_np.shape}")
    logger.info(f"    Dtype:  {predictions_np.dtype}")
    if logger.isEnabledFor(logging.DEBUG):  # three passes over the whole prediction
        logger.debug(f"    Min:    {predictions_np.min():.6f}")
        logger.debug(f"    Max:    {predictions_np.max():.6f}")
        logger.debug(f"    Mean:   {predictions_np.mean():.6f}")

    save_intermediate = bool(getattr(inference_cfg, "save_results", False))
    if save_intermediate:
        logger.info("[STAGE: Saving Intermediate Predictions]")
        save_start = time.time()
        _save_raw_predictions(
            module,
            predictions_np,
            filenames=filenames,
            mode=mode,
            batch_meta=batch.get("image_meta_dict"),
            output_head=selected_output_head,
        )

        save_all_heads = bool(getattr(inference_cfg, "save_all_heads", False))
        model_head_names = get_model_head_names(module.cfg)
        # The saved file already covers the configured head(s), merged or not.
        extra_head_names = [
            head_name for head_name in model_head_names if head_name not in configured_heads
        ]
        if save_all_heads and extra_head_names:
            logger.info(f"Saving additional output heads: {', '.join(extra_head_names)}")
            for head_name in extra_head_names:
                extra_predictions_np, _ = _predict_output_head(
                    module,
                    lazy_sample=lazy_sample,
                    images=images,
                    mask=mask,
                    image_path=image_path if lazy_sample else None,
                    mask_path=mask_path if lazy_sample else None,
                    mask_align_to_image=mask_align_to_image,
                    reference_image_shape=reference_image_shape,
                    requested_head=head_name,
                )
                _save_raw_predictions(
                    module,
                    apply_prediction_transform(module.cfg, extra_predictions_np),
                    filenames=filenames,
                    mode=mode,
                    batch_meta=batch.get("image_meta_dict"),
                    output_head=head_name,
                )
                del extra_predictions_np
                _cleanup_inference_memory(module, f"extra head {head_name} save")
        logger.info(f"Intermediate predictions saved ({time.time() - save_start:.1f}s)")

    del images, mask
    _cleanup_inference_memory(module, "model inference", release_model=True)

    # In tune mode, skip decoding — the Optuna tuner will handle it.
    if mode == "tune":
        logger.info("Tune mode: skipping decoding (Optuna tuner will handle it)")
        cache = getattr(module, "_tune_predictions_cache", None)
        if cache is None:
            cache = {}
            module._tune_predictions_cache = cache
        expected_batched_ndim = len(reference_image_shape) if reference_image_shape else 5
        for idx, name in enumerate(filenames):
            if predictions_np.ndim >= expected_batched_ndim and idx < predictions_np.shape[0]:
                sample = predictions_np[idx]
            else:
                sample = predictions_np
            cache[name] = apply_storage_dtype_transform(module.cfg, sample)
        del predictions_np
        _cleanup_inference_memory(module, "tune prediction")
        _distributed_tta_barrier(module)
        return torch.tensor(0.0, device=module.device)

    decode_after = bool(getattr(getattr(module.cfg, "decoding", None), "enabled", True))
    if not decode_after:
        if _evaluation_context_from_module(module).is_enabled:
            logger.warning(
                "Skipping evaluation because decoding.enabled=false produced only raw predictions."
            )
        del predictions_np
        _log_volume_header(volume_name, "VOLUME COMPLETE")
        _cleanup_inference_memory(module, "whole-volume inference", release_model=True)
        _distributed_tta_barrier(module)
        return torch.tensor(0.0, device=module.device)

    configured_save_dtype = getattr(inference_cfg, "save_dtype", None)
    if save_intermediate and is_lossy_storage_dtype(predictions_np.dtype, configured_save_dtype):
        logger.warning(
            "inference.save_dtype=%r is lossy relative to in-memory prediction dtype %s: "
            "cold decoding/evaluation uses in-memory %s predictions (storage-only save_dtype "
            "contract), whereas future intermediate-cache replay decodes the persisted %s "
            "artifact and may differ near strict decode thresholds. Leave inference.save_dtype "
            "unset or lossless (%s) for bit-exact cold/intermediate replay parity.",
            configured_save_dtype,
            predictions_np.dtype,
            predictions_np.dtype,
            configured_save_dtype,
            predictions_np.dtype,
        )

    decoded_predictions = _decode_and_save_final(
        module,
        predictions_np,
        filenames=filenames,
        mode=mode,
        batch_meta=batch.get("image_meta_dict"),
    )
    del predictions_np
    _cleanup_inference_memory(module, "decoding")
    _evaluate_decoded_predictions(
        module,
        decoded_predictions,
        (
            _apply_affinity_inference_crop_if_needed(
                module,
                labels,
                reference_spatial_shape=reference_spatial_shape,
                item_name="labels",
                output_head=(None if merge_heads else selected_output_head),
            )
            if labels is not None
            else None
        ),
        filenames=filenames,
        batch_idx=batch_idx,
    )
    _log_volume_header(volume_name, "VOLUME COMPLETE")
    del decoded_predictions
    _cleanup_inference_memory(module, "evaluation")
    _distributed_tta_barrier(module)
    return torch.tensor(0.0, device=module.device)
