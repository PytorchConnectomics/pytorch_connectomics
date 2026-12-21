"""Lazy sliding-window inference utilities."""

from __future__ import annotations

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from ..models.memory_format import apply_channels_last_3d, to_channels_last_3d_if_5d
from .channel_pruning import PrunableModelForward
from .window import compute_scan_interval as _get_scan_interval  # in-house

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - optional dependency fallback
    tqdm = None

from .lazy_distributed import distributed_context as _distributed_context
from .lazy_distributed import distributed_reduction_device as _distributed_reduction_device
from .lazy_distributed import (
    is_distributed_window_sharding_enabled as _is_distributed_window_sharding_enabled,
)
from .lazy_distributed import validate_distributed_patch_shard as _validate_distributed_patch_shard
from .lazy_readers import _build_accessor
from .tta import TTAPredictor
from .window import (
    apply_border_mask,
    build_sliding_accumulator_weight_maps,
    normalize_weighted_accumulator,
    resolve_border_mask,
    resolve_inferer_overlap,
    resolve_inferer_roi_size,
    resolve_model_output_dtype,
)


def _coerce_overlap(overlap: float | Sequence[float], spatial_dims: int) -> tuple[float, ...]:
    if isinstance(overlap, Sequence):
        if len(overlap) != spatial_dims:
            raise ValueError(
                f"Overlap rank mismatch: expected {spatial_dims} values, got {overlap}."
            )
        return tuple(float(v) for v in overlap)
    return tuple(float(overlap) for _ in range(spatial_dims))


def _snap_offsets(image_size: int, roi_size: int, stride: int, *, border_pad: int = 0) -> list[int]:
    if image_size <= roi_size:
        return [0]
    stride = max(1, stride)
    # border_pad > 0 adds windows whose centers land on the volume-face voxels
    # (offsets down to -border_pad and up past image_size-roi). Their reads are
    # reflect-padded; their real-voxel half lands on the boundary slices with
    # center (high) blending weight, so the face voxels get the same multi-window
    # coverage as the interior instead of sitting at a single window's edge with
    # ~0 weight (the volume-face >1 artifact). border_pad=0 = original grid.
    lo = -int(border_pad)
    hi = image_size - roi_size + int(border_pad)
    offsets = list(range(lo, hi + 1, stride))
    if not offsets or offsets[-1] != hi:
        offsets.append(hi)
    return offsets


def _build_window_slices(
    image_size: Sequence[int],
    roi_size: Sequence[int],
    overlap: Sequence[float],
    *,
    snap_to_edge: bool,
    face_windows: bool = True,
) -> list[tuple[slice, slice, slice]]:
    # Unfiltered form of the grid used by _build_intersecting_window_slices:
    # both derive from _build_window_axis_offsets so the full-volume and region
    # window grids share one source of truth (incl. the boundary-face windows)
    # and can never diverge.
    per_axis_offsets = _build_window_axis_offsets(
        image_size, roi_size, overlap, snap_to_edge=snap_to_edge, face_windows=face_windows
    )
    return [
        (
            slice(int(start[0]), int(start[0]) + int(roi_size[0])),
            slice(int(start[1]), int(start[1]) + int(roi_size[1])),
            slice(int(start[2]), int(start[2]) + int(roi_size[2])),
        )
        for start in itertools.product(*per_axis_offsets)
    ]


def _build_window_axis_offsets(
    image_size: Sequence[int],
    roi_size: Sequence[int],
    overlap: Sequence[float],
    *,
    snap_to_edge: bool,
    face_windows: bool = True,
) -> list[list[int]]:
    if snap_to_edge:
        strides = tuple(
            max(1, int(int(roi_size[axis]) * (1.0 - float(overlap[axis])))) for axis in range(3)
        )
    else:
        strides = _get_scan_interval(
            tuple(int(v) for v in image_size),
            tuple(int(v) for v in roi_size),
            num_spatial_dims=3,
            overlap=tuple(float(v) for v in overlap),
        )

    # Add boundary windows (centered on the volume faces) so face voxels get
    # full multi-window coverage. border_pad = roi - stride = the overlap width.
    # face_windows=False keeps the plain grid (fewer windows, single-window faces).
    return [
        _snap_offsets(
            int(image_size[axis]),
            int(roi_size[axis]),
            int(strides[axis]),
            border_pad=max(0, int(roi_size[axis]) - int(strides[axis])) if face_windows else 0,
        )
        for axis in range(3)
    ]


def _build_intersecting_window_slices(
    image_size: Sequence[int],
    roi_size: Sequence[int],
    overlap: Sequence[float],
    *,
    region_start: Sequence[int],
    region_stop: Sequence[int],
    snap_to_edge: bool,
    face_windows: bool = True,
) -> list[tuple[slice, slice, slice]]:
    """Build full-volume-grid windows intersecting one bounded output region."""
    per_axis_offsets = _build_window_axis_offsets(
        image_size,
        roi_size,
        overlap,
        snap_to_edge=snap_to_edge,
        face_windows=face_windows,
    )
    intersecting_offsets = []
    for axis, offsets in enumerate(per_axis_offsets):
        start = int(region_start[axis])
        stop = int(region_stop[axis])
        size = int(roi_size[axis])
        intersecting_offsets.append(
            [offset for offset in offsets if offset < stop and offset + size > start]
        )

    return [
        (
            slice(int(start[0]), int(start[0]) + int(roi_size[0])),
            slice(int(start[1]), int(start[1]) + int(roi_size[1])),
            slice(int(start[2]), int(start[2]) + int(roi_size[2])),
        )
        for start in itertools.product(*intersecting_offsets)
    ]


def _resolve_target_context(sliding_cfg, roi_size: Sequence[int]) -> tuple[int, int, int]:
    context_cfg = list(getattr(sliding_cfg, "target_context", []) or [])
    if not context_cfg:
        return (0, 0, 0)
    if len(context_cfg) == 1:
        context_cfg = context_cfg * 3
    if len(context_cfg) != 3:
        raise ValueError(
            f"inference.window.target_context must have length 1 or 3, got {context_cfg}."
        )
    context = (int(context_cfg[0]), int(context_cfg[1]), int(context_cfg[2]))
    if any(v < 0 for v in context):
        raise ValueError(
            f"inference.window.target_context values must be non-negative, got {context}."
        )
    if len(tuple(roi_size)) != 3:
        raise ValueError("Lazy sliding-window target_context currently supports 3D only.")
    return context


def _crop_prediction_to_roi(
    prediction: torch.Tensor,
    *,
    roi_size: Sequence[int],
    target_context: Sequence[int],
    scope: str,
) -> torch.Tensor:
    spatial = tuple(int(v) for v in prediction.shape[2:])
    roi = tuple(int(v) for v in roi_size)
    context = tuple(int(v) for v in target_context)
    if not any(context):
        if spatial != roi:
            raise RuntimeError(
                f"{scope} requires model predictions to have the same spatial shape as the "
                f"sliding-window ROI. Got prediction.shape={tuple(prediction.shape)} and "
                f"roi_size={roi}."
            )
        return prediction

    expected_with_context = tuple(roi[axis] + 2 * context[axis] for axis in range(3))
    if spatial != expected_with_context:
        raise RuntimeError(
            f"{scope} with target_context={context} expected prediction spatial shape "
            f"{expected_with_context}, got {spatial}."
        )

    slices = [slice(None), slice(None)]
    for axis in range(3):
        start = context[axis]
        slices.append(slice(start, start + roi[axis]))
    return prediction[tuple(slices)]


def _transfer_batch(array: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(array)
    if device.type == "cuda":
        return tensor.pin_memory().to(device=device, dtype=torch.float32, non_blocking=True)
    return tensor.to(device=device, dtype=torch.float32)


@torch.inference_mode()
def _lazy_sliding_window(
    cfg,
    forward_fn,
    image_path: str,
    *,
    region_start: Optional[Sequence[int]],
    region_stop: Optional[Sequence[int]],
    mask_path: Optional[str],
    mask_align_to_image: bool,
    device: torch.device | str,
    requested_heads: Sequence[Optional[str]],
    enable_distributed_window_sharding: bool,
    accumulator_reduce: Optional[
        Callable[[torch.Tensor, torch.Tensor], Optional[tuple[torch.Tensor, torch.Tensor]]]
    ] = None,
    progress_desc: str,
) -> list[torch.Tensor]:
    """Lazy sliding-window inference over a bounded ZYX region.

    Returns one prediction per entry of ``requested_heads``; every window batch
    is read and sent through the network once for all of them.

    ``region_start`` / ``region_stop`` may be ``None``, in which case the region
    covers the whole transformed/padded volume. Windows are always selected from
    the full-volume grid so region boundaries use real neighboring data whenever
    they are not true volume boundaries. When ``enable_distributed_window_sharding``
    is True, windows are sharded across ranks (``[rank::world_size]``) and the
    accumulators are reduced to rank 0 before finalization.
    """
    roi_size = resolve_inferer_roi_size(cfg)
    if roi_size is None:
        raise ValueError(
            "Lazy sliding-window inference requires inference.window.window_size "
            "or model.output_size to be configured."
        )
    if len(roi_size) != 3:
        raise ValueError(
            f"Lazy sliding-window inference currently supports 3D only, got {roi_size}."
        )

    overlap = _coerce_overlap(resolve_inferer_overlap(cfg, roi_size), spatial_dims=3)
    sliding_cfg = getattr(getattr(cfg, "inference", None), "window", None)
    dl_cfg = getattr(getattr(cfg, "data", None), "dataloader", None)
    sw_batch_size = max(
        1,
        int(getattr(sliding_cfg, "sw_batch_size", None) or getattr(dl_cfg, "batch_size", 1)),
    )
    blend_mode = str(getattr(sliding_cfg, "blending", "bump")).strip().lower()
    outer_pad_mode = getattr(sliding_cfg, "padding_mode", "constant")
    outer_pad_value = float(getattr(sliding_cfg, "cval", 0.0))
    snap_to_edge = bool(getattr(sliding_cfg, "snap_to_edge", False))
    face_windows = bool(getattr(sliding_cfg, "face_windows", True))
    target_context = _resolve_target_context(sliding_cfg, roi_size)
    read_patch_size = tuple(int(roi_size[axis]) + 2 * target_context[axis] for axis in range(3))
    channels_last = bool(getattr(getattr(cfg, "model", None), "channels_last_3d", False))
    if channels_last:
        module = forward_fn
        if isinstance(forward_fn, PrunableModelForward):
            module = forward_fn.model
        elif not isinstance(forward_fn, torch.nn.Module):
            module = getattr(forward_fn, "__self__", None)
        if isinstance(module, torch.nn.Module):
            apply_channels_last_3d(module)
    predictor = TTAPredictor(cfg=cfg, sliding_inferer=None, forward_fn=forward_fn)
    if predictor.is_distributed_sharding_enabled():
        raise RuntimeError(
            "Lazy sliding-window inference does not support "
            "`inference.test_time_augmentation.distributed_sharding`. Disable it first."
        )

    infer_device = torch.device(device)
    accumulation_device = torch.device("cpu")
    _is_dist, rank, world_size = _distributed_context()
    reduction_device = _distributed_reduction_device(infer_device)

    with _build_accessor(cfg, image_path, kind="image", mode="test") as image_accessor:
        bounds_shape = tuple(int(v) for v in image_accessor.padded_spatial_shape)
        if any(bounds_shape[idx] < int(roi_size[idx]) for idx in range(3)):
            raise ValueError(
                "Lazy sliding-window inference requires the transformed test volume to be at "
                f"least as large as the ROI in every axis. Got bounds_shape={bounds_shape}, "
                f"roi_size={tuple(int(v) for v in roi_size)}."
            )

        start = (0, 0, 0) if region_start is None else tuple(max(0, int(v)) for v in region_start)
        stop = (
            bounds_shape
            if region_stop is None
            else tuple(min(bounds_shape[idx], int(region_stop[idx])) for idx in range(3))
        )
        if any(stop[idx] <= start[idx] for idx in range(3)):
            raise ValueError(f"Empty lazy inference region: start={start}, stop={stop}")
        output_size = tuple(int(stop[idx]) - int(start[idx]) for idx in range(3))

        global_patch_slices = _build_intersecting_window_slices(
            bounds_shape,
            roi_size,
            overlap,
            region_start=start,
            region_stop=stop,
            snap_to_edge=snap_to_edge,
            face_windows=face_windows,
        )
        all_records: list[
            tuple[tuple[int, int, int], tuple[slice, slice, slice], tuple[slice, slice, slice]]
        ] = []
        for patch_slice in global_patch_slices:
            patch_start = (
                int(patch_slice[0].start),
                int(patch_slice[1].start),
                int(patch_slice[2].start),
            )
            patch_stop = (
                patch_start[0] + int(roi_size[0]),
                patch_start[1] + int(roi_size[1]),
                patch_start[2] + int(roi_size[2]),
            )
            intersection_start = (
                max(patch_start[0], start[0]),
                max(patch_start[1], start[1]),
                max(patch_start[2], start[2]),
            )
            intersection_stop = (
                min(patch_stop[0], stop[0]),
                min(patch_stop[1], stop[1]),
                min(patch_stop[2], stop[2]),
            )
            if any(intersection_stop[axis] <= intersection_start[axis] for axis in range(3)):
                continue

            prediction_slices = (
                slice(
                    intersection_start[0] - patch_start[0],
                    intersection_stop[0] - patch_start[0],
                ),
                slice(
                    intersection_start[1] - patch_start[1],
                    intersection_stop[1] - patch_start[1],
                ),
                slice(
                    intersection_start[2] - patch_start[2],
                    intersection_stop[2] - patch_start[2],
                ),
            )
            output_slices = (
                slice(intersection_start[0] - start[0], intersection_stop[0] - start[0]),
                slice(intersection_start[1] - start[1], intersection_stop[1] - start[1]),
                slice(intersection_start[2] - start[2], intersection_stop[2] - start[2]),
            )
            all_records.append((patch_start, prediction_slices, output_slices))

        if enable_distributed_window_sharding:
            patch_records = all_records[rank::world_size]
            _validate_distributed_patch_shard(
                local_count=len(patch_records),
                total_count=len(all_records),
                reduction_device=reduction_device,
            )
        else:
            patch_records = all_records

        border_mask = resolve_border_mask(cfg, len(roi_size))
        output_dtype = resolve_model_output_dtype(cfg)
        value_importance_map, weight_importance_map = build_sliding_accumulator_weight_maps(
            tuple(int(v) for v in roi_size),
            mode=blend_mode,
            device=accumulation_device,
            value_dtype=output_dtype,
        )
        value_importance_map = apply_border_mask(value_importance_map, border_mask)
        weight_importance_map = apply_border_mask(weight_importance_map, border_mask)
        value_importance_map = value_importance_map.unsqueeze(0).unsqueeze(0)
        weight_importance_map = weight_importance_map.unsqueeze(0).unsqueeze(0)

        mask_accessor = (
            _build_accessor(cfg, mask_path, kind="mask", mode="test")
            if mask_path is not None
            else None
        )
        try:
            value_accumulators = None
            # Weight accumulator matches the value/output dtype (fp16) — same map,
            # same dtype keeps value_acc <= weight_acc so the normalized output is
            # bounded by 1, and halves this accumulator's memory.
            weight_accumulator = torch.zeros(
                (1, 1, *output_size), device=accumulation_device, dtype=output_dtype
            )

            num_patch_batches = math.ceil(len(patch_records) / sw_batch_size)
            progress_bar = None
            if tqdm is not None:
                desc = progress_desc
                if enable_distributed_window_sharding:
                    desc = f"{progress_desc} rank {rank}/{world_size}"
                progress_bar = tqdm(
                    total=num_patch_batches,
                    desc=desc,
                    leave=True,
                    disable=enable_distributed_window_sharding and rank != 0,
                )

            def read_batch(batch_start):
                current_records = patch_records[batch_start : batch_start + sw_batch_size]
                image_batch = []
                mask_batch: list[Any] | None = [] if mask_accessor is not None else None
                batch_records = []

                for patch_start, prediction_slices, output_slices in current_records:
                    read_location = tuple(
                        patch_start[axis] - target_context[axis] for axis in range(3)
                    )
                    image_batch.append(
                        image_accessor.read_patch(
                            read_location,
                            read_patch_size,
                            outer_pad_mode=outer_pad_mode,
                            outer_pad_value=outer_pad_value,
                        )
                    )
                    if mask_accessor is not None and mask_batch is not None:
                        mask_batch.append(
                            mask_accessor.read_patch(
                                read_location,
                                read_patch_size,
                                outer_pad_mode="constant",
                                outer_pad_value=0.0,
                            )
                        )
                    batch_records.append((prediction_slices, output_slices))

                return (
                    np.stack(image_batch),
                    np.stack(mask_batch) if mask_batch is not None else None,
                    batch_records,
                )

            # Keep all accessor/cache use on one thread. Only the next batch can be pending.
            executor = None
            pending = None
            try:
                if num_patch_batches > 1 and getattr(sliding_cfg, "prefetch", True):
                    executor = ThreadPoolExecutor(max_workers=1)
                    pending = executor.submit(read_batch, 0)
                for batch_start in range(0, len(patch_records), sw_batch_size):
                    if executor is None:
                        images, masks, batch_records = read_batch(batch_start)
                    else:
                        assert pending is not None
                        images, masks, batch_records = pending.result()
                        next_start = batch_start + sw_batch_size
                        pending = (
                            executor.submit(read_batch, next_start)
                            if next_start < len(patch_records)
                            else None
                        )

                    image_tensor = to_channels_last_3d_if_5d(
                        _transfer_batch(images, infer_device), channels_last
                    )
                    mask_tensor = (
                        _transfer_batch(masks, infer_device) if masks is not None else None
                    )

                    predictions = [
                        _crop_prediction_to_roi(
                            prediction,
                            roi_size=roi_size,
                            target_context=target_context,
                            scope="Lazy sliding-window inference",
                        )
                        .detach()
                        .to(device=accumulation_device, dtype=output_dtype)
                        for prediction in predictor.predict_heads(
                            image_tensor,
                            requested_heads,
                            mask=mask_tensor,
                            mask_align_to_image=mask_align_to_image,
                        )
                    ]
                    if value_accumulators is None:
                        value_accumulators = [
                            torch.zeros(
                                (1, int(prediction.shape[1]), *output_size),
                                device=accumulation_device,
                                dtype=output_dtype,
                            )
                            for prediction in predictions
                        ]

                    for patch_idx, (prediction_slices, output_slices) in enumerate(batch_records):
                        output_index = (slice(None), slice(None), *output_slices)
                        prediction_index = (
                            slice(patch_idx, patch_idx + 1),
                            slice(None),
                            *prediction_slices,
                        )
                        importance_index = (slice(None), slice(None), *prediction_slices)
                        for value_accumulator, prediction in zip(value_accumulators, predictions):
                            value_accumulator[output_index].addcmul_(
                                prediction[prediction_index],
                                value_importance_map[importance_index],
                            )
                        weight_accumulator[output_index].add_(
                            weight_importance_map[importance_index]
                        )

                    if progress_bar is not None:
                        progress_bar.update(1)
            finally:
                if pending is not None:
                    pending.cancel()
                if executor is not None:
                    executor.shutdown(wait=True)
                if progress_bar is not None:
                    progress_bar.close()

            if value_accumulators is None:
                rank_suffix = f" on rank {rank}" if enable_distributed_window_sharding else ""
                raise RuntimeError(
                    f"No lazy sliding-window patches were generated for {image_path}{rank_suffix}."
                )

            outputs = []
            for value_accumulator in value_accumulators:
                head_weight_accumulator = weight_accumulator
                if accumulator_reduce is not None:
                    # The hook returns new tensors, so every head reduces the same
                    # local weights.
                    reduced = accumulator_reduce(value_accumulator, weight_accumulator)
                    if reduced is None:
                        # Non-root rank: reduction has been performed; nothing
                        # more to do here.
                        outputs.append(
                            torch.empty(
                                0, device=infer_device if infer_device.type == "cuda" else "cpu"
                            )
                        )
                        continue
                    value_accumulator, head_weight_accumulator = reduced

                value_accumulator = normalize_weighted_accumulator(
                    value_accumulator, head_weight_accumulator
                )
                outputs.append(value_accumulator.cpu())
            del weight_accumulator
            return outputs
        finally:
            if mask_accessor is not None:
                mask_accessor.close()


def lazy_predict_region(
    cfg,
    forward_fn,
    image_path: str,
    *,
    region_start: Sequence[int],
    region_stop: Sequence[int],
    mask_path: Optional[str] = None,
    mask_align_to_image: bool = False,
    device: torch.device | str = "cpu",
    requested_head: Optional[str] = None,
) -> torch.Tensor:
    """Run lazy sliding-window inference for one bounded region.

    ``region_start`` and ``region_stop`` are in transformed/padded ZYX
    coordinates. Only this region is accumulated in CPU memory. Windows are
    selected from the full-volume sliding-window grid, so region boundaries use
    real neighboring data whenever they are not true volume boundaries.
    """
    return _lazy_sliding_window(
        cfg,
        forward_fn,
        image_path,
        region_start=region_start,
        region_stop=region_stop,
        mask_path=mask_path,
        mask_align_to_image=mask_align_to_image,
        device=device,
        requested_heads=[requested_head],
        enable_distributed_window_sharding=False,
        progress_desc="Lazy region sliding-window",
    )[0]


def lazy_predict_volume(
    cfg,
    forward_fn,
    image_path: str,
    *,
    mask_path: Optional[str] = None,
    mask_align_to_image: bool = False,
    device: torch.device | str = "cpu",
    requested_head: Optional[str] = None,
) -> torch.Tensor:
    """Run lazy sliding-window inference directly from disk-backed volumes."""
    return _lazy_predict_volume(
        cfg,
        forward_fn,
        image_path,
        mask_path=mask_path,
        mask_align_to_image=mask_align_to_image,
        device=device,
        requested_heads=[requested_head],
    )[0]


def lazy_predict_volume_heads(
    cfg,
    forward_fn,
    image_path: str,
    *,
    heads: Sequence[str],
    mask_path: Optional[str] = None,
    mask_align_to_image: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Predict several output heads in one lazy pass over the volume.

    Each head equals ``lazy_predict_volume(requested_head=head)``; the windows
    are read and sent through the network once instead of once per head. All
    head accumulators are held at the same time.
    """
    heads = list(heads)
    predictions = _lazy_predict_volume(
        cfg,
        forward_fn,
        image_path,
        mask_path=mask_path,
        mask_align_to_image=mask_align_to_image,
        device=device,
        requested_heads=heads,
    )
    return dict(zip(heads, predictions))


def _lazy_predict_volume(
    cfg,
    forward_fn,
    image_path: str,
    *,
    mask_path: Optional[str],
    mask_align_to_image: bool,
    device: torch.device | str,
    requested_heads: Sequence[Optional[str]],
) -> list[torch.Tensor]:
    distributed = _is_distributed_window_sharding_enabled(cfg)
    accumulator_reduce = None
    if distributed:
        from .lazy_distributed import (
            distributed_reduction_device,
            make_accumulator_reduce_hook,
        )

        sliding_cfg = getattr(getattr(cfg, "inference", None), "window", None)
        chunk_mb = int(getattr(sliding_cfg, "distributed_reduce_chunk_mb", 128) or 128)
        infer_device = torch.device(device) if not isinstance(device, torch.device) else device
        accumulator_reduce = make_accumulator_reduce_hook(
            reduction_device=distributed_reduction_device(infer_device),
            chunk_mb=chunk_mb,
        )
    return _lazy_sliding_window(
        cfg,
        forward_fn,
        image_path,
        region_start=None,
        region_stop=None,
        mask_path=mask_path,
        mask_align_to_image=mask_align_to_image,
        device=device,
        requested_heads=requested_heads,
        enable_distributed_window_sharding=distributed,
        accumulator_reduce=accumulator_reduce,
        progress_desc="Lazy sliding-window",
    )
