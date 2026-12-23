"""Patch-first local test-time augmentation: one sliding pass, all views per ROI batch."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

import torch

from ..config.hardware import empty_accelerator_cache
from ..utils.tta_combinations import _resolve_ensemble_mode_map
from .tta_affinity import ViewValidity, _plan_selected_view, invert_view, valid_slices_for_shift
from .tta_ensemble import TTAEnsembleAccumulator
from .window import (
    _extract_padded_patch_batch,
    _resolve_sliding_window_runtime,
    build_sliding_accumulator_weight_maps,
    dense_patch_slices,
    normalize_weighted_accumulator,
    resolve_inferer_roi_size,
    resolve_model_output_dtype,
)
from .window import compute_scan_interval as _get_scan_interval

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

logger = logging.getLogger(__name__)


class TTAPatchFirstMixin:
    """``TTAPredictor`` methods for patch-first local TTA."""

    if TYPE_CHECKING:
        # Host members (cfg, forward path, sibling mixin) live on ``TTAPredictor``.
        def __getattr__(self, name: str) -> Any: ...

    def _is_patch_first_local_tta_enabled(self) -> bool:
        tta_cfg = self._get_tta_cfg()
        return bool(
            tta_cfg is not None
            and getattr(tta_cfg, "enabled", False)
            and getattr(tta_cfg, "patch_first_local", False)
            and self.sliding_inferer is not None
        )

    def _predict_patch_first_local(
        self,
        images: torch.Tensor,
        mask: Optional[torch.Tensor],
        mask_align_to_image: bool,
    ) -> torch.Tensor:
        tta_cfg = self._get_tta_cfg()
        if tta_cfg is None:
            raise ValueError("Patch-first local TTA requires test-time augmentation config.")

        augmentation_combinations = self._build_augmentation_combinations(tta_cfg, images.dim())
        if len(augmentation_combinations) == 1 and augmentation_combinations[0] == ([], None, 0):
            return self._predict_prepared_tensor(
                images,
                mask,
                mask_align_to_image,
                use_sliding=True,
            )

        roi_size = resolve_inferer_roi_size(self.cfg)
        if roi_size is None:
            raise ValueError(
                "Patch-first local TTA requires inference.window.window_size "
                "or model.output_size to be configured."
            )

        runtime = _resolve_sliding_window_runtime(self.cfg, roi_size)
        infer_device = (
            torch.device(runtime["sw_device"])
            if runtime["sw_device"] is not None
            else images.device
        )
        accumulation_device = (
            torch.device(runtime["output_device"])
            if runtime["output_device"] is not None
            else torch.device("cpu")
        )
        ensemble_mode = getattr(tta_cfg, "ensemble_mode", "mean")
        activation_mode = self._get_activation_mode()
        empty_cache_interval = int(getattr(tta_cfg, "empty_cache_interval", 4))
        distributed_sharding = self.is_distributed_sharding_enabled()
        local_indices = self._resolve_local_augmentation_indices(
            augmentation_combinations,
            distributed_sharding=distributed_sharding,
        )
        local_combinations = [augmentation_combinations[index] for index in local_indices]
        affinity_plan, lazy_affinity_plan = self._prepare_affinity_plan(augmentation_combinations)
        self._last_distributed_sharding_active = distributed_sharding

        logger.info(
            "Patch-first local TTA enabled: each rank slides once over its shard and "
            "evaluates its local TTA variants inside each ROI batch."
        )
        if runtime["output_device"] is None and images.device.type == "cuda":
            logger.info(
                "Patch-first local TTA is accumulating full-volume outputs on CPU by default "
                "to avoid GPU OOM from per-augmentation buffers. Set "
                "`inference.window.output_device` to override this."
            )

        outputs = []
        spatial_dims = len(roi_size)
        _is_dist, rank, _world_size = self._distributed_context()
        for batch_idx in range(images.shape[0]):
            sample = images[batch_idx : batch_idx + 1]
            original_size = tuple(int(v) for v in sample.shape[-spatial_dims:])
            self._validate_patch_first_local_supported(
                local_combinations,
                image_size=original_size,
                roi_size=tuple(int(v) for v in roi_size),
            )

            padded_size = tuple(
                max(original_size[axis], int(roi_size[axis])) for axis in range(spatial_dims)
            )
            scan_overlap = runtime["overlap"]
            if not isinstance(scan_overlap, tuple):
                scan_overlap = tuple(float(scan_overlap) for _ in range(spatial_dims))
            scan_interval = _get_scan_interval(
                padded_size,
                roi_size,
                num_spatial_dims=spatial_dims,
                overlap=scan_overlap,
            )
            patch_slices = dense_patch_slices(
                padded_size,
                roi_size,
                scan_interval,
                return_slice=True,
            )
            num_patch_batches = max(
                1,
                (len(patch_slices) + runtime["sw_batch_size"] - 1) // runtime["sw_batch_size"],
            )
            output_dtype = resolve_model_output_dtype(self.cfg)
            legacy_value_map, legacy_weight_map = build_sliding_accumulator_weight_maps(
                tuple(int(v) for v in roi_size),
                mode=runtime["mode"],
                device=accumulation_device,
                value_dtype=output_dtype,
            )
            partial_value_map, partial_weight_map = build_sliding_accumulator_weight_maps(
                tuple(int(v) for v in roi_size),
                mode=runtime["mode"],
                device=accumulation_device,
                value_dtype=torch.float32,
            )
            legacy_value_map = legacy_value_map.unsqueeze(0).unsqueeze(0)
            legacy_weight_map = legacy_weight_map.unsqueeze(0).unsqueeze(0)
            partial_value_map = partial_value_map.unsqueeze(0).unsqueeze(0)
            partial_weight_map = partial_weight_map.unsqueeze(0).unsqueeze(0)

            full_accumulators: list[Optional[torch.Tensor]] = [None] * len(local_combinations)
            partial_accumulators: list[Optional[torch.Tensor]] = [None] * len(local_combinations)
            legacy_weight_accumulator: Optional[torch.Tensor] = None
            partial_weight_accumulators: dict[tuple[int, ...], torch.Tensor] = {}
            raw_full_channels: Optional[list[int]] = None
            raw_partial_channels: Optional[list[int]] = None
            early_selection: Optional[tuple[list[int], list[Optional[str]]]] = None
            num_raw_channels: Optional[int] = None
            tta_forward_calls = 0
            progress_bar = None
            if tqdm is not None:
                desc = f"Patch-first TTA x{len(local_combinations)}"
                if distributed_sharding:
                    desc += f" rank {rank}"
                progress_bar = tqdm(total=num_patch_batches, desc=desc, leave=True)

            try:
                for batch_start in range(0, len(patch_slices), runtime["sw_batch_size"]):
                    current_slices = patch_slices[
                        batch_start : batch_start + runtime["sw_batch_size"]
                    ]
                    image_batch, locations = _extract_padded_patch_batch(
                        sample,
                        current_slices,
                        roi_size=tuple(int(v) for v in roi_size),
                        padding_mode=runtime["padding_mode"],
                        cval=runtime["cval"],
                    )
                    image_batch = image_batch.to(device=infer_device, dtype=torch.float32)

                    weights_added = False
                    for local_index, view_index in enumerate(local_indices):
                        flip_axes, rotation_plane, k_rotations = augmentation_combinations[
                            view_index
                        ]
                        x_aug = image_batch
                        if flip_axes:
                            flip_dims = [
                                axis + 2
                                for axis in (
                                    flip_axes if isinstance(flip_axes, list) else [flip_axes]
                                )
                            ]
                            x_aug = torch.flip(x_aug, dims=flip_dims)

                        if rotation_plane is not None and k_rotations > 0:
                            x_aug = torch.rot90(x_aug, k=k_rotations, dims=rotation_plane)

                        pred = self._run_direct_network(x_aug)
                        if lazy_affinity_plan:
                            affinity_plan, lazy_affinity_plan = self._prepare_affinity_plan(
                                augmentation_combinations,
                                num_raw=int(pred.shape[1]),
                            )

                        spatial_plane = (
                            None
                            if rotation_plane is None
                            else (int(rotation_plane[0]) - 2, int(rotation_plane[1]) - 2)
                        )
                        view_plan = (
                            None if affinity_plan is None else affinity_plan.views[view_index]
                        )
                        compact = self._orig_to_compact
                        original_width = int(pred.shape[1])
                        if compact is not None:
                            original_width = self._resolve_early_num_raw(affinity_plan)
                            selected, _ = self._resolve_early_channel_selection(original_width)
                            selection = _plan_selected_view(view_plan, selected, original_width)
                            assert selection is not None
                            sources, view_plan = selection
                            pred = pred[:, [compact[ch] for ch in sources]]
                        pred, _roi_validity = invert_view(
                            pred,
                            flip_axes=flip_axes,
                            rotation_plane_spatial=spatial_plane,
                            k=k_rotations,
                            view_plan=view_plan,
                            tta_plan=affinity_plan if compact is None else None,
                        )

                        if tuple(int(v) for v in pred.shape[2:]) != tuple(int(v) for v in roi_size):
                            raise RuntimeError(
                                "Patch-first local TTA requires patch predictions to preserve "
                                f"the ROI spatial shape. Got prediction.shape={tuple(pred.shape)} "
                                f"and roi_size={roi_size}."
                            )

                        if num_raw_channels is None:
                            num_raw_channels = original_width
                            early_selection = self._resolve_early_channel_selection(
                                num_raw_channels
                            )
                            kept_channels = (
                                list(early_selection[0])
                                if early_selection is not None
                                else list(range(num_raw_channels))
                            )
                            partial_set = (
                                set()
                                if affinity_plan is None
                                else set(affinity_plan.partial_channels)
                            )
                            raw_partial_channels = [ch for ch in kept_channels if ch in partial_set]
                            raw_full_channels = [
                                ch for ch in kept_channels if ch not in partial_set
                            ]
                            if raw_full_channels:
                                legacy_weight_accumulator = torch.zeros(
                                    (1, 1, *padded_size),
                                    device=accumulation_device,
                                    dtype=torch.float32,
                                )
                            if raw_partial_channels:
                                shift_keys: set[tuple[int, ...]] = {()}
                                if affinity_plan is not None:
                                    kept_partial_set = set(raw_partial_channels)
                                    for v_idx in local_indices:
                                        for move in affinity_plan.views[v_idx].moves:
                                            if (
                                                move.dst in kept_partial_set
                                                and move.shift is not None
                                            ):
                                                shift_keys.add(move.shift)
                                partial_weight_accumulators = {
                                    key: torch.zeros(
                                        (1, 1, *padded_size),
                                        device=accumulation_device,
                                        dtype=torch.float32,
                                    )
                                    for key in shift_keys
                                }
                        elif original_width != num_raw_channels:
                            raise RuntimeError(
                                "Patch-first local TTA model output channel count changed between "
                                f"views: expected {num_raw_channels}, got {int(pred.shape[1])}."
                            )

                        assert raw_full_channels is not None
                        assert raw_partial_channels is not None
                        if not weights_added:
                            for location in locations:
                                global_slices = tuple(
                                    slice(
                                        int(location[axis]),
                                        int(location[axis]) + int(roi_size[axis]),
                                    )
                                    for axis in range(spatial_dims)
                                )
                                if legacy_weight_accumulator is not None:
                                    legacy_weight_accumulator[
                                        (slice(None), slice(None), *global_slices)
                                    ] += legacy_weight_map
                                for (
                                    shift_key,
                                    weight_accumulator,
                                ) in partial_weight_accumulators.items():
                                    valid_box = (
                                        tuple(slice(0, int(size)) for size in roi_size)
                                        if not shift_key
                                        else valid_slices_for_shift(roi_size, shift_key)
                                    )
                                    local_slices = tuple(
                                        slice(int(box.start), int(box.stop)) for box in valid_box
                                    )
                                    shifted_global = tuple(
                                        slice(
                                            int(location[axis]) + int(local_slices[axis].start),
                                            int(location[axis]) + int(local_slices[axis].stop),
                                        )
                                        for axis in range(spatial_dims)
                                    )
                                    weight_accumulator[
                                        (slice(None), slice(None), *shifted_global)
                                    ] += partial_weight_map[
                                        (slice(None), slice(None), *local_slices)
                                    ]
                            weights_added = True

                        pred = pred.detach().to(device=accumulation_device)
                        # Accumulator metadata stays in original channel coordinates.
                        full_indices, partial_indices = raw_full_channels, raw_partial_channels
                        if compact is not None:
                            positions = {ch: i for i, ch in enumerate(selected)}
                            full_indices = [positions[ch] for ch in raw_full_channels]
                            partial_indices = [positions[ch] for ch in raw_partial_channels]
                        if raw_full_channels and full_accumulators[local_index] is None:
                            full_accumulators[local_index] = torch.zeros(
                                (1, len(raw_full_channels), *padded_size),
                                device=accumulation_device,
                                dtype=output_dtype,
                            )
                        if raw_partial_channels and partial_accumulators[local_index] is None:
                            partial_accumulators[local_index] = torch.zeros(
                                (1, len(raw_partial_channels), *padded_size),
                                device=accumulation_device,
                                dtype=torch.float32,
                            )

                        for patch_idx, location in enumerate(locations):
                            slices = tuple(
                                slice(
                                    int(location[axis]),
                                    int(location[axis]) + int(roi_size[axis]),
                                )
                                for axis in range(spatial_dims)
                            )
                            if raw_full_channels:
                                full_accumulator = full_accumulators[local_index]
                                assert full_accumulator is not None
                                full_accumulator[(slice(None), slice(None), *slices)].addcmul_(
                                    pred[patch_idx : patch_idx + 1, full_indices, ...].to(
                                        dtype=output_dtype
                                    ),
                                    legacy_value_map,
                                )
                            if raw_partial_channels:
                                partial_accumulator = partial_accumulators[local_index]
                                assert partial_accumulator is not None
                                partial_accumulator[(slice(None), slice(None), *slices)].addcmul_(
                                    pred[patch_idx : patch_idx + 1, partial_indices, ...].to(
                                        dtype=torch.float32
                                    ),
                                    partial_value_map,
                                )

                        tta_forward_calls += 1
                        if (
                            empty_cache_interval > 0
                            and tta_forward_calls % empty_cache_interval == 0
                        ):
                            empty_accelerator_cache()

                    if progress_bar is not None:
                        progress_bar.update(1)
            finally:
                if progress_bar is not None:
                    progress_bar.close()

            crop_slices = tuple(slice(0, int(size)) for size in original_size)
            if num_raw_channels is None:
                raise RuntimeError("Patch-first local TTA generated no predictions.")
            assert raw_full_channels is not None
            assert raw_partial_channels is not None
            accumulator: Optional[TTAEnsembleAccumulator] = None
            out_channels_count = (
                len(early_selection[0]) if early_selection is not None else num_raw_channels
            )
            ch_to_out = (
                {ch: out_i for out_i, ch in enumerate(early_selection[0])}
                if early_selection is not None
                else None
            )
            acc_dtype = torch.float32 if activation_mode == "after_tta" else output_dtype
            for local_index, view_index in enumerate(local_indices):
                raw_volume = torch.zeros(
                    (1, out_channels_count, *padded_size),
                    device=accumulation_device,
                    dtype=acc_dtype,
                )
                raw_validity: list = [None] * out_channels_count
                if raw_full_channels:
                    raw_full = full_accumulators[local_index]
                    full_accumulators[local_index] = None
                    if raw_full is None or legacy_weight_accumulator is None:
                        raise RuntimeError(
                            "Patch-first local TTA is missing a fully-valid view accumulator."
                        )
                    normalized_full = normalize_weighted_accumulator(
                        raw_full, legacy_weight_accumulator
                    )
                    dst_full = (
                        [ch_to_out[ch] for ch in raw_full_channels]
                        if ch_to_out is not None
                        else raw_full_channels
                    )
                    raw_volume[:, dst_full, ...] = normalized_full.to(dtype=acc_dtype)
                if raw_partial_channels:
                    raw_partial = partial_accumulators[local_index]
                    partial_accumulators[local_index] = None
                    if raw_partial is None:
                        raise RuntimeError(
                            "Patch-first local TTA is missing a partial-channel accumulator."
                        )
                    view_plan = None if affinity_plan is None else affinity_plan.views[view_index]
                    for partial_index, raw_channel in enumerate(raw_partial_channels):
                        shift = (
                            None if view_plan is None else view_plan.shift_for_channel(raw_channel)
                        )
                        shift_key = () if shift is None else shift
                        weight = partial_weight_accumulators[shift_key][:, 0, ...]
                        coverage = weight > 0
                        channel_sum = raw_partial[:, partial_index, ...]
                        safe_weight = torch.where(coverage, weight, weight.new_ones(()))
                        normalized = torch.where(
                            coverage,
                            channel_sum / safe_weight,
                            channel_sum.new_zeros(()),
                        )
                        dst_ch = ch_to_out[raw_channel] if ch_to_out is not None else raw_channel
                        raw_volume[:, dst_ch, ...] = normalized.to(dtype=acc_dtype)
                        raw_validity[dst_ch] = coverage

                raw_volume = raw_volume[(slice(None), slice(None), *crop_slices)]
                cropped_validity = []
                for entry in raw_validity:
                    if torch.is_tensor(entry):
                        cropped_validity.append(entry[(slice(None), *crop_slices)])
                    else:
                        cropped_validity.append(entry)
                if early_selection is not None:
                    selected_indices, selected_acts = early_selection
                    if activation_mode == "after_tta":
                        pred_processed = raw_volume.float()
                    else:
                        pred_processed = self._apply_selected_activations(
                            raw_volume,
                            selected_acts,
                            apply_activations=(activation_mode == "before_tta"),
                        )
                    selected_validity = ViewValidity(tuple(cropped_validity))
                elif activation_mode == "after_tta":
                    selected_indices = None
                    pred_processed = raw_volume.float()
                    selected_validity = ViewValidity(tuple(cropped_validity))
                else:
                    selected_indices = self._select_channel_indices(num_raw_channels)
                    pred_processed = self.apply_preprocessing(
                        raw_volume, apply_activations=(activation_mode == "before_tta")
                    )
                    selected_validity = ViewValidity(tuple(cropped_validity)).select(
                        selected_indices
                    )
                if accumulator is None:
                    mode_map = _resolve_ensemble_mode_map(
                        ensemble_mode, int(pred_processed.shape[1])
                    )
                    partial_channels = self._selected_partial_channels(
                        affinity_plan,
                        selected_indices,
                        num_raw=num_raw_channels,
                    )
                    accumulator = TTAEnsembleAccumulator(
                        pred_processed.shape,
                        dtype=acc_dtype,
                        device=pred_processed.device,
                        mode_map=mode_map,
                        partial_channels=list(partial_channels),
                        distributed_sharding=distributed_sharding,
                        max_views=len(augmentation_combinations),
                    )
                accumulator.add(pred_processed, selected_validity)

            if accumulator is None:
                raise RuntimeError("Patch-first local TTA generated no predictions.")

            if distributed_sharding:
                reduction_device = (
                    images.device
                    if images.is_cuda
                    else (
                        torch.device(f"cuda:{torch.cuda.current_device()}")
                        if torch.cuda.is_available()
                        else torch.device("cpu")
                    )
                )
                reduced = self._apply_distributed_accumulator_reduction(
                    accumulator,
                    ensemble_mode,
                    reduction_device,
                )

                _is_dist, rank, _world_size = self._distributed_context()
                if rank != 0:
                    self._last_skip_postprocess_on_rank = True
                    outputs.append(torch.empty(0, device=accumulation_device))
                    continue
                ensemble_result = reduced
            else:
                ensemble_result = accumulator.finalize()

            if activation_mode == "after_tta":
                if early_selection is not None:
                    ensemble_result = self._apply_selected_activations(
                        ensemble_result, early_selection[1]
                    )
                else:
                    ensemble_result = self.apply_preprocessing(ensemble_result)

            outputs.append(ensemble_result)

        if any(output.numel() == 0 for output in outputs):
            return torch.empty(0, device=accumulation_device)

        return self._apply_mask_to_result(
            torch.cat(outputs, dim=0),
            mask,
            mask_align_to_image,
        )

    def _validate_patch_first_local_supported(
        self,
        augmentation_combinations: list,
        *,
        image_size: tuple[int, ...],
        roi_size: tuple[int, ...],
    ) -> None:
        spatial_offset = 2
        for _flip_axes, rotation_plane, k_rotations in augmentation_combinations:
            if rotation_plane is None or k_rotations % 2 == 0:
                continue

            plane_axes = tuple(int(axis) - spatial_offset for axis in rotation_plane)
            image_dims = tuple(int(image_size[axis]) for axis in plane_axes)
            roi_dims = tuple(int(roi_size[axis]) for axis in plane_axes)
            if len(set(image_dims)) != 1 or len(set(roi_dims)) != 1:
                raise ValueError(
                    "Patch-first local TTA only supports odd 90-degree rotations when the "
                    "rotated axes have equal image and ROI sizes. "
                    f"Got rotation_plane={rotation_plane}, image_size={image_size}, "
                    f"roi_size={roi_size}. Use flip-only TTA, constrain rotations to equal-sized "
                    "axes such as square XY inputs, or disable "
                    "`inference.test_time_augmentation.patch_first_local`."
                )
