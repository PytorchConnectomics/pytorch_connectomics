"""
Test-time augmentation utilities for PyTorch Connectomics.

This module isolates activation/channel preprocessing and geometric ensembling
so it can be reused independent of the LightningModule implementation. Directional
affinities are displaced by their full configured offset (including r10), and
wrapped outer faces are validity-weighted rather than counted as affinity zero.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..config.hardware import empty_accelerator_cache
from ..config.schema.inference import normalize_autocast_dtype, normalize_tta_activation_mode
from ..data.processing.affinity import resolve_affinity_channel_groups_from_cfg
from ..models.memory_format import to_channels_last_3d_if_5d
from ..utils.channel_slices import resolve_channel_indices
from ..utils.model_outputs import (
    get_inference_channel_activations,
    get_inference_select_channel,
    resolve_output_channels,
    resolve_output_head,
    resolve_output_heads,
    select_output_tensor,
)
from ..utils.tta_combinations import (
    _resolve_ensemble_mode_map,
    _resolve_spatial_dims,
    _to_plain_list,
    resolve_tta_augmentation_combinations,
)
from .channel_pruning import pruned_output_conv_context, resolve_prunable_forward
from .tta_affinity import (
    AffinityTTAPlan,
    _plan_selected_view,
    build_affinity_tta_plan,
    invert_view,
    validate_affinity_output,
)
from .tta_distributed import TTADistributedMixin
from .tta_ensemble import TTAEnsembleAccumulator
from .tta_patch_first import TTAPatchFirstMixin
from .window import (
    EagerSlidingWindowEngine,
    is_2d_inference_mode,
    resolve_model_output_dtype,
)

logger = logging.getLogger(__name__)


class _RawChannelCountMismatchError(Exception):
    """Raised when actual model output channels differ from declared early-selection count."""

    def __init__(self, actual_channels: int) -> None:
        super().__init__(f"Actual raw channels {actual_channels} differed from early estimate")
        self.actual_channels = int(actual_channels)


def _float_outputs(outputs):
    if isinstance(outputs, dict):
        return {key: _float_outputs(value) for key, value in outputs.items()}
    return outputs.float() if isinstance(outputs, torch.Tensor) else outputs


def _compact_channel_indexer(indices: list[int]) -> slice | list[int]:
    if indices and indices == list(range(indices[0], indices[-1] + 1)):
        return slice(indices[0], indices[-1] + 1)
    return indices


class TTAPredictor(TTADistributedMixin, TTAPatchFirstMixin):
    """Encapsulates TTA preprocessing and flip ensemble logic."""

    def __init__(self, cfg, sliding_inferer, forward_fn):
        self.cfg = cfg
        self.sliding_inferer = sliding_inferer
        self.forward_fn = forward_fn
        self.channels_last_3d = getattr(getattr(cfg, "model", None), "channels_last_3d", False)
        window = getattr(getattr(cfg, "inference", None), "window", None)
        dtype = normalize_autocast_dtype(getattr(window, "autocast_dtype", None))
        self.autocast_dtype = getattr(torch, dtype) if dtype is not None else None
        self._orig_to_compact: dict[int, int] | None = None
        # Track activation types per channel for proper masking
        self.channel_activation_types = None
        self._requested_output_head_override: Optional[str] = None
        self._last_distributed_sharding_active = False
        self._last_skip_postprocess_on_rank = False
        self._parse_channel_activations()

    def _resolve_requested_output_head(
        self,
        *,
        purpose: str,
        allow_none: bool = True,
    ) -> Optional[str]:
        return resolve_output_head(
            self.cfg,
            requested_head=self._requested_output_head_override,
            purpose=purpose,
            allow_none=allow_none,
        )

    def _merged_head_window(self) -> Optional[tuple[int, int, int]]:
        """Channel window of the current head within the merged output, or None.

        Merged-head inference (e.g. ``inference.model.head: "aff,sdt"``) predicts
        each head separately and concatenates the results. ``channel_activations``
        is written against the *merged* tensor (absolute indices, e.g. ``0:6`` for
        aff, ``6:7`` for sdt), but each head is activated on its own tensor. When
        the current request is a single head that belongs to a configured head
        output, return ``(offset, head_channels, merged_total)`` so callers can
        resolve activation specs in the merged space and remap to this head's
        local channels. Returns None for single-tensor models (no heads), where
        activations resolve directly against the tensor's own channel count.
        """
        head = self._requested_output_head_override
        if not isinstance(head, str) or "," in head:
            return None
        configured = resolve_output_heads(self.cfg, purpose="channel activation scoping")
        if not configured or head not in configured:
            return None
        idx = configured.index(head)
        merged_total = resolve_output_channels(
            self.cfg,
            requested_head=",".join(configured),
            purpose="channel activation scoping",
            allow_ambiguous=False,
        )
        head_channels = resolve_output_channels(
            self.cfg,
            requested_head=head,
            purpose="channel activation scoping",
            allow_ambiguous=False,
        )
        if merged_total is None or head_channels is None:
            return None
        offset = 0
        if idx > 0:
            offset = (
                resolve_output_channels(
                    self.cfg,
                    requested_head=",".join(configured[:idx]),
                    purpose="channel activation scoping",
                    allow_ambiguous=False,
                )
                or 0
            )
        return offset, int(head_channels), int(merged_total)

    def _resolve_channel_activation_specs(
        self,
        num_channels: int,
    ) -> list[tuple[list[int], Any]]:
        """Resolve configured channel activation specs to explicit channel indices.

        For merged-head inference the specs are resolved in the merged channel
        space and remapped to the current head's local channels (entries outside
        this head's window are dropped); otherwise they resolve directly against
        ``num_channels``.
        """
        channel_activations = get_inference_channel_activations(self.cfg)
        if not channel_activations:
            return []

        window = self._merged_head_window()

        resolved_specs: list[tuple[list[int], Any]] = []
        used_channels: set[int] = set()
        for idx, entry in enumerate(channel_activations):
            if not isinstance(entry, dict):
                raise ValueError(
                    "inference.model.channel_activations entries must be mappings with keys "
                    f"'channels' and 'activation', got {type(entry).__name__}."
                )
            if "channels" not in entry or "activation" not in entry:
                raise ValueError(
                    f"inference.model.channel_activations[{idx}] must define both "
                    "'channels' and 'activation'."
                )

            if window is not None:
                offset, head_channels, merged_total = window
                abs_channels = resolve_channel_indices(
                    entry["channels"],
                    num_channels=merged_total,
                    context=f"inference.model.channel_activations[{idx}].channels",
                )
                channels = [
                    ch - offset for ch in abs_channels if offset <= ch < offset + head_channels
                ]
                if not channels:
                    # Entry targets a different head in the merged output.
                    continue
            else:
                channels = resolve_channel_indices(
                    entry["channels"],
                    num_channels=num_channels,
                    context=f"inference.model.channel_activations[{idx}].channels",
                )
            overlap = used_channels.intersection(channels)
            if overlap:
                overlap_str = ", ".join(str(ch) for ch in sorted(overlap))
                raise ValueError(
                    "inference.model.channel_activations"
                    f"[{idx}] overlaps already assigned channels: {overlap_str}."
                )
            used_channels.update(channels)
            resolved_specs.append((channels, entry["activation"]))

        return resolved_specs

    def _parse_channel_activations(self):
        """Parse channel_activations config to determine activation type per channel."""
        if not hasattr(self.cfg, "inference"):
            return

        channel_activations = get_inference_channel_activations(self.cfg)

        if channel_activations:
            channel_count_hint = resolve_output_channels(
                self.cfg,
                requested_head=self._requested_output_head_override,
                purpose="TTA channel activation parsing",
                allow_ambiguous=True,
            )
            if channel_count_hint is None:
                channel_count_hint = int(
                    getattr(getattr(self.cfg, "model", None), "out_channels", 0)
                )
            if channel_count_hint <= 0:
                self.channel_activation_types = None
                return

            activation_types: list[Optional[str]] = [None] * channel_count_hint
            for channels, act in self._resolve_channel_activation_specs(channel_count_hint):
                for channel_idx in channels:
                    activation_types[channel_idx] = act
            self.channel_activation_types = (
                activation_types if any(act is not None for act in activation_types) else None
            )

    def _get_tta_cfg(self):
        if not hasattr(self.cfg, "inference") or not hasattr(
            self.cfg.inference, "test_time_augmentation"
        ):
            return None
        return self.cfg.inference.test_time_augmentation

    def _get_activation_mode(self) -> str:
        tta_cfg = self._get_tta_cfg()
        mode = getattr(tta_cfg, "activation_mode", "before_tta") if tta_cfg is not None else None
        return normalize_tta_activation_mode(mode)

    def apply_preprocessing(
        self,
        tensor: torch.Tensor,
        *,
        apply_activations: bool = True,
    ) -> torch.Tensor:
        """
        Apply activation and channel selection before or after TTA ensemble.

        Supports per-channel activations via channel_activations config:
        Format: [{channels: ':', activation: 'sigmoid'}, ...]

        MEMORY OPTIMIZATION: Activations are applied in-place to avoid creating
        intermediate tensors that would double/triple GPU memory usage.
        """
        if not hasattr(self.cfg, "inference"):
            return tensor

        channel_activations = (
            get_inference_channel_activations(self.cfg) if apply_activations else None
        )

        if channel_activations:
            activation_types: list[Optional[str]] = [None] * int(tensor.shape[1])
            for channels, act in self._resolve_channel_activation_specs(int(tensor.shape[1])):
                for channel_idx in channels:
                    activation_types[channel_idx] = act

                channel_list = list(channels)
                channel_indexer: slice | list[int]
                if channel_list == list(range(channel_list[0], channel_list[-1] + 1)):
                    channel_indexer = slice(channel_list[0], channel_list[-1] + 1)
                else:
                    channel_indexer = channel_list
                channel_view = tensor[:, channel_indexer, ...]
                if act == "sigmoid":
                    if isinstance(channel_indexer, slice):
                        channel_view.sigmoid_()
                    else:
                        tensor[:, channel_list, ...] = torch.sigmoid(channel_view)
                elif isinstance(act, str) and (
                    act == "scale_sigmoid" or act.startswith("scale_sigmoid:")
                ):
                    # `scale_sigmoid` defaults to BANIS' temperature 0.2.
                    # Override via `scale_sigmoid:<float>` (e.g. `scale_sigmoid:0.5`).
                    scale = 0.2
                    if ":" in act:
                        try:
                            scale = float(act.split(":", 1)[1])
                        except ValueError as exc:
                            raise ValueError(
                                f"Invalid scale_sigmoid scale in '{act}'. "
                                "Expected 'scale_sigmoid:<float>'."
                            ) from exc
                    if isinstance(channel_indexer, slice):
                        channel_view.mul_(scale).sigmoid_()
                    else:
                        tensor[:, channel_list, ...] = torch.sigmoid(scale * channel_view)
                elif act == "tanh":
                    if isinstance(channel_indexer, slice):
                        channel_view.tanh_()
                    else:
                        tensor[:, channel_list, ...] = torch.tanh(channel_view)
                elif act == "softmax":
                    if len(channel_list) > 1:
                        tensor[:, channel_list, ...] = torch.softmax(channel_view, dim=1)
                    else:
                        logger.warning(
                            f"Softmax activation for single channel "
                            f"({channel_list[0]}) is not meaningful. Skipping."
                        )
                elif act is None or (isinstance(act, str) and act.lower() == "none"):
                    pass
                else:
                    raise ValueError(
                        f"Unknown activation '{act}' for channels {channel_list}. "
                        f"Supported: 'sigmoid', 'scale_sigmoid' (or 'scale_sigmoid:<float>'), "
                        f"'softmax', 'tanh', None"
                    )
            self.channel_activation_types = (
                activation_types if any(act is not None for act in activation_types) else None
            )
        else:
            self.channel_activation_types = None

        selection_indices = self._select_channel_indices(int(tensor.shape[1]))
        if selection_indices is not None:
            if selection_indices != list(range(int(tensor.shape[1]))):
                tensor = tensor[:, selection_indices, ...]
            if self.channel_activation_types is not None:
                self.channel_activation_types = [
                    self.channel_activation_types[idx] for idx in selection_indices
                ]

        output_dtype = resolve_model_output_dtype(self.cfg)
        if tensor.dtype != output_dtype:
            tensor = tensor.to(dtype=output_dtype)
        return tensor

    def _select_channel_indices(self, num_channels: int) -> Optional[list[int]]:
        """Resolve the canonical inference channel selector once for all TTA metadata."""
        select_channel = get_inference_select_channel(self.cfg)
        if select_channel is None:
            return None
        return resolve_channel_indices(
            select_channel,
            num_channels=int(num_channels),
            context="inference.model.select_channel",
        )

    def _resolve_early_channel_selection(
        self, num_raw: int
    ) -> Optional[tuple[list[int], list[Optional[str]]]]:
        """Return ``(selected_indices, selected_activations)`` when early slicing is exact.

        Early slicing selects only the needed raw channels inside each sliding window
        before full-volume accumulation, TTA inversion, and activation. It is exact
        whenever ``select_channel`` picks a strict duplicate-free subset and no
        cross-channel activation (``softmax``) is configured.
        """
        if not hasattr(self.cfg, "inference"):
            return None
        selected = self._select_channel_indices(int(num_raw))
        if selected is None or len(selected) >= int(num_raw) or len(set(selected)) != len(selected):
            return None

        act_per_ch: list[Optional[str]] = [None] * int(num_raw)
        if get_inference_channel_activations(self.cfg):
            for channels, act in self._resolve_channel_activation_specs(int(num_raw)):
                if act == "softmax":
                    return None
                for ch in channels:
                    act_per_ch[ch] = act
        return selected, [act_per_ch[ch] for ch in selected]

    def _apply_selected_activations(
        self,
        tensor: torch.Tensor,
        selected_acts: list[Optional[str]],
        *,
        apply_activations: bool = True,
    ) -> torch.Tensor:
        """Apply elementwise activations in-place to an already channel-selected tensor."""
        if not apply_activations:
            self.channel_activation_types = None
            output_dtype = resolve_model_output_dtype(self.cfg)
            if tensor.dtype != output_dtype:
                tensor = tensor.to(dtype=output_dtype)
            return tensor
        num_ch = int(tensor.shape[1])
        idx = 0
        while idx < num_ch:
            act = selected_acts[idx]
            end = idx + 1
            while end < num_ch and selected_acts[end] == act:
                end += 1
            channel_view = tensor[:, slice(idx, end), ...]
            if act == "sigmoid":
                channel_view.sigmoid_()
            elif isinstance(act, str) and (
                act == "scale_sigmoid" or act.startswith("scale_sigmoid:")
            ):
                scale = 0.2
                if ":" in act:
                    try:
                        scale = float(act.split(":", 1)[1])
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid scale_sigmoid scale in '{act}'. "
                            "Expected 'scale_sigmoid:<float>'."
                        ) from exc
                channel_view.mul_(scale).sigmoid_()
            elif act == "tanh":
                channel_view.tanh_()
            elif act is None or (isinstance(act, str) and act.lower() == "none"):
                pass
            else:
                raise ValueError(
                    f"Unknown activation '{act}' for channels {list(range(idx, end))}. "
                    f"Supported: 'sigmoid', 'scale_sigmoid' (or 'scale_sigmoid:<float>'), "
                    f"'softmax', 'tanh', None"
                )
            idx = end

        self.channel_activation_types = (
            list(selected_acts) if any(act is not None for act in selected_acts) else None
        )
        output_dtype = resolve_model_output_dtype(self.cfg)
        if tensor.dtype != output_dtype:
            tensor = tensor.to(dtype=output_dtype)
        return tensor

    def _pruning_sources(self, ndim: int) -> list[int] | None:
        policy = getattr(getattr(self.cfg, "inference", None), "model", None)
        if not getattr(policy, "prune_output_channels", False):
            return None
        if self._resolve_requested_output_head(purpose="output channel pruning") is not None:
            return None
        target = resolve_prunable_forward(self.forward_fn)
        if target is None:
            return None
        num_raw = self._resolve_early_num_raw(None)
        if num_raw is None or target.conv.out_channels != num_raw:
            return None
        early = self._resolve_early_channel_selection(num_raw)
        if early is None or any(
            act not in (None, "none", "sigmoid", "tanh")
            for _, act in self._resolve_channel_activation_specs(num_raw)
        ):
            return None

        selected, _ = early
        sources = set(selected)
        tta = self._get_tta_cfg()
        if tta is not None and getattr(tta, "enabled", True):
            combinations = self._build_augmentation_combinations(tta, ndim)
            plan, lazy = self._prepare_affinity_plan(combinations)
            if lazy:
                return None
            if plan is not None:
                if plan.num_channels != num_raw:
                    return None
                sources.clear()
                for view in plan.views:
                    selection = _plan_selected_view(view, selected, num_raw)
                    if selection is None:
                        return None
                    sources.update(selection[0])
        return sorted(sources) if 0 < len(sources) < num_raw else None

    @contextmanager
    def _pruned_prediction(self, ndim: int):
        sources = self._pruning_sources(ndim)
        if sources is None:
            yield
            return
        original = self.forward_fn
        with pruned_output_conv_context(original, sources) as active:
            try:
                self._orig_to_compact = {source: i for i, source in enumerate(sources)}
                self.forward_fn = active
                yield
            finally:
                self.forward_fn = original
                self._orig_to_compact = None

    def _try_single_view_early_selection(
        self,
        images: torch.Tensor,
        *,
        affinity_plan: Optional[AffinityTTAPlan],
        apply_activations: bool = True,
    ) -> Optional[torch.Tensor]:
        """Run single-view sliding inference with validated early channel selection."""
        num_raw = self._resolve_early_num_raw(affinity_plan)
        if num_raw is None:
            return None
        early = self._resolve_early_channel_selection(num_raw)
        if early is None:
            return None
        selected_indices, selected_acts = early
        try:
            pred = self._run_network(
                images,
                channel_indexer=_compact_channel_indexer(selected_indices),
                expected_affinity_plan=affinity_plan,
                expected_num_raw=num_raw,
            )
            return self._apply_selected_activations(
                pred, selected_acts, apply_activations=apply_activations
            )
        except _RawChannelCountMismatchError as exc:
            actual_num_raw = exc.actual_channels
            early = self._resolve_early_channel_selection(actual_num_raw)
            if early is None:
                return None
            selected_indices, selected_acts = early
            pred = self._run_network(
                images,
                channel_indexer=_compact_channel_indexer(selected_indices),
                expected_affinity_plan=affinity_plan,
                expected_num_raw=actual_num_raw,
            )
            return self._apply_selected_activations(
                pred, selected_acts, apply_activations=apply_activations
            )

    def _run_network(
        self,
        images: torch.Tensor,
        *,
        channel_indexer: slice | list[int] | None = None,
        expected_affinity_plan: Optional[AffinityTTAPlan] = None,
        expected_num_raw: Optional[int] = None,
        _workspace: Optional[dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Run network with optional sliding window."""
        with torch.inference_mode():
            if channel_indexer is not None:
                compact = self._orig_to_compact
                if compact is not None:
                    # The per-view inversion plan indexes the selected sources, in this order.
                    assert expected_num_raw is not None
                    indices = (
                        range(expected_num_raw)[channel_indexer]
                        if isinstance(channel_indexer, slice)
                        else channel_indexer
                    )
                    channel_indexer = _compact_channel_indexer([compact[i] for i in indices])
                    expected_num_raw = len(compact)
                    if expected_affinity_plan is not None:
                        expected_affinity_plan = replace(
                            expected_affinity_plan, num_channels=len(compact)
                        )
                validated = False

                def _window_fn(inputs: torch.Tensor) -> torch.Tensor:
                    nonlocal validated
                    raw = self._sliding_window_predict(inputs)
                    if expected_num_raw is not None and int(raw.shape[1]) != expected_num_raw:
                        if validated:
                            raise RuntimeError(
                                f"Inconsistent runtime model output channels across windows: "
                                f"expected {expected_num_raw}, got {int(raw.shape[1])}."
                            )
                        raise _RawChannelCountMismatchError(int(raw.shape[1]))
                    if not validated:
                        validate_affinity_output(expected_affinity_plan, raw)
                        validated = True
                    return raw[:, channel_indexer, ...]

                predict_fn = _window_fn
            else:
                predict_fn = self._sliding_window_predict

            if self.sliding_inferer is not None:
                if _workspace is not None and isinstance(
                    self.sliding_inferer, EagerSlidingWindowEngine
                ):
                    return self.sliding_inferer(
                        inputs=images, network=predict_fn, _workspace=_workspace
                    )
                return self.sliding_inferer(inputs=images, network=predict_fn)
            keep_input_on_cpu = bool(
                getattr(
                    getattr(getattr(self.cfg, "inference", None), "window", None),
                    "keep_input_on_cpu",
                    False,
                )
            )
            if keep_input_on_cpu and images.device.type == "cpu":
                raise RuntimeError(
                    "inference.window.keep_input_on_cpu=True requires sliding-window "
                    "inference to be enabled (set inference.window.window_size "
                    "or model output size)."
                )
            return predict_fn(images)

    def _run_direct_network(self, images: torch.Tensor) -> torch.Tensor:
        """Run the network directly on a tensor batch without whole-volume sliding."""
        with torch.inference_mode():
            return self._sliding_window_predict(images)

    def _sliding_window_predict(self, inputs: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            inputs = to_channels_last_3d_if_5d(inputs, self.channels_last_3d)
            if self.autocast_dtype is None:
                outputs = self.forward_fn(inputs)
            else:
                with torch.amp.autocast(device_type=inputs.device.type, dtype=self.autocast_dtype):
                    outputs = self.forward_fn(inputs)
                outputs = _float_outputs(outputs)
            requested_head = self._resolve_requested_output_head(
                purpose="inference output selection",
                allow_none=True,
            )
            primary_head = getattr(getattr(self.cfg, "model", None), "primary_head", None)
            selected_output, _ = select_output_tensor(
                outputs,
                requested_head=requested_head,
                primary_head=primary_head,
                purpose="inference output selection",
            )
            return selected_output

    def _validate_and_prepare_mask(
        self,
        mask: torch.Tensor,
        prediction: torch.Tensor,
        align_to_image: bool = False,
    ) -> torch.Tensor:
        """Validate mask shape against prediction and return a binarized mask tensor."""
        if mask is None:
            raise ValueError("Mask is None while mask application is enabled.")

        mask = self._coerce_mask_to_tensor(mask)

        if mask.device != prediction.device:
            mask = mask.to(device=prediction.device, non_blocking=True)

        # Normalize dimensions to match prediction tensor rank.
        if mask.ndim == prediction.ndim - 1:
            mask = mask.unsqueeze(1)
        elif mask.ndim == prediction.ndim - 2:
            mask = mask.unsqueeze(0).unsqueeze(0)

        # Handle 2D inference case where prediction is 4D and mask may still be 5D.
        if prediction.ndim == 4 and mask.ndim == 5 and mask.shape[2] == 1:
            mask = mask.squeeze(2)

        if mask.ndim != prediction.ndim:
            raise ValueError(
                f"Mask rank {mask.ndim} does not match prediction rank {prediction.ndim}. "
                f"mask.shape={tuple(mask.shape)}, prediction.shape={tuple(prediction.shape)}"
            )

        # Batch handling: allow singleton mask batch to broadcast.
        if mask.shape[0] != prediction.shape[0]:
            if mask.shape[0] == 1:
                expand_shape = (prediction.shape[0],) + tuple(mask.shape[1:])
                mask = mask.expand(expand_shape)
            else:
                raise ValueError(
                    f"Mask batch {mask.shape[0]} does not match prediction batch "
                    f"{prediction.shape[0]}."
                )

        # Channel handling: allow single-channel mask or per-channel mask.
        if mask.shape[1] not in (1, prediction.shape[1]):
            raise ValueError(
                f"Mask channels {mask.shape[1]} incompatible with prediction channels "
                f"{prediction.shape[1]}. Expected C=1 or C={prediction.shape[1]}."
            )

        # Spatial handling is strict: mismatched shapes indicate a data/config bug.
        if mask.shape[2:] != prediction.shape[2:]:
            if align_to_image:
                deltas = [t - s for s, t in zip(mask.shape[2:], prediction.shape[2:])]
                for spatial_idx, delta in enumerate(deltas):
                    dim = 2 + spatial_idx
                    if delta == 0:
                        continue
                    if delta < 0:
                        target = prediction.shape[dim]
                        start = (-delta) // 2
                        end = start + target
                        slices = [slice(None)] * mask.ndim
                        slices[dim] = slice(start, end)
                        mask = mask[tuple(slices)]
                    else:
                        pad_before = delta // 2
                        pad_after = delta - pad_before
                        spatial_dims = mask.ndim - 2
                        pad_pairs = [(0, 0)] * spatial_dims
                        pad_pairs[spatial_idx] = (pad_before, pad_after)
                        pad = []
                        for before, after in reversed(pad_pairs):
                            pad.extend([before, after])
                        mask = F.pad(mask, tuple(pad), mode="constant", value=0)
            else:
                raise ValueError(
                    "Mask spatial shape must exactly match prediction spatial shape. "
                    f"Got mask.shape={tuple(mask.shape)} and "
                    f"prediction.shape={tuple(prediction.shape)}. "
                    "Fix test/tune mask preprocessing so they produce identical "
                    "spatial dimensions."
                )

        return (mask > 0).to(dtype=prediction.dtype)

    def _coerce_mask_to_tensor(self, mask: Any) -> torch.Tensor:
        """Convert nested mask containers from dataloader collation into a tensor."""
        while isinstance(mask, (list, tuple)) and len(mask) == 1:
            mask = mask[0]

        if isinstance(mask, np.ndarray):
            return torch.from_numpy(mask)
        if torch.is_tensor(mask):
            return mask

        if isinstance(mask, (list, tuple)):
            converted = [self._coerce_mask_to_tensor(item) for item in mask]
            if not converted:
                raise ValueError("Mask list is empty after collation.")
            try:
                return torch.stack(converted)
            except RuntimeError as err:
                if len(converted) == 1:
                    return converted[0]
                shapes = [tuple(t.shape) for t in converted]
                raise ValueError(
                    f"Mask list contains tensors with incompatible shapes for stacking: {shapes}"
                ) from err

        raise TypeError(f"Unsupported mask type: {type(mask).__name__}")

    # ------------------------------------------------------------------
    # predict() decomposed into focused helpers
    # ------------------------------------------------------------------

    def _normalize_input(self, images: torch.Tensor) -> torch.Tensor:
        """Validate and expand input to 5D (B, C, D, H, W) or squeeze for 2D."""
        if images.ndim == 3:
            images = images.unsqueeze(0).unsqueeze(0)
            logger.warning(
                f"Input shape {images.shape} (D, H, W) automatically expanded to (1, 1, D, H, W)"
            )
        elif images.ndim == 4:
            images = images.unsqueeze(1)
            logger.warning("Input shape (B, D, H, W) automatically expanded to (B, 1, D, H, W)")
        elif images.ndim != 5:
            raise ValueError(
                f"TTA requires 3D, 4D, or 5D input tensor. Got {images.ndim}D "
                f"tensor with shape {images.shape}. Expected shapes: (D, H, W), "
                f"(B, D, H, W), or (B, C, D, H, W)"
            )

        if is_2d_inference_mode(self.cfg) and images.size(2) == 1:
            images = images.squeeze(2)

        return images

    def _build_augmentation_combinations(
        self, tta_cfg, ndim: int
    ) -> list[tuple[list, Optional[tuple], int]]:
        """Parse TTA config and build list of (flip_axes, rotation_plane, k_rotations).

        All axes use 0-indexed spatial convention matching training augmentation:
        0=z (depth), 1=y (height), 2=x (width).  Internally converted to tensor
        dimensions by adding ``spatial_offset`` (2 for B,C prefix).
        """
        spatial_dims = _resolve_spatial_dims(ndim)
        spatial_offset = 2  # Offset for batch and channel dimensions
        augmentation_combinations = []
        for flip_axes, rotation_plane, k_rotations in resolve_tta_augmentation_combinations(
            tta_cfg,
            spatial_dims=spatial_dims,
        ):
            full_axes = None
            if rotation_plane is not None:
                full_axes = tuple(axis + spatial_offset for axis in rotation_plane)
            augmentation_combinations.append((flip_axes, full_axes, k_rotations))

        return augmentation_combinations

    @staticmethod
    def _spatial_augmentation_combinations(augmentation_combinations: list) -> list:
        spatial = []
        for flip_axes, rotation_plane, k_rotations in augmentation_combinations:
            spatial_plane = (
                None
                if rotation_plane is None
                else (int(rotation_plane[0]) - 2, int(rotation_plane[1]) - 2)
            )
            spatial.append((flip_axes, spatial_plane, k_rotations))
        return spatial

    def _prepare_affinity_plan(
        self,
        augmentation_combinations: list,
        *,
        num_raw: Optional[int] = None,
    ) -> tuple[Optional[AffinityTTAPlan], bool]:
        """Build declared affinity metadata, or mark it for first-output finalization."""
        if not resolve_affinity_channel_groups_from_cfg(self.cfg):
            return None, False
        requested_head = self._resolve_requested_output_head(
            purpose="affinity TTA output mapping",
            allow_none=True,
        )
        if num_raw is None:
            num_raw = resolve_output_channels(
                self.cfg,
                requested_head=requested_head,
                purpose="affinity TTA output mapping",
                allow_ambiguous=True,
            )
        if num_raw is None:
            return None, True
        plan = build_affinity_tta_plan(
            self.cfg,
            augmentation_combinations=self._spatial_augmentation_combinations(
                augmentation_combinations
            ),
            num_raw=int(num_raw),
            requested_head=requested_head,
        )
        return plan, False

    @staticmethod
    def _selected_partial_channels(
        plan: Optional[AffinityTTAPlan],
        selected_indices: Optional[list[int]],
        *,
        num_raw: int,
    ) -> frozenset[int]:
        if plan is None or not plan.partial_channels:
            return frozenset()
        raw_channels = selected_indices or list(range(int(num_raw)))
        return frozenset(
            output_channel
            for output_channel, raw_channel in enumerate(raw_channels)
            if raw_channel in plan.partial_channels
        )

    @staticmethod
    def _to_plain_list(config_value) -> list:
        """Convert OmegaConf ListConfig (or plain list) to nested plain Python lists."""
        return _to_plain_list(config_value)

    def _resolve_early_num_raw(self, affinity_plan: Optional[AffinityTTAPlan]) -> Optional[int]:
        if affinity_plan is not None:
            return int(affinity_plan.num_channels)
        requested_head = self._resolve_requested_output_head(
            purpose="early inference channel selection",
            allow_none=True,
        )
        resolved = resolve_output_channels(
            self.cfg,
            requested_head=requested_head,
            purpose="early inference channel selection",
            allow_ambiguous=True,
        )
        return int(resolved) if resolved is not None else None

    def _run_ensemble(
        self,
        images: torch.Tensor,
        augmentation_combinations: list,
        ensemble_mode: Any,
        empty_cache_interval: int,
        distributed_sharding: bool,
        network_fn,
        *,
        activation_mode: str = "before_tta",
    ) -> tuple[TTAEnsembleAccumulator, Optional[list[Optional[str]]]]:
        """Run TTA ensemble loop over augmentation combinations."""
        local_indices = self._resolve_local_augmentation_indices(
            augmentation_combinations,
            distributed_sharding=distributed_sharding,
        )
        affinity_plan, lazy_affinity_plan = self._prepare_affinity_plan(augmentation_combinations)
        accumulator: Optional[TTAEnsembleAccumulator] = None
        can_use_sw_fast_path = network_fn == self._run_network and (
            self.sliding_inferer is not None or self._orig_to_compact is not None
        )
        sw_workspace: Optional[dict[str, Any]] = {} if can_use_sw_fast_path else None
        early_selection: Optional[tuple[list[int], list[Optional[str]]]] = None
        early_num_raw: Optional[int] = None
        post_selected_acts: Optional[list[Optional[str]]] = None
        acc_dtype = (
            torch.float32
            if activation_mode == "after_tta"
            else resolve_model_output_dtype(self.cfg)
        )
        if can_use_sw_fast_path and not lazy_affinity_plan:
            early_num_raw = self._resolve_early_num_raw(affinity_plan)
            if early_num_raw is not None:
                early_selection = self._resolve_early_channel_selection(early_num_raw)

        for view_index in local_indices:
            flip_axes, rotation_plane, k_rotations = augmentation_combinations[view_index]
            x_aug = images

            if flip_axes:
                flip_dims = [
                    a + 2 for a in (flip_axes if isinstance(flip_axes, list) else [flip_axes])
                ]
                x_aug = torch.flip(x_aug, dims=flip_dims)

            if rotation_plane is not None and k_rotations > 0:
                x_aug = torch.rot90(x_aug, k=k_rotations, dims=rotation_plane)

            spatial_plane = (
                None
                if rotation_plane is None
                else (int(rotation_plane[0]) - 2, int(rotation_plane[1]) - 2)
            )
            view_plan = None if affinity_plan is None else affinity_plan.views[view_index]
            selected_plan = (
                _plan_selected_view(view_plan, early_selection[0], early_num_raw)
                if (early_selection is not None and early_num_raw is not None)
                else None
            )

            selected_indices: list[int] | None
            used_early_path = False
            if (
                selected_plan is not None
                and early_selection is not None
                and early_num_raw is not None
            ):
                selected_indices, selected_acts = early_selection
                needed_src, compact_view_plan = selected_plan
                try:
                    pred = self._run_network(
                        x_aug,
                        channel_indexer=_compact_channel_indexer(needed_src),
                        expected_affinity_plan=affinity_plan,
                        expected_num_raw=early_num_raw,
                        _workspace=sw_workspace,
                    )
                    pred, selected_validity = invert_view(
                        pred,
                        flip_axes=flip_axes,
                        rotation_plane_spatial=spatial_plane,
                        k=k_rotations,
                        view_plan=compact_view_plan,
                        tta_plan=None,
                    )
                    if activation_mode == "after_tta":
                        pred_processed = pred.float()
                        post_selected_acts = selected_acts
                    else:
                        pred_processed = self._apply_selected_activations(
                            pred,
                            selected_acts,
                            apply_activations=(activation_mode == "before_tta"),
                        )
                    num_raw_for_partial = early_num_raw
                    used_early_path = True
                except _RawChannelCountMismatchError as exc:
                    early_num_raw = exc.actual_channels
                    early_selection = self._resolve_early_channel_selection(early_num_raw)
                    selected_plan = (
                        _plan_selected_view(view_plan, early_selection[0], early_num_raw)
                        if early_selection is not None
                        else None
                    )
                    if selected_plan is not None and early_selection is not None:
                        selected_indices, selected_acts = early_selection
                        needed_src, compact_view_plan = selected_plan
                        pred = self._run_network(
                            x_aug,
                            channel_indexer=_compact_channel_indexer(needed_src),
                            expected_affinity_plan=affinity_plan,
                            expected_num_raw=early_num_raw,
                            _workspace=sw_workspace,
                        )
                        pred, selected_validity = invert_view(
                            pred,
                            flip_axes=flip_axes,
                            rotation_plane_spatial=spatial_plane,
                            k=k_rotations,
                            view_plan=compact_view_plan,
                            tta_plan=None,
                        )
                        if activation_mode == "after_tta":
                            pred_processed = pred.float()
                            post_selected_acts = selected_acts
                        else:
                            pred_processed = self._apply_selected_activations(
                                pred,
                                selected_acts,
                                apply_activations=(activation_mode == "before_tta"),
                            )
                        num_raw_for_partial = early_num_raw
                        used_early_path = True

            if not used_early_path:
                if can_use_sw_fast_path:
                    pred = self._run_network(x_aug, _workspace=sw_workspace)
                else:
                    pred = network_fn(x_aug)
                if lazy_affinity_plan:
                    affinity_plan, lazy_affinity_plan = self._prepare_affinity_plan(
                        augmentation_combinations,
                        num_raw=int(pred.shape[1]),
                    )
                    view_plan = None if affinity_plan is None else affinity_plan.views[view_index]
                    if can_use_sw_fast_path and early_selection is None:
                        early_num_raw = int(pred.shape[1])
                        early_selection = self._resolve_early_channel_selection(early_num_raw)

                pred, validity = invert_view(
                    pred,
                    flip_axes=flip_axes,
                    rotation_plane_spatial=spatial_plane,
                    k=k_rotations,
                    view_plan=view_plan,
                    tta_plan=affinity_plan,
                )
                num_raw_for_partial = int(pred.shape[1])
                if activation_mode == "after_tta":
                    selected_indices = None
                    pred_processed = pred.float()
                    selected_validity = validity
                    post_selected_acts = None
                else:
                    selected_indices = self._select_channel_indices(num_raw_for_partial)
                    pred_processed = self.apply_preprocessing(
                        pred, apply_activations=(activation_mode == "before_tta")
                    )
                    selected_validity = validity.select(selected_indices)

            if accumulator is None:
                mode_map = _resolve_ensemble_mode_map(ensemble_mode, int(pred_processed.shape[1]))
                partial_channels = self._selected_partial_channels(
                    affinity_plan,
                    selected_indices,
                    num_raw=num_raw_for_partial,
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

            if empty_cache_interval > 0 and accumulator.num_predictions % empty_cache_interval == 0:
                empty_accelerator_cache()

        if accumulator is None:
            raise RuntimeError("TTA generated no predictions.")
        return accumulator, post_selected_acts

    def _predict_prepared_tensor(
        self,
        images: torch.Tensor,
        mask: Optional[torch.Tensor],
        mask_align_to_image: bool,
        *,
        use_sliding: bool,
    ) -> torch.Tensor:
        tta_cfg = self._get_tta_cfg()
        tta_enabled = tta_cfg is not None and getattr(tta_cfg, "enabled", True)
        activation_mode = self._get_activation_mode()
        apply_single_activations = activation_mode != "none"
        network_fn = self._run_network if use_sliding else self._run_direct_network

        if not tta_enabled:
            if use_sliding and (
                self.sliding_inferer is not None or self._orig_to_compact is not None
            ):
                early_result = self._try_single_view_early_selection(
                    images,
                    affinity_plan=None,
                    apply_activations=apply_single_activations,
                )
                if early_result is not None:
                    return self._apply_mask_to_result(early_result, mask, mask_align_to_image)
            pred = network_fn(images)
            ensemble_result = self.apply_preprocessing(
                pred, apply_activations=apply_single_activations
            )
            return self._apply_mask_to_result(ensemble_result, mask, mask_align_to_image)

        augmentation_combinations = self._build_augmentation_combinations(tta_cfg, images.dim())

        if len(augmentation_combinations) == 1 and augmentation_combinations[0] == ([], None, 0):
            affinity_plan, lazy_affinity_plan = self._prepare_affinity_plan(
                augmentation_combinations
            )
            if (
                use_sliding
                and (self.sliding_inferer is not None or self._orig_to_compact is not None)
                and not lazy_affinity_plan
            ):
                early_result = self._try_single_view_early_selection(
                    images,
                    affinity_plan=affinity_plan,
                    apply_activations=apply_single_activations,
                )
                if early_result is not None:
                    return self._apply_mask_to_result(early_result, mask, mask_align_to_image)
            pred = network_fn(images)
            if lazy_affinity_plan:
                affinity_plan, _lazy = self._prepare_affinity_plan(
                    augmentation_combinations,
                    num_raw=int(pred.shape[1]),
                )
            validate_affinity_output(affinity_plan, pred)
            ensemble_result = self.apply_preprocessing(
                pred, apply_activations=apply_single_activations
            )
            return self._apply_mask_to_result(ensemble_result, mask, mask_align_to_image)

        ensemble_mode = getattr(tta_cfg, "ensemble_mode", "mean")
        empty_cache_interval = int(getattr(tta_cfg, "empty_cache_interval", 4))
        distributed_sharding = self.is_distributed_sharding_enabled()
        self._last_distributed_sharding_active = distributed_sharding

        accumulator, post_selected_acts = self._run_ensemble(
            images,
            augmentation_combinations,
            ensemble_mode,
            empty_cache_interval,
            distributed_sharding,
            network_fn,
            activation_mode=activation_mode,
        )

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
                return torch.empty(0, device=images.device if images.is_cuda else "cpu")
            ensemble_result = reduced
        else:
            ensemble_result = accumulator.finalize()

        if activation_mode == "after_tta":
            if post_selected_acts is not None:
                ensemble_result = self._apply_selected_activations(
                    ensemble_result, post_selected_acts
                )
            else:
                ensemble_result = self.apply_preprocessing(ensemble_result)

        return self._apply_mask_to_result(ensemble_result, mask, mask_align_to_image)

    def _apply_mask_to_result(
        self,
        ensemble_result: torch.Tensor,
        mask: Optional[torch.Tensor],
        mask_align_to_image: bool,
    ) -> torch.Tensor:
        """Apply activation-aware masking to ensemble result."""
        apply_mask = (
            getattr(self.cfg.inference.test_time_augmentation, "apply_mask", True)
            if hasattr(self.cfg, "inference")
            and hasattr(self.cfg.inference, "test_time_augmentation")
            else True
        )
        if not apply_mask or mask is None:
            return ensemble_result

        try:
            mask = self._validate_and_prepare_mask(
                mask,
                ensemble_result,
                align_to_image=mask_align_to_image,
            )
        except TypeError as exc:
            logger.warning(
                "Skipping mask application because the provided mask payload "
                "is not a tensor-like volume: %s",
                exc,
            )
            return ensemble_result

        if (
            self.channel_activation_types is not None
            and len(self.channel_activation_types) == ensemble_result.shape[1]
        ):
            for c, act_type in enumerate(self.channel_activation_types):
                mask_channel = (
                    mask[:, c : c + 1]
                    if mask.shape[1] == ensemble_result.shape[1]
                    else mask[:, 0:1]
                )
                if act_type == "tanh":
                    ensemble_result[:, c : c + 1] = mask_channel * ensemble_result[:, c : c + 1] + (
                        1 - mask_channel
                    ) * (-1.0)
                else:
                    ensemble_result[:, c : c + 1] = mask_channel * ensemble_result[:, c : c + 1]
        else:
            ensemble_result = ensemble_result * mask

        return ensemble_result

    @torch.inference_mode()
    def predict(
        self,
        images: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        mask_align_to_image: bool = False,
        requested_head: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Perform test-time augmentation using flips, rotations, and ensemble predictions.

        Args:
            images: Input volume (B, C, D, H, W) or (B, D, H, W) or (D, H, W)
            mask: Optional mask to multiply with predictions after ensemble
            mask_align_to_image: If True, allow minor center pad/crop of mask
                to match prediction shape.
            requested_head: Optional named output head override for this inference call.
        """
        previous_head_override = self._requested_output_head_override
        override_changed = requested_head != previous_head_override
        if requested_head is not None:
            resolve_output_head(
                self.cfg,
                requested_head=requested_head,
                purpose="inference output selection",
                allow_none=False,
            )

        self._requested_output_head_override = requested_head
        if override_changed:
            self._parse_channel_activations()

        try:
            images = self._normalize_input(images)

            self._last_distributed_sharding_active = False
            self._last_skip_postprocess_on_rank = False
            with self._pruned_prediction(images.ndim):
                if self._is_patch_first_local_tta_enabled():
                    return self._predict_patch_first_local(images, mask, mask_align_to_image)
                return self._predict_prepared_tensor(
                    images,
                    mask,
                    mask_align_to_image,
                    use_sliding=True,
                )
        finally:
            self._requested_output_head_override = previous_head_override
            if override_changed:
                self._parse_channel_activations()

    def predict_heads(
        self,
        images: torch.Tensor,
        heads: Sequence[Optional[str]],
        mask: Optional[torch.Tensor] = None,
        mask_align_to_image: bool = False,
    ) -> list[torch.Tensor]:
        """Predict several output heads, one tensor per entry of ``heads``.

        Each head gets exactly the result of ``predict(requested_head=head)``.
        Without a whole-volume sliding inferer (lazy windows, direct inference)
        the network runs once per TTA view and its outputs serve every head;
        they stay alive for the call, so memory grows by one all-head network
        output per view. With a sliding inferer the forwards of a whole volume
        cannot be held, so each head still sweeps the volume on its own.
        """
        heads = list(heads)
        if len(heads) <= 1 or self.sliding_inferer is not None:
            return [
                self.predict(
                    images,
                    mask=mask,
                    mask_align_to_image=mask_align_to_image,
                    requested_head=head,
                )
                for head in heads
            ]
        if len(set(heads)) != len(heads):
            # A head's activation is applied in place on the shared network output.
            raise ValueError(f"predict_heads requires distinct output heads, got {heads}.")

        forward_fn = self.forward_fn
        shared_forward = _SharedForward(forward_fn)
        self.forward_fn = shared_forward
        try:
            predictions = []
            for head in heads:
                shared_forward.rewind()
                predictions.append(
                    self.predict(
                        images,
                        mask=mask,
                        mask_align_to_image=mask_align_to_image,
                        requested_head=head,
                    )
                )
            return predictions
        finally:
            self.forward_fn = forward_fn


class _SharedForward:
    """Replay one ``predict`` call's network outputs for the next output head.

    Every head of a ``predict_heads`` call sends the same inputs (the TTA views
    of one batch) through the network in the same order, and the network returns
    all heads at once. The first head's outputs are kept and handed back when the
    same input arrives at the same position; anything else runs the network.
    """

    def __init__(self, forward_fn):
        self._forward_fn = forward_fn
        self._records: list[tuple[torch.Tensor, Any]] = []
        self._cursor = 0

    def rewind(self) -> None:
        self._cursor = 0

    def __call__(self, inputs: torch.Tensor):
        index = self._cursor
        self._cursor += 1
        if index < len(self._records):
            seen, outputs = self._records[index]
            if seen is inputs or (seen.shape == inputs.shape and torch.equal(seen, inputs)):
                return outputs
            return self._forward_fn(inputs)
        outputs = self._forward_fn(inputs)
        self._records.append((inputs, outputs))
        return outputs
