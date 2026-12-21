"""
Loss orchestration utilities for PyTorch Connectomics.

This module coordinates single-scale and deep-supervision loss computation,
including multi-task target routing and optional task weighting.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ...config import Config
from ...models.losses import (
    LossMetadata,
    get_loss_metadata_for_module,
)
from ...utils.channel_slices import resolve_channel_range
from ...utils.monai_compat import HAS_MONAI
from .plan import LossTermSpec, compile_loss_terms_from_config

_MonaiDiceLoss: type[nn.Module] | None = None
if HAS_MONAI:
    from monai.losses import DiceLoss

    _MonaiDiceLoss = DiceLoss

logger = logging.getLogger(__name__)

_LossDict = dict[str, float | torch.Tensor]
_Diagnostics = dict[str, dict[str, Any]]


def _masked_bce_with_logits_loss(
    loss_fn: nn.BCEWithLogitsLoss,
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Exact masked reduction for ``nn.BCEWithLogitsLoss`` normalized over valid sites only."""
    unreduced = F.binary_cross_entropy_with_logits(
        pred,
        target.to(dtype=pred.dtype),
        weight=loss_fn.weight,
        pos_weight=loss_fn.pos_weight,
        reduction="none",
    )
    masked = torch.where(valid, unreduced, unreduced.new_zeros(()))
    if loss_fn.reduction == "none":
        return masked
    acc_dtype = torch.promote_types(pred.dtype, torch.float32)
    if loss_fn.reduction == "sum":
        return masked.sum(dtype=acc_dtype).to(dtype=pred.dtype)
    valid_count = valid.sum(dtype=acc_dtype)
    zero = (pred * 0.0).sum(dtype=acc_dtype)
    mean_val = torch.where(
        valid_count > 0,
        masked.sum(dtype=acc_dtype) / valid_count.clamp_min(1.0),
        zero,
    )
    return mean_val.to(dtype=pred.dtype)


def _masked_elementwise_regression_loss(
    loss_fn: nn.Module,
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Exact masked reduction for standard elementwise PyTorch regression losses."""
    t_cast = target.to(dtype=pred.dtype)
    if isinstance(loss_fn, nn.MSELoss):
        unreduced = F.mse_loss(pred, t_cast, reduction="none")
    elif isinstance(loss_fn, nn.L1Loss):
        unreduced = F.l1_loss(pred, t_cast, reduction="none")
    elif isinstance(loss_fn, nn.SmoothL1Loss):
        unreduced = F.smooth_l1_loss(pred, t_cast, reduction="none", beta=float(loss_fn.beta))
    elif isinstance(loss_fn, nn.HuberLoss):
        unreduced = F.huber_loss(pred, t_cast, reduction="none", delta=float(loss_fn.delta))
    else:
        return None
    masked = torch.where(valid, unreduced, unreduced.new_zeros(()))
    reduction = str(getattr(loss_fn, "reduction", "mean"))
    if reduction == "none":
        return masked
    acc_dtype = torch.promote_types(pred.dtype, torch.float32)
    if reduction == "sum":
        return masked.sum(dtype=acc_dtype).to(dtype=pred.dtype)
    valid_count = valid.sum(dtype=acc_dtype)
    zero = (pred * 0.0).sum(dtype=acc_dtype)
    mean_val = torch.where(
        valid_count > 0,
        masked.sum(dtype=acc_dtype) / valid_count.clamp_min(1.0),
        zero,
    )
    return mean_val.to(dtype=pred.dtype)


def _masked_dice_loss(
    dice_fn: Any,
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_for_pred: torch.Tensor,
    valid_for_target: torch.Tensor,
) -> torch.Tensor:
    """Exact masked Dice loss applying spatial validity after activation and one-hot encoding."""
    acc_dtype = torch.promote_types(pred.dtype, torch.float32)
    valid_any = valid_for_pred.any()

    probs = pred
    if getattr(dice_fn, "sigmoid", False):
        probs = torch.sigmoid(probs)
    n_pred_ch = int(probs.shape[1])
    if getattr(dice_fn, "softmax", False) and n_pred_ch > 1:
        probs = torch.softmax(probs, dim=1)
    other_act = getattr(dice_fn, "other_act", None)
    if other_act is not None:
        probs = other_act(probs)

    if getattr(dice_fn, "to_onehot_y", False) and n_pred_ch > 1:
        safe_tgt = torch.where(
            valid_for_target,
            target.to(dtype=torch.long),
            torch.zeros((), device=target.device, dtype=torch.long),
        )
        safe_idx = safe_tgt[:, 0] if safe_tgt.ndim == probs.ndim else safe_tgt
        target_f = F.one_hot(safe_idx, num_classes=n_pred_ch).movedim(-1, 1).to(dtype=probs.dtype)
    else:
        target_f = target.to(dtype=probs.dtype)

    v_mask = valid_for_pred
    if not getattr(dice_fn, "include_background", True) and n_pred_ch > 1:
        probs = probs[:, 1:]
        target_f = target_f[:, 1:]
        v_mask = v_mask[:, 1:]

    v_f = v_mask.to(dtype=probs.dtype)
    probs = probs * v_f
    target_f = target_f * v_f

    reduce_axis = list(range(2, probs.ndim))
    if getattr(dice_fn, "batch", False):
        reduce_axis = [0] + reduce_axis

    probs_a = probs.to(dtype=acc_dtype)
    target_a = target_f.to(dtype=acc_dtype)
    intersection = torch.sum(target_a * probs_a, dim=reduce_axis)
    if getattr(dice_fn, "squared_pred", False):
        ground_o = torch.sum(target_a * target_a, dim=reduce_axis)
        pred_o = torch.sum(probs_a * probs_a, dim=reduce_axis)
    else:
        ground_o = torch.sum(target_a, dim=reduce_axis)
        pred_o = torch.sum(probs_a, dim=reduce_axis)
    denom = ground_o + pred_o
    if getattr(dice_fn, "jaccard", False):
        denom = 2.0 * (denom - intersection)

    smooth_nr = float(getattr(dice_fn, "smooth_nr", 1e-5))
    smooth_dr = float(getattr(dice_fn, "smooth_dr", 1e-5))
    f = 1.0 - (2.0 * intersection + smooth_nr) / (denom + smooth_dr)

    class_weight = getattr(dice_fn, "class_weight", None)
    if class_weight is not None and target_f.shape[1] != 1:
        f = f * class_weight.to(device=f.device, dtype=f.dtype)

    reduction = str(getattr(dice_fn, "reduction", "mean"))
    if reduction == "mean":
        out = torch.mean(f)
    elif reduction == "sum":
        out = torch.sum(f)
    elif reduction == "none":
        bshape = list(f.shape[:2]) + [1] * (probs.ndim - 2)
        out = f.view(bshape)
        return torch.where(valid_any, out, out.new_zeros(())).to(dtype=pred.dtype)
    else:
        raise ValueError(f"Unsupported Dice reduction: {reduction!r}")
    zero = (pred * 0.0).sum(dtype=acc_dtype)
    return torch.where(valid_any, out, zero).to(dtype=pred.dtype)


def _resize_nearest_int(target: torch.Tensor, out_spatial: Tuple[int, ...]) -> torch.Tensor:
    """Lossless integer nearest-neighbor resizing matching ``F.interpolate(..., mode='nearest')``."""
    out = target
    for axis_offset, out_n in enumerate(out_spatial):
        dim = 2 + axis_offset
        in_n = int(out.shape[dim])
        if in_n == out_n:
            continue
        idx = torch.floor(
            torch.arange(out_n, device=out.device, dtype=torch.float64)
            * (float(in_n) / float(out_n))
        ).to(dtype=torch.long)
        idx = idx.clamp(0, in_n - 1)
        out = torch.index_select(out, dim, idx)
    return out


def _default_resolve_affinity_mode(cfg) -> Optional[str]:
    """Lazy-import bridge to data.process.affinity."""
    from ...data.processing.affinity import resolve_affinity_mode_from_cfg

    return resolve_affinity_mode_from_cfg(cfg)


def _default_resolve_affinity_offsets(cfg, *, num_channels: int, channel_slice):
    """Lazy-import bridge to data.process.affinity."""
    from ...data.processing.affinity import resolve_affinity_offsets_for_channel_slice

    return resolve_affinity_offsets_for_channel_slice(
        cfg,
        num_channels=num_channels,
        channel_slice=channel_slice,
    )


def _default_resolve_affinity_channel_groups(cfg):
    """Lazy-import bridge to data.process.affinity."""
    from ...data.processing.affinity import resolve_affinity_channel_groups_from_cfg

    return resolve_affinity_channel_groups_from_cfg(cfg)


class LossOrchestrator:
    """Orchestrates single-scale and deep-supervision losses from explicit loss terms."""

    def __init__(
        self,
        cfg: Config | DictConfig,
        loss_functions: nn.ModuleList,
        loss_weights: List[float],
        enable_nan_detection: bool = True,
        debug_on_nan: bool = True,
        loss_weighter: Optional[nn.Module] = None,
        loss_metadata: Optional[List[LossMetadata]] = None,
        *,
        resolve_affinity_mode_fn: Optional[Callable] = None,
        resolve_affinity_offsets_fn: Optional[Callable] = None,
        resolve_affinity_channel_groups_fn: Optional[Callable] = None,
    ):
        self.cfg = cfg
        self.loss_functions = loss_functions
        self.loss_weights = loss_weights
        self.enable_nan_detection = enable_nan_detection
        self._last_step_nonfinite: torch.Tensor | None = None
        self.debug_on_nan = debug_on_nan
        self.loss_weighter = loss_weighter
        self.loss_metadata = (
            list(loss_metadata)
            if loss_metadata is not None
            else [get_loss_metadata_for_module(loss_fn) for loss_fn in self.loss_functions]
        )
        self.loss_cfg = getattr(cfg.model, "loss", None)

        # Injected affinity functions (decoupled from data.process.affinity)
        self._resolve_affinity_mode_fn = resolve_affinity_mode_fn or _default_resolve_affinity_mode
        self._resolve_affinity_offsets_fn = (
            resolve_affinity_offsets_fn or _default_resolve_affinity_offsets
        )
        self._resolve_affinity_channel_groups_fn = (
            resolve_affinity_channel_groups_fn or _default_resolve_affinity_channel_groups
        )

        if self.loss_cfg is None:
            raise ValueError("cfg.model.loss is required for loss orchestration")
        self.clamp_min = float(self.loss_cfg.deep_supervision_clamp_min)
        self.clamp_max = float(self.loss_cfg.deep_supervision_clamp_max)
        self.affinity_mode = self._resolve_affinity_mode_fn(cfg)
        self.loss_term_specs = compile_loss_terms_from_config(
            cfg,
            self.loss_functions,
            self.loss_weights,
            loss_metadata=self.loss_metadata,
        )
        if not self.loss_term_specs:
            raise ValueError("No loss terms were compiled. Configure model.loss.losses.")
        self.affinity_channel_groups = (
            list(self._resolve_affinity_channel_groups_fn(cfg))
            if self.affinity_mode is not None
            else []
        )

    def _build_pos_weight_tensor(
        self,
        target: torch.Tensor,
        *,
        pos_weight: Optional[float | str] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pos_weight is None:
            pos_weight = "auto"

        if isinstance(pos_weight, str):
            if pos_weight != "auto":
                raise ValueError(
                    f"Unsupported pos_weight mode: {pos_weight!r}. "
                    "Expected a positive number or 'auto'."
                )
            # Compute counts on-device without host syncs and build the weight tensor in one pass.
            target_pos = target > 0
            if valid_mask is None:
                valid_count = torch.tensor(target.numel(), device=target.device, dtype=torch.int64)
                pos_count = torch.count_nonzero(target_pos)
            else:
                valid = valid_mask if valid_mask.dtype == torch.bool else (valid_mask > 0)
                if valid.shape != target.shape:
                    valid = torch.broadcast_to(valid, target.shape)
                valid_count = torch.count_nonzero(valid)
                pos_count = torch.count_nonzero(target_pos & valid)
            neg_count = valid_count - pos_count

            # Class-balanced weights normalized to keep mean(valid weight)=1:
            # w_fg / w_bg = neg/pos and (pos*w_fg + neg*w_bg)/(pos+neg) = 1.
            # When either class is absent, fall back to weight 1.0 everywhere.
            nonempty = (pos_count > 0) & (neg_count > 0)
            ratio_dtype = torch.float32 if target.device.type == "mps" else torch.float64
            valid_f = valid_count.to(ratio_dtype)
            one_f = valid_f.new_tensor(1.0)
            max_ratio_weight = 10.0
            bg_weight = torch.where(
                nonempty,
                (valid_f / (2.0 * neg_count.clamp_min(1).to(ratio_dtype))).clamp(
                    max=max_ratio_weight
                ),
                one_f,
            ).to(target.dtype)
            fg_weight = torch.where(
                nonempty,
                (valid_f / (2.0 * pos_count.clamp_min(1).to(ratio_dtype))).clamp(
                    max=max_ratio_weight
                ),
                one_f,
            ).to(target.dtype)
            return torch.where(target_pos, fg_weight, bg_weight)

        fg_weight = float(pos_weight)
        if fg_weight <= 0:
            raise ValueError(f"pos_weight must be > 0, got {fg_weight}")

        if fg_weight == 1.0:
            return torch.ones_like(target)
        return torch.where(
            target > 0,
            target.new_tensor(fg_weight),
            target.new_tensor(1.0),
        )

    def _compute_auto_pos_weight_tensor(
        self,
        target: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        target_pos = target > 0
        if valid_mask is None:
            valid_count = torch.tensor(target.numel(), device=target.device, dtype=torch.int64)
            pos_count = torch.count_nonzero(target_pos)
        else:
            valid = valid_mask if valid_mask.dtype == torch.bool else (valid_mask > 0)
            if valid.shape != target.shape:
                valid = torch.broadcast_to(valid, target.shape)
            valid_count = torch.count_nonzero(valid)
            pos_count = torch.count_nonzero(target_pos & valid)
        neg_count = valid_count - pos_count
        nonempty = (pos_count > 0) & (neg_count > 0)
        ratio_dtype = torch.float32 if target.device.type == "mps" else torch.float64
        ratio = (neg_count.to(ratio_dtype) / pos_count.clamp_min(1).to(ratio_dtype)).clamp(max=10.0)
        out_dtype = target.dtype if dtype is None else dtype
        val = torch.where(nonempty, ratio, ratio.new_tensor(1.0)).to(out_dtype)
        return val.reshape(1)

    def _call_with_optional_spatial_weight(
        self,
        loss_fn: nn.Module,
        *args: torch.Tensor,
        spatial_weight_arg: Optional[str] = None,
        spatial_weight_tensor: Optional[torch.Tensor] = None,
        extra_kwargs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        kwargs: Dict[str, torch.Tensor] = dict(extra_kwargs or {})
        if spatial_weight_arg is None or spatial_weight_tensor is None:
            return loss_fn(*args, **kwargs)
        if spatial_weight_arg == "weight":
            return loss_fn(*args, weight=spatial_weight_tensor, **kwargs)
        if spatial_weight_arg == "mask":
            return loss_fn(*args, mask=spatial_weight_tensor, **kwargs)
        raise ValueError(f"Unsupported spatial weight arg: {spatial_weight_arg}")

    def _check_loss_is_finite(
        self,
        loss_value: float,
        *,
        title: str,
        error_message: str,
        info_lines: List[str],
        tensor_map: Dict[str, torch.Tensor],
    ) -> None:
        if not self.enable_nan_detection or math.isfinite(loss_value):
            return

        logger.warning(f"\n{'=' * 80}")
        logger.warning(title)
        logger.warning(f"{'=' * 80}")
        logger.warning(f"Loss value: {loss_value}")
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            logger.warning(
                f"Rank: {torch.distributed.get_rank()} of {torch.distributed.get_world_size()}"
            )
        for line in info_lines:
            logger.warning(line)
        for name, tensor in tensor_map.items():
            # min()/max() propagate NaN, so a plain range prints "[nan, nan]" for a
            # single bad element and cannot be distinguished from a fully corrupt
            # tensor. Report counts and the finite-only range instead.
            n_nan = int(torch.isnan(tensor).sum())
            n_inf = int(torch.isinf(tensor).sum())
            finite = tensor[torch.isfinite(tensor)]
            finite_range = (
                f"[{finite.min():.4f}, {finite.max():.4f}]"
                if finite.numel()
                else "[no finite elements]"
            )
            logger.warning(f"{name} shape: {tensor.shape}, finite range: {finite_range}")
            logger.warning(
                f"{name} non-finite: {n_nan} NaN + {n_inf} Inf of {tensor.numel()} "
                f"({100.0 * (n_nan + n_inf) / max(tensor.numel(), 1):.4f}%)"
            )
            if (n_nan or n_inf) and tensor.dim() > 1:
                # Per-sample fractions separate "one poisoned sample" from "corrupt
                # shared state": the model normalizes per sample, so a batch-wide
                # hit implicates the weights rather than the batch.
                per_sample = (~torch.isfinite(tensor)).flatten(1).float().mean(1)
                logger.warning(
                    f"{name} non-finite fraction per sample: "
                    + ", ".join(f"{v:.4f}" for v in per_sample.tolist())
                )
        if self.debug_on_nan:
            logger.warning(
                "debug_on_nan=True is set, but interactive breakpoints are disabled. "
                "Raising ValueError with diagnostics instead."
            )
        raise ValueError(error_message)

    def _resize_class_index_target_to_output(
        self, target: torch.Tensor, output: torch.Tensor
    ) -> torch.Tensor:
        """Resize class-index labels with lossless integer nearest interpolation."""
        if target.shape[2:] == output.shape[2:]:
            return target

        if target.dtype.is_floating_point:
            target_resized = F.interpolate(
                target.float(),
                size=output.shape[2:],
                mode="nearest",
            )
            return target_resized.to(dtype=target.dtype)
        out_spatial = tuple(int(v) for v in output.shape[2:])
        return _resize_nearest_int(target, out_spatial).long()

    @staticmethod
    def _resolve_channel_selector_range(
        channel_slice,
        *,
        num_channels: int,
    ) -> tuple[int, int]:
        """Resolve a channel selector to absolute half-open indices."""
        return resolve_channel_range(
            channel_slice,
            num_channels=num_channels,
            context="channel slice",
        )

    def _get_output_device(
        self, output: Any, *, fallback: Optional[torch.device] = None
    ) -> torch.device:
        if isinstance(output, torch.Tensor):
            return output.device
        if isinstance(output, Mapping):
            for value in output.values():
                try:
                    return self._get_output_device(value, fallback=fallback)
                except TypeError:
                    continue
        if fallback is not None:
            return fallback
        raise TypeError(f"Could not infer output device from output type {type(output).__name__}.")

    @staticmethod
    def _unwrap_main_output(outputs: Any) -> Any:
        """Normalize standard outputs to either a tensor or a named-head mapping."""
        if isinstance(outputs, Mapping) and "output" in outputs:
            return outputs["output"]
        return outputs

    def _select_prediction_tensor(
        self,
        outputs: Any,
        *,
        requested_head: Optional[str],
        term_name: str,
        role: str,
    ) -> torch.Tensor:
        normalized_output = self._unwrap_main_output(outputs)
        if isinstance(normalized_output, torch.Tensor):
            if requested_head is not None:
                raise ValueError(
                    f"Loss term '{term_name}' requested {role}_head='{requested_head}' but "
                    "the model output is a single tensor."
                )
            return normalized_output

        if not isinstance(normalized_output, Mapping):
            raise TypeError(
                f"Expected model output for loss computation to be a tensor or mapping, got "
                f"{type(normalized_output).__name__}."
            )
        if not normalized_output:
            raise ValueError("Named-head model output mapping is empty.")

        resolved_head = requested_head
        if resolved_head is None:
            primary_head = getattr(self.cfg.model, "primary_head", None)
            if primary_head is not None and primary_head in normalized_output:
                resolved_head = primary_head
            elif len(normalized_output) == 1:
                resolved_head = next(iter(normalized_output.keys()))
            else:
                raise ValueError(
                    f"Loss term '{term_name}' did not specify {role}_head and model.primary_head "
                    "is unset, but model output has multiple heads "
                    f"{sorted(normalized_output.keys())}."
                )

        if resolved_head not in normalized_output:
            raise ValueError(
                f"Loss term '{term_name}' requested {role}_head='{resolved_head}', but available "
                f"output heads are {sorted(normalized_output.keys())}."
            )

        resolved_tensor = normalized_output[resolved_head]
        if not isinstance(resolved_tensor, torch.Tensor):
            raise TypeError(
                f"Output head '{resolved_head}' for loss term '{term_name}' must be a tensor, got "
                f"{type(resolved_tensor).__name__}."
            )
        return resolved_tensor

    def _slice_channels(
        self,
        tensor: torch.Tensor,
        channel_slice,
    ) -> torch.Tensor:
        start_idx, end_idx = self._resolve_channel_selector_range(
            channel_slice,
            num_channels=int(tensor.shape[1]),
        )
        return tensor[:, start_idx:end_idx, ...]

    def _resize_tensor_for_output(
        self,
        tensor: torch.Tensor,
        output_like: torch.Tensor,
        *,
        target_kind: str = "dense",
    ) -> torch.Tensor:
        if tensor.shape[2:] == output_like.shape[2:]:
            return tensor
        if target_kind == "class_index":
            return self._resize_class_index_target_to_output(tensor, output_like)
        return match_target_to_output(tensor, output_like)

    def _resize_bool_mask_for_output(
        self,
        mask: torch.Tensor,
        output_like: torch.Tensor,
    ) -> torch.Tensor:
        if mask.dtype != torch.bool:
            raise TypeError(f"label_mask must have dtype torch.bool, got {mask.dtype}")
        mask = mask.to(device=output_like.device)
        if mask.shape[2:] == output_like.shape[2:]:
            return mask

        invalid = (~mask).to(dtype=torch.float32)
        invalid_resized = F.interpolate(
            invalid,
            size=output_like.shape[2:],
            mode="area",
        )
        return invalid_resized <= 0.0

    def _term_target_range(
        self,
        term: LossTermSpec,
        *,
        labels_num_channels: int,
    ) -> tuple[int, int]:
        if term.target_slice is None:
            return 0, labels_num_channels
        return self._resolve_channel_selector_range(
            term.target_slice,
            num_channels=labels_num_channels,
        )

    def _term_targets_affinity(
        self,
        term: LossTermSpec,
        *,
        labels_num_channels: int,
    ) -> bool:
        if self.affinity_mode is None or term.call_kind != "pred_target":
            return False

        target_start, target_end = self._term_target_range(
            term,
            labels_num_channels=labels_num_channels,
        )
        for (group_start, group_end), _offsets in self.affinity_channel_groups:
            if max(target_start, int(group_start)) < min(target_end, int(group_end)):
                return True

        if self.affinity_channel_groups:
            return False

        return (
            self._resolve_affinity_offsets_fn(
                self.cfg,
                num_channels=labels_num_channels,
                channel_slice=term.target_slice,
            )
            is not None
        )

    def _prepare_target_valid_bool_mask(
        self,
        term: LossTermSpec,
        target_mask: Optional[torch.Tensor],
        labels: torch.Tensor,
        pred: torch.Tensor,
        *,
        require_mask: bool,
    ) -> Optional[torch.Tensor]:
        if target_mask is None:
            if require_mask:
                raise ValueError(
                    "Affinity loss requires an explicit label_mask emitted by "
                    "the affinity target transform. The training loss no longer "
                    "infers a geometry mask from the cropped prediction shape."
                )
            return None

        if target_mask.dtype != torch.bool:
            raise TypeError(f"label_mask must have dtype torch.bool, got {target_mask.dtype}")
        if target_mask.shape[:2] != labels.shape[:2] or target_mask.shape[2:] != labels.shape[2:]:
            raise ValueError(
                "label_mask must have the same batch, channel, and spatial shape as labels: "
                f"label_mask={tuple(target_mask.shape)}, labels={tuple(labels.shape)}"
            )

        sliced_mask = (
            target_mask
            if term.target_slice is None
            else self._slice_channels(target_mask, term.target_slice)
        )
        return self._resize_bool_mask_for_output(sliced_mask, pred)

    def _finish_scalars(
        self,
        metrics: _LossDict,
        diagnostics: _Diagnostics,
        *,
        sync_scalars: bool,
        deferred_nonfinite: torch.Tensor | None,
    ) -> _LossDict:
        """Finish one whole step, including all supervision scales, in one transfer."""
        self._last_step_nonfinite = None
        tensors = {
            key: value.detach().reshape(())
            for key, value in metrics.items()
            if isinstance(value, torch.Tensor)
        }
        if not sync_scalars:
            if self.enable_nan_detection:
                self._last_step_nonfinite = ~torch.isfinite(
                    torch.stack(list(tensors.values()))
                ).all()
            return dict(tensors)

        # Preserve finite float64 losses above the float32 range. MPS lacks float64.
        device = next(iter(tensors.values())).device
        dtype = torch.float32 if device.type == "mps" else torch.float64
        packed = list(tensors.values())
        if self.enable_nan_detection and deferred_nonfinite is not None:
            packed.append(deferred_nonfinite)
        values = torch.stack(packed).to(dtype).cpu().tolist()
        if len(values) > len(tensors) and values.pop():
            raise ValueError("NaN/Inf detected during deferred training steps")
        for key, value in zip(tensors, values):
            metrics[key] = value
            if self.enable_nan_detection and not math.isfinite(value):
                tensor = tensors[key]
                details = diagnostics.get(
                    key,
                    {
                        "title": "WARNING: NaN/Inf detected in loss!",
                        "error_message": f"NaN/Inf in {key}",
                        "info_lines": [],
                        "tensor_map": {key: tensor},
                    },
                )
                self._check_loss_is_finite(value, **details)
        return metrics

    def _compute_explicit_terms_for_output(
        self,
        output: Any,
        labels: torch.Tensor,
        *,
        stage: str,
        scale_idx: Optional[int],
        is_main_scale: bool,
        mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        gt_seg: Optional[torch.Tensor] = None,
        sync_scalars: bool = True,
        deferred_nonfinite: torch.Tensor | None = None,
        scale_diagnostics: _Diagnostics | None = None,
    ) -> tuple[torch.Tensor, _LossDict]:
        if not self.loss_term_specs:
            raise ValueError("Explicit loss term path requested but no loss terms are configured")

        loss_dict: _LossDict = {}
        task_losses: List[torch.Tensor] = []
        diagnostics = {} if scale_diagnostics is None else scale_diagnostics
        task_names_in_order: List[str] = []
        task_indices_in_order: List[int] = []
        term_prefix_by_name: Dict[str, str] = {}

        for term_idx, term in enumerate(self.loss_term_specs):
            if not is_main_scale and not term.apply_deep_supervision:
                continue

            loss_fn = self.loss_functions[term.loss_index]
            meta = self.loss_metadata[term.loss_index]
            call_kind = term.call_kind
            spatial_weight_arg = term.spatial_weight_arg
            requires_target_mask = self._term_targets_affinity(
                term,
                labels_num_channels=int(labels.shape[1]),
            )

            pred_source = self._select_prediction_tensor(
                output,
                requested_head=term.pred_head,
                term_name=term.name,
                role="pred",
            )
            pred = (
                pred_source
                if term.pred_slice is None
                else self._slice_channels(pred_source, term.pred_slice)
            )
            pred2_requested_head = (
                term.pred2_head if term.pred2_head is not None else term.pred_head
            )
            pred2_source = self._select_prediction_tensor(
                output,
                requested_head=pred2_requested_head,
                term_name=term.name,
                role="pred2",
            )
            pred2 = (
                pred2_source
                if term.pred2_slice is None
                else self._slice_channels(pred2_source, term.pred2_slice)
            )
            if call_kind == "pred_target":
                target = (
                    labels
                    if term.target_slice is None
                    else self._slice_channels(labels, term.target_slice)
                )
            else:
                target = None
            term_mask_tensor = (
                self._slice_channels(labels, term.mask_slice)
                if term.mask_slice is not None
                else None
            )
            batch_mask_tensor = mask

            if pred is not None:
                pred = torch.clamp(pred, min=self.clamp_min, max=self.clamp_max)
            if pred2 is not None:
                pred2 = torch.clamp(pred2, min=self.clamp_min, max=self.clamp_max)

            # Resize labels/masks per term for deep supervision scales.
            target_valid_bool: Optional[torch.Tensor] = None
            target_valid_mask: Optional[torch.Tensor] = None
            if pred is not None:
                if target is not None:
                    target = self._resize_tensor_for_output(
                        target,
                        pred,
                        target_kind=term.target_kind,
                    )
                if term_mask_tensor is not None:
                    term_mask_tensor = self._resize_tensor_for_output(
                        term_mask_tensor,
                        pred,
                        target_kind="dense",
                    )
                if batch_mask_tensor is not None:
                    batch_mask_tensor = self._resize_tensor_for_output(
                        batch_mask_tensor,
                        pred,
                        target_kind="class_index",
                    )
                if target is not None:
                    target_valid_bool = self._prepare_target_valid_bool_mask(
                        term,
                        target_mask,
                        labels,
                        pred,
                        require_mask=requires_target_mask,
                    )

            is_weighted_bce = meta.name == "WeightedBCEWithLogitsLoss"
            is_self_balancing_bce = meta.name in ("PerChannelBCEWithLogitsLoss", "ScnpLoss")
            use_bool_weight_directly = (
                call_kind == "pred_target"
                and is_self_balancing_bce
                and term_mask_tensor is None
                and batch_mask_tensor is None
                and target_valid_bool is not None
            )
            if target_valid_bool is not None and not use_bool_weight_directly:
                target_valid_mask = target_valid_bool.to(dtype=pred.dtype)

            # Merge all masks into combined_mask_tensor (for masking invalid
            # regions in the loss).
            combined_mask_tensor: Optional[torch.Tensor] = None
            if use_bool_weight_directly:
                combined_mask_tensor = target_valid_bool
            else:
                for m in (term_mask_tensor, batch_mask_tensor, target_valid_mask):
                    if m is not None:
                        combined_mask_tensor = (
                            m if combined_mask_tensor is None else combined_mask_tensor * m
                        )

            if call_kind == "pred_target":
                if pred is None or target is None:
                    raise ValueError(f"Loss term '{term.name}' is missing pred/target tensors")
                spatial_weight_tensor = term_mask_tensor
                extra_loss_kwargs: Dict[str, torch.Tensor] = {}
                if spatial_weight_arg == "weight" and spatial_weight_tensor is None:
                    if not is_weighted_bce and not is_self_balancing_bce:
                        spatial_weight_tensor = self._build_pos_weight_tensor(
                            target,
                            pos_weight=term.pos_weight,
                            valid_mask=combined_mask_tensor,
                        )
                if batch_mask_tensor is not None:
                    if spatial_weight_tensor is None:
                        spatial_weight_tensor = batch_mask_tensor
                    else:
                        spatial_weight_tensor = spatial_weight_tensor * batch_mask_tensor
                if use_bool_weight_directly:
                    spatial_weight_tensor = target_valid_bool
                elif target_valid_mask is not None:
                    if spatial_weight_tensor is None:
                        spatial_weight_tensor = target_valid_mask
                    else:
                        spatial_weight_tensor = spatial_weight_tensor * target_valid_mask
                if (
                    is_self_balancing_bce
                    and spatial_weight_tensor is not None
                    and spatial_weight_tensor.shape != pred.shape
                ):
                    spatial_weight_tensor = torch.broadcast_to(spatial_weight_tensor, pred.shape)

                pred_for_loss = pred
                target_for_loss = target
                if target_valid_bool is not None:
                    valid_for_target = target_valid_bool
                    if valid_for_target.shape != target_for_loss.shape:
                        if (
                            target_for_loss.ndim == valid_for_target.ndim
                            and target_for_loss.shape[1] == 1
                            and valid_for_target.shape[1] > 1
                        ):
                            valid_for_target = valid_for_target.all(dim=1, keepdim=True)
                        else:
                            valid_for_target = torch.broadcast_to(
                                valid_for_target, target_for_loss.shape
                            )
                    target_for_loss = torch.where(
                        valid_for_target,
                        target_for_loss,
                        target_for_loss.new_zeros(()),
                    )
                raw_loss_override: Optional[torch.Tensor] = None
                if spatial_weight_arg is None and combined_mask_tensor is not None:
                    valid_raw = (
                        combined_mask_tensor
                        if combined_mask_tensor.dtype == torch.bool
                        else (combined_mask_tensor > 0)
                    )
                    valid_for_pred = (
                        valid_raw
                        if valid_raw.shape == pred_for_loss.shape
                        else valid_raw.expand_as(pred_for_loss)
                    )
                    if valid_raw.shape == target_for_loss.shape:
                        valid_for_target = valid_raw
                    elif (
                        target_for_loss.ndim == valid_raw.ndim
                        and target_for_loss.shape[1] == 1
                        and valid_raw.shape[1] > 1
                    ):
                        valid_for_target = valid_raw.all(dim=1, keepdim=True)
                    else:
                        valid_for_target = torch.broadcast_to(valid_raw, target_for_loss.shape)

                    ignore_index = getattr(loss_fn, "ignore_index", None)
                    is_dice_ce = hasattr(loss_fn, "dice") and hasattr(loss_fn, "cross_entropy")

                    is_pure_dice = (
                        not is_dice_ce
                        and _MonaiDiceLoss is not None
                        and type(loss_fn) is _MonaiDiceLoss
                        and not bool(getattr(loss_fn, "soft_label", False))
                    )
                    use_ignore_index = (
                        term.target_kind == "class_index"
                        and isinstance(ignore_index, int)
                        and not is_dice_ce
                        and not is_pure_dice
                    )
                    if use_ignore_index:
                        # Always convert hard targets to signed long before inserting ignore_index
                        # (unsigned uint8/uint16 would wrap -100 into out-of-bounds class IDs).
                        target_long = target_for_loss.to(dtype=torch.long)
                        target_for_loss = torch.where(
                            valid_for_target,
                            target_long,
                            target_long.new_full((), ignore_index),
                        )
                    elif isinstance(loss_fn, nn.BCEWithLogitsLoss):
                        raw_loss_override = _masked_bce_with_logits_loss(
                            loss_fn, pred_for_loss, target_for_loss, valid_for_pred
                        )
                    elif is_dice_ce:
                        acc_d = torch.promote_types(pred_for_loss.dtype, torch.float32)
                        valid_any = valid_for_pred.any()
                        zero_loss = (pred_for_loss * 0.0).sum(dtype=acc_d)
                        dice_part = _masked_dice_loss(
                            loss_fn.dice,
                            pred_for_loss,
                            target_for_loss,
                            valid_for_pred,
                            valid_for_target,
                        )
                        bce_mod = getattr(loss_fn, "binary_cross_entropy", None)
                        if not isinstance(bce_mod, nn.BCEWithLogitsLoss):
                            cand_bce = getattr(loss_fn, "bce", None)
                            bce_mod = (
                                cand_bce if isinstance(cand_bce, nn.BCEWithLogitsLoss) else None
                            )
                        if pred_for_loss.shape[1] == 1 and bce_mod is not None:
                            ce_part = _masked_bce_with_logits_loss(
                                bce_mod,
                                pred_for_loss,
                                target_for_loss,
                                valid_for_pred,
                            )
                        elif target_for_loss.shape[1] == 1:
                            ce_mod = loss_fn.cross_entropy
                            ce_ign = int(getattr(ce_mod, "ignore_index", -100))
                            ce_weight = getattr(ce_mod, "weight", None)
                            if ce_weight is not None:
                                ce_weight = ce_weight.to(device=pred_for_loss.device, dtype=acc_d)
                            label_smoothing = float(getattr(ce_mod, "label_smoothing", 0.0))
                            tgt_idx = target_for_loss.squeeze(1).to(dtype=torch.long)
                            v_vox = valid_for_target.squeeze(1) & (tgt_idx != ce_ign)
                            safe_tgt = torch.where(v_vox, tgt_idx, tgt_idx.new_zeros(()))
                            per_vox = F.cross_entropy(
                                pred_for_loss.to(dtype=acc_d),
                                safe_tgt,
                                weight=ce_weight,
                                label_smoothing=label_smoothing,
                                reduction="none",
                            )
                            masked_ce = torch.where(v_vox, per_vox, per_vox.new_zeros(()))
                            ce_red = str(getattr(ce_mod, "reduction", "mean"))
                            if ce_red == "sum":
                                ce_part = masked_ce.sum(dtype=acc_d).to(dtype=pred_for_loss.dtype)
                            else:
                                if ce_weight is not None:
                                    denom = torch.where(
                                        v_vox,
                                        ce_weight[safe_tgt],
                                        per_vox.new_zeros(()),
                                    ).sum(dtype=acc_d)
                                else:
                                    denom = v_vox.sum(dtype=acc_d)
                                ce_part = torch.where(
                                    denom > 0,
                                    masked_ce.sum(dtype=acc_d) / denom.clamp_min(1e-12),
                                    zero_loss,
                                ).to(dtype=pred_for_loss.dtype)
                        else:
                            ce_mod = loss_fn.cross_entropy
                            ce_weight = getattr(ce_mod, "weight", None)
                            if ce_weight is not None:
                                ce_weight = ce_weight.to(
                                    device=pred_for_loss.device, dtype=pred_for_loss.dtype
                                )
                            label_smoothing = float(getattr(ce_mod, "label_smoothing", 0.0))
                            per_vox = F.cross_entropy(
                                pred_for_loss,
                                target_for_loss.to(dtype=pred_for_loss.dtype),
                                weight=ce_weight,
                                label_smoothing=label_smoothing,
                                reduction="none",
                            )
                            v_vox = valid_for_pred.all(dim=1)
                            v_cnt = v_vox.sum(dtype=acc_d)
                            ce_part = torch.where(
                                v_cnt > 0,
                                torch.where(v_vox, per_vox, per_vox.new_zeros(())).sum(dtype=acc_d)
                                / v_cnt.clamp_min(1.0),
                                zero_loss,
                            ).to(dtype=pred_for_loss.dtype)
                        lam_d = float(getattr(loss_fn, "lambda_dice", 1.0))
                        lam_c = float(getattr(loss_fn, "lambda_ce", 1.0))
                        combined_dc = lam_d * dice_part.to(dtype=acc_d) + lam_c * ce_part.to(
                            dtype=acc_d
                        )
                        raw_loss_override = torch.where(valid_any, combined_dc, zero_loss).to(
                            dtype=pred_for_loss.dtype
                        )
                    elif is_pure_dice:
                        raw_loss_override = _masked_dice_loss(
                            loss_fn,
                            pred_for_loss,
                            target_for_loss,
                            valid_for_pred,
                            valid_for_target,
                        )
                    else:
                        reg_override = _masked_elementwise_regression_loss(
                            loss_fn, pred_for_loss, target_for_loss, valid_for_pred
                        )
                        if reg_override is not None:
                            raw_loss_override = reg_override
                        else:
                            pred_for_loss = pred_for_loss.masked_fill(
                                ~valid_for_pred, self.clamp_min
                            )
                            target_for_loss = torch.where(
                                valid_for_target,
                                target_for_loss,
                                target_for_loss.new_zeros(()),
                            )
                if is_weighted_bce and term.pos_weight is not None:
                    if isinstance(term.pos_weight, str):
                        extra_loss_kwargs["pos_weight"] = self._compute_auto_pos_weight_tensor(
                            target_for_loss,
                            valid_mask=combined_mask_tensor,
                            dtype=pred_for_loss.dtype,
                        )
                    elif (
                        float(term.pos_weight) != 1.0
                        and getattr(loss_fn, "pos_weight", None) is None
                    ):
                        extra_loss_kwargs["pos_weight"] = torch.tensor(
                            [float(term.pos_weight)],
                            device=pred_for_loss.device,
                            dtype=pred_for_loss.dtype,
                        )
                if meta.gt_seg_arg is not None and gt_seg is not None:
                    extra_loss_kwargs[meta.gt_seg_arg] = gt_seg
                if raw_loss_override is not None:
                    raw_loss = raw_loss_override
                else:
                    raw_loss = self._call_with_optional_spatial_weight(
                        loss_fn,
                        pred_for_loss,
                        target_for_loss,
                        spatial_weight_arg=spatial_weight_arg,
                        spatial_weight_tensor=spatial_weight_tensor,
                        extra_kwargs=extra_loss_kwargs,
                    )
                tensor_map = {"Pred": pred_for_loss, "Target": target_for_loss}
                if spatial_weight_tensor is not None:
                    tensor_map["Mask"] = spatial_weight_tensor
                if "pos_weight" in extra_loss_kwargs:
                    tensor_map["PosWeight"] = extra_loss_kwargs["pos_weight"]
            elif call_kind == "pred_only":
                if pred is None:
                    raise ValueError(f"Loss term '{term.name}' is missing pred tensor")
                spatial_weight_tensor = combined_mask_tensor
                raw_loss = self._call_with_optional_spatial_weight(
                    loss_fn,
                    pred,
                    spatial_weight_arg=spatial_weight_arg,
                    spatial_weight_tensor=spatial_weight_tensor,
                )
                tensor_map = {"Pred": pred}
                if spatial_weight_tensor is not None:
                    tensor_map["Mask"] = spatial_weight_tensor
            elif call_kind == "pred_pred":
                if pred2 is None:
                    raise ValueError(f"Loss term '{term.name}' is missing pred/pred2 tensors")
                spatial_weight_tensor = combined_mask_tensor
                raw_loss = self._call_with_optional_spatial_weight(
                    loss_fn,
                    pred,
                    pred2,
                    spatial_weight_arg=spatial_weight_arg,
                    spatial_weight_tensor=spatial_weight_tensor,
                )
                tensor_map = {"Pred": pred, "Pred2": pred2}
                if spatial_weight_tensor is not None:
                    tensor_map["Mask"] = spatial_weight_tensor
            else:
                raise ValueError(
                    f"Unsupported call_kind {call_kind!r} for loss term '{term.name}' "
                    f"(loss metadata: {meta.name})"
                )

            # Promote reduced-precision (fp16/bf16) scalar losses to float32 before weighting
            # and summation so multi-term / deep-supervision totals cannot overflow fp16, while
            # preserving float64 precision when used.
            scalar_acc_dtype = torch.promote_types(raw_loss.dtype, torch.float32)
            weighted_term_loss = raw_loss.to(dtype=scalar_acc_dtype) * float(term.coefficient)
            task_losses.append(weighted_term_loss)
            task_names_in_order.append(term.name)
            task_indices_in_order.append(term_idx)
            prefix = (
                f"{stage}_loss_{term.name}"
                if scale_idx is None
                else f"{stage}_loss_scale_{scale_idx}_{term.name}"
            )
            term_prefix_by_name[term.name] = prefix
            loss_dict[f"{prefix}_raw"] = raw_loss.detach()
            loss_dict[f"{prefix}_coef"] = weighted_term_loss.new_full((), float(term.coefficient))
            loss_dict[f"{prefix}_weighted"] = weighted_term_loss.detach()
            if sync_scalars and self.enable_nan_detection:
                scale = "" if scale_idx is None else f" at scale {scale_idx}"
                details = {
                    "title": "WARNING: NaN/Inf detected in explicit loss term!",
                    "error_message": f"NaN/Inf in explicit loss term '{term.name}'{scale}",
                    "info_lines": [
                        f"Term: {term.name}{scale}",
                        f"Loss function: {loss_fn.__class__.__name__} (index {term.loss_index})",
                        f"Call kind: {call_kind}",
                    ],
                    "tensor_map": tensor_map,
                }
                diagnostics[f"{prefix}_raw"] = diagnostics[f"{prefix}_weighted"] = details

        if not task_losses:
            total_loss = torch.zeros(
                (), device=self._get_output_device(output, fallback=labels.device)
            )
        elif self.loss_weighter is None:
            total_loss = sum(task_losses[1:], task_losses[0])
        else:
            # Auxiliary scales can omit tasks which only supervise the main output.
            subset = (
                {"task_indices": task_indices_in_order}
                if len(task_indices_in_order) != len(self.loss_term_specs)
                else {}
            )
            total_loss, weights, weighting_logs = self.loss_weighter.combine(
                task_losses, task_names_in_order, stage, **subset
            )
            for name, loss, weight in zip(task_names_in_order, task_losses, weights):
                prefix = term_prefix_by_name[name]
                loss_dict[f"{prefix}_balance_weight"] = weight.detach()
                loss_dict[f"{prefix}_balanced"] = loss.detach() * weight.detach()
            loss_dict.update(weighting_logs)

        key = f"{stage}_loss_total" if scale_idx is None else f"{stage}_loss_scale_{scale_idx}"
        loss_dict[key] = total_loss.detach()
        if scale_diagnostics is None:
            loss_dict = self._finish_scalars(
                loss_dict,
                diagnostics,
                sync_scalars=sync_scalars,
                deferred_nonfinite=deferred_nonfinite,
            )
        return total_loss, loss_dict

    def _compute_loss_for_scale_with_scalar(
        self,
        output: Any,
        target: torch.Tensor,
        scale_idx: int,
        stage: str = "train",
        mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        gt_seg: Optional[torch.Tensor] = None,
        sync_scalars: bool = True,
        scale_diagnostics: _Diagnostics | None = None,
    ) -> Tuple[torch.Tensor, float | torch.Tensor, _LossDict]:
        scale_loss, metrics = self._compute_explicit_terms_for_output(
            output,
            target,
            stage=stage,
            scale_idx=scale_idx,
            is_main_scale=(scale_idx == 0),
            mask=mask,
            target_mask=target_mask,
            gt_seg=gt_seg,
            sync_scalars=sync_scalars,
            scale_diagnostics=scale_diagnostics,
        )
        return scale_loss, metrics[f"{stage}_loss_scale_{scale_idx}"], metrics

    def compute_loss_for_scale(
        self,
        output: Any,
        target: torch.Tensor,
        scale_idx: int,
        stage: str = "train",
        mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        gt_seg: Optional[torch.Tensor] = None,
        sync_scalars: bool = True,
    ) -> Tuple[torch.Tensor, _LossDict]:
        """Compute explicit loss terms for one output scale."""
        scale_loss, _scale_val, loss_dict = self._compute_loss_for_scale_with_scalar(
            output,
            target,
            scale_idx,
            stage=stage,
            mask=mask,
            target_mask=target_mask,
            gt_seg=gt_seg,
            sync_scalars=sync_scalars,
        )
        return scale_loss, loss_dict

    def compute_deep_supervision_loss(
        self,
        outputs: Dict[str, Any],
        labels: torch.Tensor,
        stage: str = "train",
        mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        gt_seg: Optional[torch.Tensor] = None,
        sync_scalars: bool = True,
        deferred_nonfinite: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, _LossDict]:
        # Deep supervision heads use the legacy CC-recompute path: per-head
        # gt_seg cannot be downsampled label-correctly alongside DS targets,
        # so we force the legacy fallback uniformly. See
        # `.agent/features/malis_gt_passthrough/artifacts/plan_v1.md` §3.
        gt_seg = None
        main_output = outputs["output"]
        ds_outputs = [outputs[f"ds_{i}"] for i in range(1, 5) if f"ds_{i}" in outputs]

        if (
            self.loss_cfg is not None
            and hasattr(self.loss_cfg, "deep_supervision_weights")
            and self.loss_cfg.deep_supervision_weights is not None
        ):
            ds_weights = self.loss_cfg.deep_supervision_weights
            if len(ds_weights) < len(ds_outputs) + 1:
                logger.warning(
                    f"deep_supervision_weights has {len(ds_weights)} weights but "
                    f"{len(ds_outputs) + 1} outputs. Using exponential decay for missing weights."
                )
                ds_weights = [1.0] + [0.5**i for i in range(1, len(ds_outputs) + 1)]
        else:
            ds_weights = [1.0] + [0.5**i for i in range(1, len(ds_outputs) + 1)]

        all_outputs = [main_output] + ds_outputs

        total_loss: Optional[torch.Tensor] = None
        loss_dict: _LossDict = {}
        diagnostics: _Diagnostics = {}
        for scale_idx, (output, ds_weight) in enumerate(zip(all_outputs, ds_weights)):
            scale_loss, _scale_val, scale_loss_dict = self._compute_loss_for_scale_with_scalar(
                output,
                labels,
                scale_idx,
                stage,
                mask=mask,
                target_mask=target_mask,
                gt_seg=gt_seg,
                sync_scalars=sync_scalars,
                scale_diagnostics=diagnostics,
            )
            acc_dtype = torch.promote_types(scale_loss.dtype, torch.float32)
            weighted_scale = scale_loss.to(dtype=acc_dtype) * float(ds_weight)
            total_loss = weighted_scale if total_loss is None else total_loss + weighted_scale
            loss_dict.update(scale_loss_dict)

        if total_loss is None:
            total_loss = torch.zeros(
                (),
                device=self._get_output_device(main_output, fallback=labels.device),
                dtype=torch.float32,
            )
        loss_dict[f"{stage}_loss_total"] = total_loss.detach()
        return total_loss, self._finish_scalars(
            loss_dict,
            diagnostics,
            sync_scalars=sync_scalars,
            deferred_nonfinite=deferred_nonfinite,
        )

    def compute_standard_loss(
        self,
        outputs: Any,
        labels: torch.Tensor,
        stage: str = "train",
        mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        gt_seg: Optional[torch.Tensor] = None,
        sync_scalars: bool = True,
        deferred_nonfinite: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, _LossDict]:
        return self._compute_explicit_terms_for_output(
            outputs,
            labels,
            stage=stage,
            scale_idx=None,
            is_main_scale=True,
            mask=mask,
            target_mask=target_mask,
            gt_seg=gt_seg,
            sync_scalars=sync_scalars,
            deferred_nonfinite=deferred_nonfinite,
        )


def match_target_to_output(target: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """
    Match target size to output size for deep supervision.

    Uses interpolation to downsample labels to match output resolution.
    For segmentation masks, uses nearest-neighbor interpolation to preserve labels.
    For continuous targets, uses trilinear interpolation.

    IMPORTANT: For continuous targets in range [-1, 1] (e.g., tanh-normalized SDT),
    trilinear interpolation can cause overshooting beyond bounds. We clamp the
    resized targets back to [-1, 1] to prevent loss explosion.

    Args:
        target: Target tensor of shape (B, C, D, H, W)
        output: Output tensor of shape (B, C, D', H', W')

    Returns:
        Resized target tensor matching output shape
    """
    if target.shape == output.shape:
        return target

    # Determine interpolation mode based on data type and spatial rank
    if target.dtype == torch.bool:
        target_resized = (
            F.interpolate(
                target.to(torch.float32),
                size=output.shape[2:],
                mode="nearest",
            )
            > 0.5
        )
    elif not target.is_floating_point():
        # Integer labels (long, int32, int16, int8, uint8, uint16): lossless integer gather
        out_spatial = tuple(int(v) for v in output.shape[2:])
        target_resized = _resize_nearest_int(target, out_spatial).long()
    else:
        # Continuous values: pick interpolation mode by spatial rank
        spatial_ndim = target.ndim - 2
        if spatial_ndim == 2:
            mode = "bilinear"
        elif spatial_ndim == 3:
            mode = "trilinear"
        elif spatial_ndim == 1:
            mode = "linear"
        else:
            mode = "nearest"
        interp_kwargs: Dict[str, Any] = {"size": output.shape[2:], "mode": mode}
        if mode != "nearest":
            interp_kwargs["align_corners"] = False
        target_resized = F.interpolate(target, **interp_kwargs)

        # Clamp resized targets to prevent interpolation overshooting.
        # Trilinear interpolation can produce values outside the original range
        # (e.g., -1.2 from a [-1, 1] SDT target), causing loss explosion with
        # tanh-activated predictions.
        #
        # Heuristic: use 0.5 tolerance bands to detect the original range:
        #   - [0.0, 1.5]  → target was in [0, 1]  (e.g., sigmoid targets / masks)
        #   - [-1.5, 1.5] → target was in [-1, 1] (e.g., tanh-normalized SDT)
        t_min, t_max = torch.aminmax(target)
        if t_min >= 0.0 and t_max <= 1.5:
            target_resized = torch.clamp(target_resized, 0.0, 1.0)
        elif t_min >= -1.5 and t_max <= 1.5:
            target_resized = torch.clamp(target_resized, -1.0, 1.0)

    return target_resized
