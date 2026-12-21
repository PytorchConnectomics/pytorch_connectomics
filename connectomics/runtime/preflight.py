"""Pre-flight validation checks for training runs."""

from __future__ import annotations

import os
from glob import glob
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import torch

from ..config.hardware import get_accelerator_device_count, resolve_accelerator_type
from ..data.processing.build import (
    count_predicted_label_transform_channels,
    count_stacked_label_transform_channels,
)
from ..inference.output import SUPPORTED_SAVE_BACKENDS
from ..models.architectures.registry import get_architecture_info
from ..utils.channel_slices import infer_min_required_channels, resolve_channel_indices
from ..utils.model_outputs import (
    get_inference_channel_activations,
    get_inference_select_channel,
    resolve_output_heads,
)


def _architecture_supports_deep_supervision(arch_type: str) -> bool:
    """Infer deep-supervision support from architecture registry metadata."""
    arch_info = get_architecture_info().get(arch_type)
    if arch_info is None:
        return True

    module_name = arch_info.get("module", "")
    return not module_name.endswith("monai_models")


def validate_runtime_coherence(cfg) -> None:
    """Validate cross-section runtime coherence that depends on data/model helpers."""
    model_input = list(cfg.model.input_size)
    patch_size = list(cfg.data.dataloader.patch_size)
    if model_input != patch_size:
        raise ValueError(
            "Cross-section validation failed: model.input_size "
            f"{model_input} must match data.dataloader.patch_size {patch_size}."
        )

    out_channels = cfg.model.out_channels
    model_heads = getattr(cfg.model, "heads", None) or {}
    primary_head = getattr(cfg.model, "primary_head", None)
    sole_head = next(iter(model_heads.keys())) if len(model_heads) == 1 else None
    required_output_channels: List[tuple[str, int]] = []

    label_cfg = getattr(cfg.data, "label_transform", None)
    stacked_label_channels = (
        count_stacked_label_transform_channels(label_cfg) if label_cfg is not None else None
    )
    # Channel selectors index the whole stacked label tensor, but only the
    # predicted targets constrain model.out_channels -- a loss-weight target
    # (NON_PREDICTED_TARGETS) occupies label channels the model never emits.
    predicted_label_channels = (
        count_predicted_label_transform_channels(label_cfg) if label_cfg is not None else None
    )

    def _resolve_selector_head(entry: Any, *, selector_key: str) -> Optional[str]:
        if selector_key == "pred2_slice":
            selector_head = entry.get("pred2_head", entry.get("pred_head", None))
        else:
            selector_head = entry.get("pred_head", None)

        if selector_head is None:
            selector_head = primary_head or sole_head
        return selector_head

    def _validate_head_channel_capacity(
        *,
        selector_key: str,
        selector_head: str,
        min_channels: int,
        loss_idx: int,
    ) -> bool:
        if selector_head not in model_heads:
            return False

        head_channels = int(getattr(model_heads[selector_head], "out_channels", 0))
        if min_channels > head_channels:
            raise ValueError(
                "Cross-section validation failed: "
                f"model.loss.losses[{loss_idx}].{selector_key} requires at least "
                f"{min_channels} channels in head '{selector_head}', but "
                f"model.heads.{selector_head}.out_channels is {head_channels}."
            )
        return True

    def _validate_label_channel_capacity(selector_value: Any, *, path: str) -> None:
        min_channels = infer_min_required_channels(selector_value, context=path)
        if min_channels is None:
            return

        if stacked_label_channels is not None:
            if min_channels > stacked_label_channels:
                raise ValueError(
                    "Cross-section validation failed: "
                    f"{path} requires at least {min_channels} stacked label channels, but "
                    f"data.label_transform.targets produces {stacked_label_channels}."
                )
            return

        if not model_heads:
            required_output_channels.append((path, min_channels))

    model_loss_cfg = getattr(cfg.model, "loss", None)
    losses_cfg = getattr(model_loss_cfg, "losses", None) if model_loss_cfg else None
    if losses_cfg is not None:
        for i, entry in enumerate(losses_cfg):
            if not isinstance(entry, dict):
                continue
            selector_keys = ("pred_slice", "target_slice", "mask_slice", "pred2_slice")
            for selector_key in selector_keys:
                min_channels = infer_min_required_channels(
                    entry.get(selector_key),
                    context=f"model.loss.losses[{i}].{selector_key}",
                )
                if min_channels is not None:
                    path = f"model.loss.losses[{i}].{selector_key}"
                    if selector_key in {"pred_slice", "pred2_slice"} and model_heads:
                        selector_head = _resolve_selector_head(entry, selector_key=selector_key)
                        if selector_head is not None and _validate_head_channel_capacity(
                            selector_key=selector_key,
                            selector_head=selector_head,
                            min_channels=min_channels,
                            loss_idx=i,
                        ):
                            continue
                    if selector_key in {"target_slice", "mask_slice"}:
                        _validate_label_channel_capacity(entry.get(selector_key), path=path)
                        continue
                    required_output_channels.append((path, min_channels))

    if not model_heads and predicted_label_channels:
        required_output_channels.append(("data.label_transform.targets", predicted_label_channels))

    if model_heads:
        for head_name, head_cfg in model_heads.items():
            target_slice = getattr(head_cfg, "target_slice", None)
            if target_slice is None:
                continue
            _validate_label_channel_capacity(
                target_slice,
                path=f"model.heads.{head_name}.target_slice",
            )

    decoding_section = getattr(cfg, "decoding", None)
    decoding_cfg = getattr(decoding_section, "steps", None)
    decode_has_channel_selection = False
    decode_available_channels = out_channels
    decode_channel_scope = "model output"
    if decoding_cfg:
        for decode_step in decoding_cfg:
            kwargs = getattr(decode_step, "kwargs", None)
            if isinstance(kwargs, dict) and any(key.endswith("_channels") for key in kwargs):
                decode_has_channel_selection = True
                break

        if model_heads and decode_has_channel_selection:
            decode_heads = resolve_output_heads(cfg, purpose="decode channel selection")
            if len(model_heads) > 1 and not decode_heads:
                raise ValueError(
                    "Cross-section validation failed: decode channel selectors require "
                    "inference.model.head or model.primary_head when model.heads has multiple "
                    f"entries ({sorted(model_heads.keys())})."
                )
            if len(decode_heads) > 1:
                decode_available_channels = sum(
                    int(getattr(model_heads[h], "out_channels", 0)) for h in decode_heads
                )
                decode_channel_scope = f"merged heads {decode_heads}"
            elif decode_heads:
                decode_output_head = decode_heads[0]
                if decode_output_head in model_heads:
                    decode_available_channels = int(
                        getattr(model_heads[decode_output_head], "out_channels", out_channels)
                    )
                    decode_channel_scope = f"head '{decode_output_head}'"

        for i, decode_step in enumerate(decoding_cfg):
            kwargs = getattr(decode_step, "kwargs", None)
            if not isinstance(kwargs, dict):
                continue
            for key, value in kwargs.items():
                if not key.endswith("_channels"):
                    continue
                min_channels = infer_min_required_channels(
                    value,
                    context=f"decoding[{i}].kwargs.{key}",
                )
                if min_channels is not None:
                    path = f"decoding[{i}].kwargs.{key}"
                    if model_heads and decode_has_channel_selection:
                        if min_channels > decode_available_channels:
                            raise ValueError(
                                "Cross-section validation failed: "
                                f"{path} requires at least {min_channels} channels in "
                                f"{decode_channel_scope}, but only "
                                f"{decode_available_channels} are available."
                            )
                        continue
                    required_output_channels.append((path, min_channels))

    channel_activations = get_inference_channel_activations(cfg)
    select_channel = get_inference_select_channel(cfg)
    inference_has_channel_selection = bool(channel_activations) or select_channel is not None
    tta_heads = (
        resolve_output_heads(cfg, purpose="inference channel selection") if model_heads else []
    )
    tta_output_head = tta_heads[0] if tta_heads else None
    if model_heads and len(model_heads) > 1 and inference_has_channel_selection and not tta_heads:
        raise ValueError(
            "Cross-section validation failed: inference channel selectors require "
            "inference.model.head or model.primary_head when model.heads has multiple entries "
            f"({sorted(model_heads.keys())})."
        )
    if len(tta_heads) > 1:
        tta_available_channels = sum(
            int(getattr(model_heads[h], "out_channels", 0)) for h in tta_heads
        )
        tta_channel_scope = f"merged heads {tta_heads}"
    else:
        tta_available_channels = (
            int(getattr(model_heads[tta_output_head], "out_channels", out_channels))
            if tta_output_head in model_heads
            else out_channels
        )
        tta_channel_scope = (
            f"head '{tta_output_head}'" if tta_output_head in model_heads else "model output"
        )

    def _validate_tta_channel_capacity(selector_value: Any, *, path: str) -> None:
        min_selector_channels = infer_min_required_channels(
            selector_value,
            context=path,
        )
        if min_selector_channels is None:
            return
        if min_selector_channels > tta_available_channels:
            raise ValueError(
                "Cross-section validation failed: "
                f"{path} requires at least {min_selector_channels} channels in "
                f"{tta_channel_scope}, but only {tta_available_channels} are available."
            )

    if isinstance(channel_activations, list):
        for i, spec in enumerate(channel_activations):
            if not isinstance(spec, dict):
                raise ValueError(
                    "Cross-section validation failed: "
                    f"inference.model.channel_activations[{i}] "
                    "must be a mapping with 'channels' and 'activation'."
                )
            if "channels" not in spec or "activation" not in spec:
                raise ValueError(
                    "Cross-section validation failed: "
                    f"inference.model.channel_activations[{i}] "
                    "must define both 'channels' and 'activation'."
                )
            _validate_tta_channel_capacity(
                spec["channels"],
                path=f"inference.model.channel_activations[{i}].channels",
            )
    _validate_tta_channel_capacity(
        select_channel,
        path="inference.model.select_channel",
    )
    _validate_inference_save_backend(
        cfg,
        output_channels=(
            tta_available_channels
            if select_channel is None
            else len(
                resolve_channel_indices(
                    select_channel,
                    num_channels=tta_available_channels,
                    context="inference.model.select_channel",
                )
            )
        ),
    )

    if required_output_channels:
        required_max = max(req for _, req in required_output_channels)
        if required_max > out_channels:
            details = ", ".join(
                f"{path} needs >= {req}"
                for path, req in sorted(required_output_channels, key=lambda x: x[1], reverse=True)
            )
            raise ValueError(
                "Cross-section validation failed: model.out_channels is "
                f"{out_channels}, but resolved pipeline components require at least "
                f"{required_max} channels ({details})."
            )

    deep_supervision = (
        getattr(model_loss_cfg, "deep_supervision", False) if model_loss_cfg else False
    )
    if deep_supervision:
        arch_type = getattr(cfg.model.arch, "type", "")
        if not _architecture_supports_deep_supervision(arch_type):
            raise ValueError(
                "Cross-section validation failed: model.loss.deep_supervision=True but "
                f"architecture '{arch_type}' does not support deep supervision. "
                "Use MedNeXt/RSUNet or disable deep supervision."
            )

    decoding_cfg = getattr(cfg, "decoding", None)
    qc_cfg = getattr(decoding_cfg, "affinity_qc", None)
    if qc_cfg is not None and getattr(qc_cfg, "enabled", False):
        mode = getattr(qc_cfg, "mode", "post_save")
        valid_modes = {"post_save", "streaming"}
        if mode not in valid_modes:
            raise ValueError(
                f"decoding.affinity_qc.mode must be one of {sorted(valid_modes)}, got {mode!r}."
            )
        if mode == "streaming":
            execution_cfg = getattr(getattr(cfg, "inference", None), "execution", None)
            strategy = getattr(execution_cfg, "strategy", "")
            if strategy != "chunked":
                raise ValueError(
                    "decoding.affinity_qc.mode='streaming' requires "
                    f"inference.execution.strategy='chunked' (got {strategy!r}). Switch to "
                    "post_save mode or enable chunked inference."
                )
            image_path = getattr(qc_cfg, "image_path", "") or ""
            affinity_mask_path = getattr(decoding_cfg, "affinity_mask_path", "") or ""
            if not image_path and not affinity_mask_path:
                raise ValueError(
                    "decoding.affinity_qc.mode='streaming' requires either "
                    "decoding.affinity_qc.image_path or decoding.affinity_mask_path."
                )

    _validate_volume_crop(cfg)
    _validate_volumetric_split(cfg)
    _validate_cosine_horizon(cfg)


def _validate_inference_save_backend(cfg, *, output_channels: int) -> None:
    """Reject an ``inference.save_backend`` the raw-prediction writer cannot persist.

    ``write_outputs`` only runs after inference finishes, so an unsupported backend
    would otherwise discard a completed prediction right before decoding.
    """
    inference_cfg = getattr(cfg, "inference", None)
    chunking = getattr(inference_cfg, "chunking", None)
    if inference_cfg is not None and chunking is not None and chunking.store_uri:
        if not chunking.enabled and inference_cfg.execution.strategy != "chunked":
            raise ValueError("Bucket CC requires chunked inference.")
        if chunking.output_mode != "decoded" or not chunking.source_revision:
            raise ValueError("Bucket CC requires output_mode=decoded and source_revision.")
        if inference_cfg.load_tta_path or cfg.decoding.load_prediction_path:
            raise ValueError("Bucket CC cannot replay local predictions.")
    if inference_cfg is None or not getattr(inference_cfg, "save_results", False):
        return
    backend = str(getattr(inference_cfg, "save_backend", "h5")).lower()
    execution_cfg = getattr(inference_cfg, "execution", None)
    strategy = str(getattr(execution_cfg, "strategy", "whole_volume")).lower()
    chunking_cfg = getattr(inference_cfg, "chunking", None)
    if strategy == "chunked" or bool(getattr(chunking_cfg, "enabled", False)):
        # Chunked inference streams its own output; its HDF5-only rule is owned by
        # inference.chunk_grid.validate_chunked_output_format.
        return
    if backend not in SUPPORTED_SAVE_BACKENDS:
        raise ValueError(
            "Cross-section validation failed: inference.save_backend="
            f"{backend!r} is not supported for saving raw predictions "
            f"(inference.save_results=true). Supported: {list(SUPPORTED_SAVE_BACKENDS)}."
        )
    if backend == "png" and output_channels > 1:
        raise ValueError(
            "Cross-section validation failed: inference.save_backend='png' writes one "
            f"2D image per Z slice and cannot store the {output_channels}-channel "
            "prediction; use 'h5' or select a single channel."
        )


def _validate_volumetric_split(cfg) -> None:
    """Validate ``data.split_enabled`` ranges, backend compatibility, and crop conflicts."""
    data_cfg = getattr(cfg, "data", None)
    if data_cfg is None or not bool(getattr(data_cfg, "split_enabled", False)):
        return

    train_cfg = getattr(data_cfg, "train", None)
    val_cfg = getattr(data_cfg, "val", None)
    dataset_type = (
        getattr(train_cfg, "dataset_type", None)
        or getattr(val_cfg, "dataset_type", None)
        or "volume"
    )
    dataset_type_name = str(dataset_type).lower()
    if dataset_type_name in {"filename", "tile"}:
        raise ValueError(
            "Cross-section validation failed: data.split_enabled=True is not supported "
            f"for dataset_type={dataset_type_name!r}. Use a volume dataset or disable "
            "data.split_enabled."
        )

    if getattr(val_cfg, "image", None):
        return  # Explicit validation volume overrides automatic split

    for split_name, split_cfg in (("train", train_cfg), ("val", val_cfg)):
        if getattr(split_cfg, "crop", None) is not None:
            raise ValueError(
                f"Cross-section validation failed: data.split_enabled=True cannot be "
                f"combined with data.{split_name}.crop."
            )

    axis = int(getattr(data_cfg, "split_axis", 0))
    if axis not in (0, 1, 2):
        raise ValueError(
            f"Cross-section validation failed: data.split_axis must be 0, 1, or 2; got {axis}."
        )

    train_range = [float(v) for v in (getattr(data_cfg, "split_train_range", None) or [])]
    val_range = [float(v) for v in (getattr(data_cfg, "split_val_range", None) or [])]
    for name, rng in (("data.split_train_range", train_range), ("data.split_val_range", val_range)):
        if len(rng) != 2 or not (0.0 <= rng[0] < rng[1] <= 1.0):
            raise ValueError(
                f"Cross-section validation failed: {name} must be [start, end] with "
                f"0.0 <= start < end <= 1.0; got {rng}."
            )
    if max(train_range[0], val_range[0]) < min(train_range[1], val_range[1]):
        raise ValueError(
            "Cross-section validation failed: data.split_train_range "
            f"{train_range} overlaps data.split_val_range {val_range}."
        )

    from ..data.datasets.split import normalize_numpy_pad_mode

    normalize_numpy_pad_mode(str(getattr(data_cfg, "split_pad_mode", "reflect")))

    data_transform = getattr(data_cfg, "data_transform", None)
    if data_transform is not None:
        train_tr = list(getattr(data_transform, "train_transpose", None) or [])
        val_tr = list(getattr(data_transform, "val_transpose", None) or [])
        if train_tr != val_tr:
            raise ValueError(
                "Cross-section validation failed: data.split_enabled=True requires "
                f"matching train_transpose ({train_tr}) and val_transpose ({val_tr})."
            )


def _validate_volume_crop(cfg) -> None:
    """``data.<split>.crop`` must be well-formed and >= the read patch size.

    A crop smaller than ``patch_size + target_context`` on any axis is not an
    error the dataset reports: ``_ensure_minimum_size`` pads it back up, so the
    run trains on reflect-padded filler and only shows as a loss that plateaus
    high. Fail at config load instead.
    """
    data_cfg = getattr(cfg, "data", None)
    if data_cfg is None:
        return
    patch_size = [int(v) for v in getattr(data_cfg.dataloader, "patch_size", []) or []]
    if not patch_size:
        return
    from ..training.lightning.patch_geometry import _read_patch_size, _read_stride

    ndim = len(patch_size)
    transforms = data_cfg.data_transform
    permutations = {"train": transforms.train_transpose, "val": transforms.val_transpose}
    for split in ("train", "val", "test"):
        split_cfg = getattr(data_cfg, split, None)
        crop = getattr(split_cfg, "crop", None) if split_cfg is not None else None
        if crop is None:
            continue
        values = [int(v) for v in crop]
        if len(values) != 2 * ndim:
            raise ValueError(
                f"Cross-section validation failed: data.{split}.crop must hold "
                f"{2 * ndim} values (start, stop per axis) for a {ndim}-D "
                f"patch_size {patch_size}; got {values}."
            )
        patch = _read_patch_size(cfg)
        stride = _read_stride(cfg)
        logical = [(p - 1) * step + 1 for p, step in zip(patch, stride)]
        axes = list(permutations.get(split) or range(ndim))
        if sorted(axes) != list(range(ndim)):
            raise ValueError(f"Invalid {split}_transpose for {ndim} crop axes: {axes}")
        for axis in range(ndim):
            need = logical[axes.index(axis)]
            start, stop = values[2 * axis], values[2 * axis + 1]
            if start < 0 or stop <= start:
                raise ValueError(
                    f"Cross-section validation failed: data.{split}.crop axis {axis} "
                    f"must satisfy 0 <= start < stop; got ({start}, {stop})."
                )
            if stop - start < need:
                raise ValueError(
                    f"Cross-section validation failed: data.{split}.crop axis {axis} "
                    f"spans {stop - start} voxels but the read patch needs "
                    f"{need} including target_context, read scale and stride."
                )


def _validate_cosine_horizon(cfg) -> None:
    """``CosineAnnealingLR`` must anneal over the steps actually run.

    ``max_steps`` is routinely overridden from the CLI while ``scheduler.t_max``
    stays at the tutorial's value; the run then stops partway down the cosine
    and never sees the low-LR phase that does most of the fitting. Nothing else
    reports this — the LR curve just looks flat.
    """
    optimization = getattr(cfg, "optimization", None)
    scheduler = getattr(optimization, "scheduler", None) if optimization is not None else None
    if scheduler is None or getattr(scheduler, "name", "") != "CosineAnnealingLR":
        return
    if str(getattr(scheduler, "interval", "step")) != "step":
        return  # epoch-interval t_max is in epochs; not comparable to max_steps
    # `scheduler.params` is typed Dict[str, Any]; OmegaConf gives it attribute
    # access too, so read it both ways rather than depending on which one built it.
    params = getattr(scheduler, "params", None)
    t_max = params.get("t_max") if isinstance(params, dict) else getattr(params, "t_max", None)
    max_steps = getattr(optimization, "max_steps", None)
    if not t_max or not max_steps or int(max_steps) < 0:
        return
    if int(t_max) != int(max_steps):
        raise ValueError(
            "Cross-section validation failed: optimization.max_steps="
            f"{int(max_steps)} but optimization.scheduler.params.t_max={int(t_max)} "
            "with CosineAnnealingLR on a step interval. The cosine would not reach "
            "its minimum within the run (or would restart). Set t_max to max_steps."
        )


def preflight_check(cfg) -> list:
    """Run pre-flight checks before training."""
    issues = []

    def _is_virtual_data_path(path_value: str) -> bool:
        return isinstance(path_value, str) and path_value.startswith("random://")

    def _iter_data_paths(path_value):
        if path_value is None:
            return []
        if isinstance(path_value, list):
            return path_value
        return [path_value]

    def _validate_training_paths(path_value, kind: str) -> None:
        for raw_path in _iter_data_paths(path_value):
            if _is_virtual_data_path(raw_path):
                continue
            if "*" in raw_path or "?" in raw_path:
                if not glob(raw_path):
                    issues.append(f"ERROR: Training {kind} pattern matched no files: {raw_path}")
            elif not Path(raw_path).exists():
                issues.append(f"ERROR: Training {kind} not found: {raw_path}")

    _validate_training_paths(cfg.data.train.image, "image")
    _validate_training_paths(cfg.data.train.label, "label")

    try:
        accelerator_type = (
            resolve_accelerator_type(getattr(cfg.system, "accelerator", "auto"))
            if cfg.system.num_gpus > 0
            else "cpu"
        )
        available_devices = get_accelerator_device_count(accelerator_type)
    except (RuntimeError, ValueError) as exc:
        accelerator_type = "cpu"
        available_devices = 0
        issues.append(f"ERROR: {exc}")

    if cfg.system.num_gpus > available_devices:
        issues.append(
            f"ERROR: {cfg.system.num_gpus} GPU(s) requested but only "
            f"{available_devices} {accelerator_type} device(s) available"
        )

    if accelerator_type == "cuda" and cfg.system.num_gpus > 0:
        try:
            patch_volume = np.prod(cfg.data.dataloader.patch_size)
            estimated_gb = (
                cfg.data.dataloader.batch_size * patch_volume * cfg.model.in_channels * 4 * 10 / 1e9
            )
            available_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

            if estimated_gb > available_gb * 0.8:
                issues.append(
                    f"WARNING: Estimated memory ({estimated_gb:.1f}GB) may exceed available "
                    f"({available_gb:.1f}GB)"
                )
                issues.append("   Tip: Consider reducing batch_size or patch_size")
        except Exception:
            pass

    if cfg.data.dataloader.patch_size:
        patch_size = cfg.data.dataloader.patch_size
        if min(patch_size) < 16:
            issues.append(
                f"WARNING: Very small patch size: {patch_size} (may not capture enough context)"
            )
        if max(patch_size) > 256:
            issues.append(f"WARNING: Very large patch size: {patch_size} (may cause GPU OOM)")

    optimizer_cfg = getattr(getattr(cfg, "optimization", None), "optimizer", None)
    lr = getattr(optimizer_cfg, "lr", None)
    if lr is not None:
        if lr > 1e-2:
            issues.append(f"WARNING: Learning rate very high: {lr} (may cause instability)")
        if lr < 1e-6:
            issues.append(f"WARNING: Learning rate very low: {lr} (training may be very slow)")

    return issues


def print_preflight_issues(issues: list) -> None:
    """Print preflight check issues and optionally stop interactive runs."""
    if not issues:
        return

    print("\n" + "=" * 60)
    print("PRE-FLIGHT CHECK WARNINGS")
    print("=" * 60)
    for issue in issues:
        print(f"  {issue}")
    print("=" * 60 + "\n")

    import sys

    is_non_interactive = not sys.stdin.isatty() or os.environ.get("SLURM_JOB_ID") is not None
    if is_non_interactive:
        print("Non-interactive environment detected. Continuing automatically...\n")
        return

    try:
        response = input("Continue anyway? [y/N]: ").strip().lower()
        if response not in ["y", "yes"]:
            print("Aborted by user")
            raise SystemExit(1)
    except KeyboardInterrupt as exc:
        print("\nAborted by user")
        raise SystemExit(1) from exc


__all__ = ["preflight_check", "print_preflight_issues", "validate_runtime_coherence"]
