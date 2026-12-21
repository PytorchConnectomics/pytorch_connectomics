"""Output writing utilities for inference and tuning."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from omegaconf import DictConfig

from ..config import Config
from ..data.processing.nnunet_preprocess import restore_prediction_to_input_space
from .window import resolve_model_output_dtype

logger = logging.getLogger(__name__)


def resolve_output_filenames(
    cfg: Config | DictConfig, batch: Dict[str, Any], global_step: int = 0
) -> List[str]:
    """Extract and resolve per-volume directory names from batch metadata.

    Returns one stem per batch item, used as the per-volume subdir under
    ``<inference.save_path>``. When the raw filename stem is uninformative
    (e.g. ``img`` from ``data.zarr/img``), falls back to the parent dir name
    via the same rule as ``output_naming._stem_from_image_path``.
    """
    from connectomics.utils.output_naming import _stem_from_image_path

    images = batch.get("image")
    if images is not None:
        if isinstance(images, (str, os.PathLike)):
            batch_size = 1
        elif isinstance(images, (list, tuple)):
            batch_size = len(images)
        else:
            batch_size = images.shape[0]
    else:
        batch_size = 1

    meta = batch.get("image_meta_dict")
    filenames: List[str] = []

    if isinstance(meta, list):
        for meta_item in meta:
            if isinstance(meta_item, dict):
                filename = meta_item.get("filename_or_obj")
                if filename is not None:
                    filenames.append(filename)
        batch_size = max(batch_size, len(filenames))
    elif isinstance(meta, dict):
        meta_filenames = meta.get("filename_or_obj")
        if isinstance(meta_filenames, (list, tuple)):
            filenames = [f for f in meta_filenames if f is not None]
        elif meta_filenames is not None:
            filenames = [meta_filenames]
        if len(filenames) > 0:
            batch_size = max(batch_size, len(filenames))

    if not filenames:
        if isinstance(images, (str, os.PathLike)):
            filenames = [str(images)]
        elif isinstance(images, (list, tuple)):
            filenames = [str(image) for image in images if isinstance(image, (str, os.PathLike))]
            if filenames:
                batch_size = max(batch_size, len(filenames))

    resolved_names: List[str] = []
    for idx in range(batch_size):
        if idx < len(filenames) and filenames[idx]:
            resolved_names.append(_stem_from_image_path(filenames[idx]))
        else:
            resolved_names.append(f"volume_{global_step}_{idx}")

    if len(resolved_names) < batch_size:
        logger.warning(
            f"resolve_output_filenames - Only {len(resolved_names)} "
            f"filenames but batch_size is {batch_size}, padding with fallback names"
        )
        while len(resolved_names) < batch_size:
            resolved_names.append(f"volume_{global_step}_{len(resolved_names)}")

    return resolved_names


def _extract_meta_for_index(batch_meta: Any, idx: int) -> Dict[str, Any]:
    if batch_meta is None:
        return {}
    if isinstance(batch_meta, list):
        if idx < len(batch_meta) and isinstance(batch_meta[idx], dict):
            return dict(batch_meta[idx])
        return {}
    if isinstance(batch_meta, dict):
        out: Dict[str, Any] = {}
        for key, value in batch_meta.items():
            if isinstance(value, (list, tuple)) and idx < len(value):
                out[key] = value[idx]
            else:
                out[key] = value
        return out
    return {}


def _should_restore_outputs(cfg: Config | DictConfig, mode: str) -> bool:
    _inference_cfg, data_cfg, _output_dir = _resolve_mode_configs(cfg, mode)
    if data_cfg is not None:
        pre = getattr(data_cfg, "nnunet_preprocessing", None)
        if pre is not None:
            return bool(
                getattr(pre, "enabled", False) and getattr(pre, "restore_to_input_space", False)
            )

    return False


def _resolve_mode_configs(
    cfg: Config | DictConfig,
    mode: str,
) -> tuple[Any, Any, str | None]:
    """Resolve merged runtime inference/data/output configuration."""
    inference_cfg = getattr(cfg, "inference", None)
    output_dir_value = (
        getattr(inference_cfg, "save_path", None) if inference_cfg is not None else None
    )

    # Resolve data config: prefer stage-specific data (cfg.test.data / cfg.tune.data),
    # fall back to cfg.data (post-stage-resolution)
    data_cfg = None
    if mode == "test" and cfg.test is not None and hasattr(cfg.test, "data"):
        data_cfg = cfg.test.data
    elif mode == "tune" and cfg.tune is not None and hasattr(cfg.tune, "data"):
        data_cfg = cfg.tune.data
    if data_cfg is None:
        data_cfg = getattr(cfg, "data", None)

    # For decode-only mode: output to same folder as the input prediction
    if not output_dir_value:
        saved_pred = getattr(getattr(cfg, "decoding", None), "load_prediction_path", "")
        if saved_pred:
            from pathlib import Path

            output_dir_value = str(Path(saved_pred).expanduser().parent)

    return inference_cfg, data_cfg, output_dir_value


_INTENSITY_DTYPE_MAP = {
    "uint8": np.uint8,
    "int8": np.int8,
    "uint16": np.uint16,
    "int16": np.int16,
    "uint32": np.uint32,
    "int32": np.int32,
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
}


def _parse_intensity_dtype(dtype_spec: str | np.dtype | type | None) -> np.dtype | None:
    """Resolve a configured intensity dtype string/object to ``np.dtype``, or None."""
    if dtype_spec is None:
        return None
    if isinstance(dtype_spec, str):
        key = dtype_spec.strip().lower()
        if not key:
            return None
        mapped = _INTENSITY_DTYPE_MAP.get(key)
        return np.dtype(mapped) if mapped is not None else None
    return np.dtype(dtype_spec)


def _intensity_transform_dtype(
    source_dtype: np.dtype | type,
    intensity_scale: float | None,
    intensity_dtype: str | None,
) -> np.dtype:
    """Dtype ``_apply_intensity_transform`` produces for ``source_dtype`` input.

    Single owner of the rule: a known ``intensity_dtype`` wins; otherwise enabled
    scaling (``intensity_scale >= 0``) computes in float32; otherwise unchanged.
    """
    parsed = _parse_intensity_dtype(intensity_dtype)
    if parsed is not None:
        return parsed
    if intensity_scale is not None and intensity_scale >= 0:
        return np.dtype(np.float32)
    return np.dtype(source_dtype)


def resolve_in_memory_prediction_dtype(cfg: Config | DictConfig | None) -> np.dtype:
    """Resolve the in-memory prediction dtype consumed by cold decoding/evaluation."""
    if cfg is None or not hasattr(cfg, "inference"):
        return np.dtype(np.float32)
    # bfloat16 has no numpy equivalent; predictions are widened to float32 on CPU.
    model_dtype = np.dtype(
        np.float16 if resolve_model_output_dtype(cfg) == torch.float16 else np.float32
    )
    transform_cfg = getattr(cfg.inference, "prediction_transform", None)
    if transform_cfg is None or not getattr(transform_cfg, "enabled", False):
        return model_dtype
    return _intensity_transform_dtype(
        model_dtype,
        getattr(transform_cfg, "intensity_scale", -1.0),
        getattr(transform_cfg, "intensity_dtype", None),
    )


def resolve_configured_storage_dtype(cfg: Config | DictConfig | None) -> np.dtype | None:
    """Resolve the expected on-disk numpy dtype for persisted raw intermediate predictions."""
    if cfg is None or not hasattr(cfg, "inference"):
        return None
    save_dtype = getattr(cfg.inference, "save_dtype", None)
    if save_dtype is not None:
        parsed = _parse_intensity_dtype(save_dtype)
        if parsed is not None:
            return parsed
    return resolve_in_memory_prediction_dtype(cfg)


def is_lossy_storage_dtype(
    source_dtype: np.dtype | str | type,
    target_dtype: np.dtype | str | type | None,
) -> bool:
    """Return True when converting ``source_dtype`` -> ``target_dtype`` can lose precision/range."""
    if target_dtype is None:
        return False
    src = np.dtype(source_dtype)
    dst = _parse_intensity_dtype(target_dtype)
    if dst is None or src == dst:
        return False
    return not np.can_cast(src, dst, casting="safe")


def _convert_intensity_dtype(
    data: np.ndarray,
    target_dtype_str: str | None,
    *,
    config_name: str,
) -> np.ndarray:
    """Convert prediction/output dtype using the common intensity dtype vocabulary."""
    if target_dtype_str is None:
        return data

    target_dtype = _parse_intensity_dtype(target_dtype_str)
    if target_dtype is None:
        logger.warning(
            f"Unknown dtype '{target_dtype_str}' in {config_name}. "
            f"Supported: {list(_INTENSITY_DTYPE_MAP.keys())}. Keeping current dtype."
        )
        return data

    if np.issubdtype(target_dtype, np.integer):
        info = np.iinfo(target_dtype)
        data = np.clip(data, info.min, info.max)
        logger.info(
            f"Converting to {target_dtype_str} for {config_name} "
            f"(clipped to [{info.min}, {info.max}])"
        )
    else:
        logger.info(f"Converting to {target_dtype_str} for {config_name}")

    return data.astype(target_dtype, copy=False)


def _apply_intensity_transform(
    data: np.ndarray,
    *,
    intensity_scale: float | None,
    intensity_dtype: str | None,
    config_name: str,
) -> np.ndarray:
    """Apply intensity scaling and optional dtype conversion."""
    if intensity_scale is not None and intensity_scale >= 0:
        data = data.astype(
            _intensity_transform_dtype(data.dtype, intensity_scale, None), copy=False
        )
        if intensity_scale != 1.0:
            data = data * float(intensity_scale)
            logger.info(f"Scaled predictions by {intensity_scale} for {config_name}")
            if logger.isEnabledFor(logging.DEBUG):
                # min/max scan the whole prediction volume.
                logger.debug(f"Scaled range: [{data.min():.4f}, {data.max():.4f}]")
    else:
        logger.info(
            f"Intensity scaling disabled for {config_name} "
            f"(scale={intensity_scale} < 0), keeping raw predictions"
        )

    return _convert_intensity_dtype(data, intensity_dtype, config_name=config_name)


def apply_prediction_transform(cfg: Config | DictConfig, data: np.ndarray) -> np.ndarray:
    """Apply semantic prediction transforms before decoding/evaluation."""
    if not hasattr(cfg, "inference"):
        return data

    transform_cfg = getattr(cfg.inference, "prediction_transform", None)
    if transform_cfg is None or not getattr(transform_cfg, "enabled", False):
        return data

    return _apply_intensity_transform(
        data,
        intensity_scale=getattr(transform_cfg, "intensity_scale", -1.0),
        intensity_dtype=getattr(transform_cfg, "intensity_dtype", None),
        config_name="inference.prediction_transform",
    )


def apply_storage_dtype_transform(cfg: Config | DictConfig, data: np.ndarray) -> np.ndarray:
    """Apply storage-only dtype conversion before writing raw prediction caches.

    Cold decoding/evaluation keeps the in-memory prediction dtype; bit-exact
    cold vs. intermediate-cache replay parity requires a lossless ``save_dtype``
    (unset or safe-castable from the in-memory prediction dtype).
    """
    if not hasattr(cfg, "inference"):
        return data

    storage_dtype = getattr(cfg.inference, "save_dtype", None)
    if storage_dtype is None:
        return data

    return _convert_intensity_dtype(
        data,
        storage_dtype,
        config_name="inference.save_dtype",
    )


# ``inference.save_backend`` values ``write_outputs`` can persist (validated up front by
# ``runtime.preflight``; chunked inference separately requires HDF5).
SUPPORTED_SAVE_BACKENDS = ("h5", "tif", "tiff", "nii", "nii.gz", "png")


def _strip_extension(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[: -len(".nii.gz")]
    return Path(name).stem if "." in Path(name).name else name


def write_outputs(
    cfg: Config | DictConfig,
    predictions: np.ndarray,
    filenames: List[str],
    suffix: str = "prediction.h5",
    mode: str = "test",
    batch_meta: Any = None,
) -> None:
    """Persist predictions under ``<save_path>/<volume_stem>/<suffix>``.

    ``filenames`` are the per-volume directory names (typically the image
    file stems with parent-dir fallback for uninformative stems like
    ``img``). ``suffix`` is the artifact filename inside the per-volume
    subdir; an extension matching the configured backend is appended if
    missing.

    Note: output_transpose is NOT applied here. It is applied once in the
    decoding stage to avoid double-transpose when decoded data are then saved.
    """
    inference_cfg, _data_cfg, output_dir_value = _resolve_mode_configs(cfg, mode)
    if inference_cfg is None:
        return

    if not output_dir_value:
        return

    output_dir = Path(output_dir_value)
    output_dir.mkdir(parents=True, exist_ok=True)

    from connectomics.data.io import save_volume, write_hdf5

    if predictions.ndim >= 4:
        actual_batch_size = predictions.shape[0]
    elif predictions.ndim == 3:
        if len(filenames) > 0 and predictions.shape[0] == len(filenames):
            actual_batch_size = predictions.shape[0]
        else:
            actual_batch_size = 1
            predictions = predictions[np.newaxis, ...]
    else:
        actual_batch_size = 1
        predictions = predictions[np.newaxis, ...]

    if len(filenames) != actual_batch_size:
        logger.warning(
            f"write_outputs - filename count ({len(filenames)}) "
            f"does not match batch size ({actual_batch_size}). Using first "
            f"{min(len(filenames), actual_batch_size)} filenames."
        )

    should_restore = _should_restore_outputs(cfg, mode) and (
        suffix == "prediction.h5" or suffix == "prediction"
    )

    artifact_stem = _strip_extension(suffix)

    for idx in range(actual_batch_size):
        if idx >= len(filenames):
            logger.warning(f"write_outputs - no filename for batch index {idx}, skipping")
            continue

        sample = predictions[idx]
        if should_restore:
            sample_meta = _extract_meta_for_index(batch_meta, idx)
            sample = restore_prediction_to_input_space(sample, sample_meta)

        volume_stem = filenames[idx]
        # Drop only an explicit leading singleton channel axis (1, D, H, W) -> (D, H, W);
        # never np.squeeze() across spatial axes (which collapses 1-slice 3D volumes).
        if sample.ndim == 4 and sample.shape[0] == 1:
            sample = sample[0]

        backend = str(getattr(inference_cfg, "save_backend", "h5"))
        output_formats = [backend]

        sample = apply_storage_dtype_transform(cfg, sample)

        volume_dir = output_dir / volume_stem
        volume_dir.mkdir(parents=True, exist_ok=True)

        for fmt in output_formats:
            fmt_lower = fmt.lower()

            if fmt_lower == "h5":
                out_path = volume_dir / f"{artifact_stem}.h5"
                compression = inference_cfg.save_compression
                if compression in ("", "none"):
                    compression = None
                write_hdf5(out_path, sample, dataset="main", compression=compression, shuffle=True)
                logger.info(f"Saved HDF5: {volume_stem}/{out_path.name}")

            elif fmt_lower in ["tif", "tiff"]:
                out_path = volume_dir / f"{artifact_stem}.tiff"
                save_volume(str(out_path), sample, file_format="tiff")
                logger.info(f"Saved TIFF: {volume_stem}/{out_path.name} (shape: {sample.shape})")

            elif fmt_lower in ["nii", "nii.gz"]:
                out_path = volume_dir / f"{artifact_stem}.nii.gz"
                save_volume(str(out_path), sample, file_format="nii.gz")
                logger.info(f"Saved NIfTI: {volume_stem}/{out_path.name}")

            elif fmt_lower == "png":
                out_dir = volume_dir / f"{artifact_stem}_png"
                save_volume(str(out_dir), sample, file_format="png")
                logger.info(f"Saved PNG stack: {volume_stem}/{out_dir.name}/")

            else:
                raise ValueError(
                    f"Unknown output format '{fmt}'. Supported formats: h5, tiff, nii.gz, png."
                )


__all__ = [
    "apply_prediction_transform",
    "apply_storage_dtype_transform",
    "resolve_output_filenames",
    "write_outputs",
]
