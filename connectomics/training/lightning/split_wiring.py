"""Train/val/test/tune data-dict assembly from the data config."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Optional

from ...config import Config
from ...data.datasets import create_data_dicts_from_paths
from ...data.io import get_vol_shape
from ...utils.path_utils import expand_file_paths
from .patch_geometry import _effective_patch_size, _extract_spatial_shape, _volume_crop

logger = logging.getLogger(__name__)


def _auto_split_data_dicts(cfg: Config) -> tuple[List[dict], List[dict]]:
    """Train/val dicts cut from one training volume (``data.split_enabled``)."""
    logger.info("Using automatic train/val split (DeepEM-style)")

    from ...data.datasets.split import normalize_numpy_pad_mode, split_volume_by_ranges

    if _volume_crop(cfg, "train") is not None or _volume_crop(cfg, "val") is not None:
        raise ValueError(
            "data.split_enabled=True cannot be combined with data.train.crop or data.val.crop."
        )

    train_transpose = list(getattr(cfg.data.data_transform, "train_transpose", None) or [])
    val_transpose = list(getattr(cfg.data.data_transform, "val_transpose", None) or [])
    if train_transpose != val_transpose:
        raise ValueError(
            f"data.split_enabled=True requires matching train_transpose ({train_transpose}) "
            f"and val_transpose ({val_transpose})."
        )

    if not cfg.data.train.image:
        raise ValueError("data.split_enabled=True requires data.train.image to point to a volume.")
    train_image_paths = expand_file_paths(cfg.data.train.image)
    if len(train_image_paths) != 1:
        raise ValueError(
            "data.split_enabled=True supports splitting a single training volume; "
            f"got {len(train_image_paths)} paths: {train_image_paths[:3]}"
        )

    train_image_path = train_image_paths[0]
    raw_shape = get_vol_shape(str(train_image_path))
    volume_shape = _extract_spatial_shape(tuple(raw_shape))
    if train_transpose:
        volume_shape = tuple(volume_shape[a] for a in train_transpose)

    logger.info(f"Volume shape: {volume_shape}")

    # Validate pad mode early and compute explicit non-overlapping intervals
    normalize_numpy_pad_mode(cfg.data.split_pad_mode)
    axis = int(cfg.data.split_axis)
    train_slices, val_slices = split_volume_by_ranges(
        volume_shape=volume_shape,
        train_range=cfg.data.split_train_range,
        val_range=cfg.data.split_val_range,
        axis=axis,
    )

    train_start, train_end = train_slices[axis].start, train_slices[axis].stop
    val_start, val_end = val_slices[axis].start, val_slices[axis].stop

    logger.info(f"Split axis: {axis} ({'Z' if axis == 0 else 'Y' if axis == 1 else 'X'})")
    logger.info(f"Train region: [{train_start}:{train_end}] ({train_end - train_start} slices)")
    logger.info(f"Val region: [{val_start}:{val_end}] ({val_end - val_start} slices)")

    split_pad_target = _effective_patch_size(cfg) if cfg.data.split_pad_val else None
    if split_pad_target is not None:
        logger.info(f"Val padding enabled: target size = {split_pad_target}")

    # Create data dictionaries with split info (including label_aux and mask)
    train_label_paths = expand_file_paths(cfg.data.train.label) if cfg.data.train.label else None
    train_label_aux_paths = (
        expand_file_paths(cfg.data.train.label_aux) if cfg.data.train.label_aux else None
    )
    train_mask_paths = expand_file_paths(cfg.data.train.mask) if cfg.data.train.mask else None

    train_data_dicts = create_data_dicts_from_paths(
        image_paths=[train_image_path],
        label_paths=train_label_paths,
        label_aux_paths=train_label_aux_paths,
        mask_paths=train_mask_paths,
    )

    # Add split metadata to train dict
    train_data_dicts[0]["split_slices"] = train_slices
    train_data_dicts[0]["split_mode"] = "train"

    # Create validation data dicts using same volume
    val_data_dicts = create_data_dicts_from_paths(
        image_paths=[train_image_path],
        label_paths=train_label_paths,
        label_aux_paths=train_label_aux_paths,
        mask_paths=train_mask_paths,
    )

    # Add split metadata to val dict
    val_data_dicts[0]["split_slices"] = val_slices
    val_data_dicts[0]["split_mode"] = "val"
    val_data_dicts[0]["split_pad"] = bool(cfg.data.split_pad_val)
    val_data_dicts[0]["split_pad_mode"] = cfg.data.split_pad_mode
    if split_pad_target is not None:
        val_data_dicts[0]["split_pad_size"] = split_pad_target

    return train_data_dicts, val_data_dicts


def _explicit_data_dicts(
    cfg: Config, dataset_type: Any
) -> tuple[List[dict], Optional[List[dict]], Any]:
    """Train/val dicts from separate train and val paths (or a filename JSON).

    Returns the dataset type as well: an empty/invalid train JSON falls back to
    the volume-based path and resets it to ``None``.
    """
    # Check dataset type to determine how to load data
    if dataset_type == "filename":
        # Check if train_json is empty or doesn't exist
        train_json_empty = False
        if cfg.data.train.json is None or cfg.data.train.json == "":
            train_json_empty = True
        else:
            try:
                import json

                json_path = Path(cfg.data.train.json)
                if not json_path.exists():
                    train_json_empty = True
                else:
                    # Check if JSON file is empty or has no images
                    with open(json_path) as f:
                        json_data = json.load(f)
                    image_files = json_data.get(cfg.data.train.image_key, [])
                    if not image_files:
                        train_json_empty = True
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                train_json_empty = True

        if train_json_empty:
            # Fallback to volume-based dataset when train_json is empty
            logger.warning("Train JSON is empty or invalid, falling back to volume-based dataset")
            logger.warning(f"Train JSON: {cfg.data.train.json}")
            dataset_type = None  # Switch to volume-based
        else:
            # Filename-based dataset: uses JSON file lists
            logger.info("Using filename-based dataset")
            logger.info(f"Train JSON: {cfg.data.train.json}")
            logger.info(f"Image key: {cfg.data.train.image_key}")
            logger.info(f"Label key: {cfg.data.train.label_key}")

            # For filename dataset, we'll create data dicts later in the DataModule
            # Here we just need placeholder dicts
            train_data_dicts = [{"dataset_type": "filename"}]
            val_data_dicts = None  # Handled by train_val_split in DataModule

    if dataset_type != "filename":
        # Standard mode: separate train and val files (supports glob patterns)
        if cfg.data.train.image is None:
            raise ValueError(
                "For volume-based datasets, data.train.image must be specified.\n"
                "Either set data.train.image or use "
                "data.dataset_type='filename' with data.train.json"
            )

        train_image_paths = expand_file_paths(cfg.data.train.image)
        train_label_paths = (
            expand_file_paths(cfg.data.train.label) if cfg.data.train.label else None
        )
        train_mask_paths = expand_file_paths(cfg.data.train.mask) if cfg.data.train.mask else None

        logger.info(f"Training volumes: {len(train_image_paths)} files")
        if len(train_image_paths) <= 5:
            for path in train_image_paths:
                logger.info(f"  - {path}")
        else:
            logger.info(f"  - {train_image_paths[0]}")
            logger.info(f"  - ... ({len(train_image_paths) - 2} more files)")
            logger.info(f"  - {train_image_paths[-1]}")

        if train_mask_paths:
            logger.info(f"Training masks: {len(train_mask_paths)} files")

        # label_aux: already set by early precompute step or explicit config.
        train_label_aux_paths = (
            expand_file_paths(cfg.data.train.label_aux) if cfg.data.train.label_aux else None
        )

        train_data_dicts = create_data_dicts_from_paths(
            image_paths=train_image_paths,
            label_paths=train_label_paths,
            label_aux_paths=train_label_aux_paths,
            mask_paths=train_mask_paths,
        )

        val_data_dicts = None
        if cfg.data.val.image:
            val_image_paths = expand_file_paths(cfg.data.val.image)
            val_label_paths = expand_file_paths(cfg.data.val.label) if cfg.data.val.label else None
            val_mask_paths = expand_file_paths(cfg.data.val.mask) if cfg.data.val.mask else None

            logger.info(f"Validation volumes: {len(val_image_paths)} files")
            if val_mask_paths:
                logger.info(f"Validation masks: {len(val_mask_paths)} files")

            val_label_aux_paths = (
                expand_file_paths(cfg.data.val.label_aux) if cfg.data.val.label_aux else None
            )

            val_data_dicts = create_data_dicts_from_paths(
                image_paths=val_image_paths,
                label_paths=val_label_paths,
                label_aux_paths=val_label_aux_paths,
                mask_paths=val_mask_paths,
            )

    return train_data_dicts, val_data_dicts, dataset_type


def _build_train_val_data_dicts(
    cfg: Config, mode: str, dataset_type: Any
) -> tuple[List[dict], Optional[List[dict]], Any]:
    """Return ``(train_data_dicts, val_data_dicts, dataset_type)`` for ``mode``."""
    # For test/tune modes, skip training data setup entirely
    if mode in ["test", "tune"]:
        train_data_dicts: list[dict] = []
        val_data_dicts = None
    # Check if automatic train/val split is enabled
    elif cfg.data.split_enabled and not cfg.data.val.image:
        train_data_dicts, val_data_dicts = _auto_split_data_dicts(cfg)
    else:
        train_data_dicts, val_data_dicts, dataset_type = _explicit_data_dicts(cfg, dataset_type)
    return train_data_dicts, val_data_dicts, dataset_type


def _build_test_data_dicts(cfg: Config, mode: str) -> Optional[List[dict]]:
    """Test (``mode == "test"``) or tune (``data.val``) data dicts; None in train mode."""
    # Create test data dicts if in test or tune mode
    test_data_dicts = None
    if mode == "test":
        split = cfg.data.test
        split_dataset_type = str(getattr(split, "dataset_type", "") or "").lower()
        # Skip image validation when using decoding.load_prediction_path (decode-only)
        _saved = getattr(getattr(cfg, "decoding", None), "load_prediction_path", "")
        if split_dataset_type == "tile":
            tile_source = split.json or split.image
            if not tile_source:
                raise ValueError(
                    "Tile test mode requires data.test.image or data.test.json to be set."
                )
            logger.info(f"Creating test tile dataset from: {tile_source}")
            test_image_paths = expand_file_paths(tile_source)
        elif not split.image and not _saved:
            raise ValueError(
                "Test mode requires data.test.image to be set.\n"
                f"Current resolved image = {split.image}"
            )
        elif split.image:
            logger.info(f"Creating test dataset from: {split.image}")
            test_image_paths = expand_file_paths(split.image)
        else:
            # Decode-only: derive filename from decoding.load_prediction_path
            pred_stem = Path(_saved).stem if _saved else "decoded"
            test_image_paths = [pred_stem]
            logger.info(f"Decode-only mode: using filename from input_prediction_path: {pred_stem}")

        test_label_paths = expand_file_paths(split.label) if split.label else None
        test_label_aux_paths = expand_file_paths(split.label_aux) if split.label_aux else None
        test_mask_paths = expand_file_paths(split.mask) if split.mask else None
    elif mode == "tune":
        split = cfg.data.val
        split_dataset_type = str(getattr(split, "dataset_type", "") or "").lower()
        if split_dataset_type == "tile":
            tile_source = split.json or split.image
            if not tile_source:
                raise ValueError(
                    "Tile tune mode requires data.val.image or data.val.json to be set."
                )
            logger.info(f"Creating tune tile dataset from: {tile_source}")
            test_image_paths = expand_file_paths(tile_source)
        elif not split.image:
            raise ValueError(
                "Tune mode requires data.val.image to be set.\n"
                f"Current resolved val.image = {getattr(cfg.data.val, 'image', None)}"
            )
        else:
            logger.info(f"Creating tune dataset from: {split.image}")

            # Expand glob patterns for tune data
            test_image_paths = expand_file_paths(split.image)
        test_label_paths = expand_file_paths(split.label) if split.label else None
        test_label_aux_paths = expand_file_paths(split.label_aux) if split.label_aux else None
        test_mask_paths = expand_file_paths(split.mask) if split.mask else None

    # Common printing and data dict creation for test and tune modes
    if mode in ["test", "tune"]:
        mode_label = "Test" if mode == "test" else "Tune"
        logger.info(f"{mode_label} volumes: {len(test_image_paths)} files")
        if len(test_image_paths) <= 5:
            for path in test_image_paths:
                logger.info(f"  - {path}")
        else:
            logger.info(f"  - {test_image_paths[0]}")
            logger.info(f"  - ... ({len(test_image_paths) - 2} more files)")
            logger.info(f"  - {test_image_paths[-1]}")

        if test_mask_paths:
            logger.info(f"{mode_label} masks: {len(test_mask_paths)} files")

        test_data_dicts = create_data_dicts_from_paths(
            image_paths=test_image_paths,
            label_paths=test_label_paths,
            label_aux_paths=test_label_aux_paths,
            mask_paths=test_mask_paths,
        )
        logger.info(f"{mode_label} dataset size: {len(test_data_dicts)}")

    return test_data_dicts
