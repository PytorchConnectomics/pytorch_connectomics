"""DataModule factory functions for Lightning training."""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

from ...config import Config
from ...data.augmentation.build import (
    build_test_transforms,
    build_train_transforms,
    build_val_transforms,
)
from ...utils.monai_compat import Compose, require_monai, require_optional_packages
from .aux_precompute import _populate_split_label_aux_if_needed
from .data import ConnectomicsDataModule, SimpleDataModule
from .data_builders import (
    _build_filename_datamodule,
    _build_lazy_datamodule,
    _build_preloaded_datamodule,
    _build_standard_datamodule,
    _compute_iter_num,
)
from .demo_data import _maybe_download_tutorial_data, _maybe_prepare_random_data
from .patch_geometry import _validate_read_downscale, _validate_read_stride
from .split_wiring import _build_test_data_dicts, _build_train_val_data_dicts

logger = logging.getLogger(__name__)


def _estimate_num_batches(datamodule: Any, split: str) -> Optional[int]:
    """Estimate batch count for startup logging without constructing throwaway DataLoaders."""
    if isinstance(datamodule, SimpleDataModule):
        loader = getattr(datamodule, f"_{split}", None)
        if loader is None:
            return None
        return len(loader)
    if isinstance(datamodule, ConnectomicsDataModule):
        dataset = getattr(datamodule, f"{split}_dataset", None)
        if dataset is None:
            return None
        batch_size = max(1, int(getattr(datamodule, "batch_size", 1) or 1))
        return int(math.ceil(len(dataset) / batch_size))
    return None


def _dataset_type_for_mode(cfg: Config, mode: str) -> str | None:
    if mode == "test":
        return (
            getattr(cfg.data.test, "dataset_type", None)
            or getattr(cfg.data.train, "dataset_type", None)
            or getattr(cfg.data.val, "dataset_type", None)
        )
    if mode in ("val", "tune"):
        return getattr(cfg.data.val, "dataset_type", None) or getattr(
            cfg.data.train, "dataset_type", None
        )
    return getattr(cfg.data.train, "dataset_type", None) or getattr(
        cfg.data.val, "dataset_type", None
    )


def create_datamodule(
    cfg: Config, mode: str = "train", fast_dev_run: bool = False
) -> ConnectomicsDataModule:
    """
    Create Lightning DataModule from config.

    Args:
        cfg: Config object
        mode: 'train', 'test', or 'tune'
        fast_dev_run: If True, config overrides have already been applied in setup_config()

    Returns:
        ConnectomicsDataModule instance
    """
    logger.info("Creating datasets...")
    # read_downscale is a train-time read optimization; validate the resize
    # guard before any dataset is constructed so a misconfig fails loudly/early.
    if mode == "train":
        _validate_read_downscale(cfg)
    _maybe_prepare_random_data(cfg, mode)

    # Auto-download tutorial data if missing
    _maybe_download_tutorial_data(cfg, mode)

    # Check dataset type early
    dataset_type = _dataset_type_for_mode(cfg, mode)
    dataset_type_name = str(dataset_type).lower() if dataset_type else None

    from ...data.augmentation.native_adapter import (
        is_native_augmentation_backend,
        validate_native_backend_config,
    )

    if dataset_type_name == "filename":
        require_monai("dataset_type='filename'")
    native = mode == "train" and is_native_augmentation_backend(cfg)
    if mode == "train" and not native:
        require_monai("data.augmentation.backend='monai' (switch to 'native' for native loaders)")
    if cfg.data.nnunet_preprocessing.enabled:
        require_optional_packages("nnunet_preprocessing", [("scipy", "scipy")])

    # Auto-precompute label_aux (skeleton/SDT) before building transforms so the
    # active splits include label_aux in their load/crop pipeline.
    if mode == "train":
        _populate_split_label_aux_if_needed(cfg, "train")
        _populate_split_label_aux_if_needed(cfg, "val")

    # Reject unsupported dataset backends early when volumetric split is enabled.
    if mode == "train" and cfg.data.split_enabled and dataset_type_name in {"filename", "tile"}:
        raise ValueError(
            f"data.split_enabled=True is not supported for dataset_type={dataset_type_name!r}. "
            "Use a volume dataset or disable data.split_enabled."
        )

    train_data_dicts, val_data_dicts, dataset_type = _build_train_val_data_dicts(
        cfg, mode, dataset_type
    )

    # Create test data dicts if in test or tune mode
    test_data_dicts = _build_test_data_dicts(cfg, mode)

    if mode == "train":
        logger.info(f"Train dataset size: {len(train_data_dicts)}")
        if val_data_dicts:
            logger.info(f"Val dataset size: {len(val_data_dicts)}")

    iter_num = _compute_iter_num(cfg, mode, dataset_type, train_data_dicts)

    # Create DataModule
    logger.info("Creating data loaders...")

    # For test/tune modes, disable iter_num (process full volumes once)
    if mode in ["test", "tune"]:
        iter_num_for_dataset: int | None = -1  # Process full volumes without random sampling
    else:
        iter_num_for_dataset = iter_num

    # system/data are already mode-resolved via section merging in setup_config.
    batch_size = cfg.data.dataloader.batch_size
    num_workers = cfg.system.num_workers
    persistent_workers_cfg = bool(cfg.data.dataloader.persistent_workers)
    logger.info(f"Using runtime settings: batch_size={batch_size}, num_workers={num_workers}")

    # Explicit preload settings (no legacy fallback).
    train_preload_cfg = cfg.data.dataloader.use_preloaded_cache_train
    val_preload_cfg = cfg.data.dataloader.use_preloaded_cache_val

    # Use optimized pre-loaded cache for train dataset when iter_num > 0.
    use_preloaded = (
        train_preload_cfg
        and iter_num is not None
        and iter_num > 0
        and mode == "train"
        and dataset_type != "filename"
    )
    use_lazy_zarr = (
        cfg.data.dataloader.use_lazy_zarr
        and iter_num is not None
        and iter_num > 0
        and mode == "train"
        and dataset_type != "filename"
    )
    use_lazy_h5 = (
        cfg.data.dataloader.use_lazy_h5
        and iter_num is not None
        and iter_num > 0
        and mode == "train"
        and dataset_type != "filename"
    )
    if use_lazy_zarr and use_lazy_h5:
        raise ValueError("data.dataloader.use_lazy_zarr and use_lazy_h5 are mutually exclusive.")
    read_stride = _validate_read_stride(cfg, bool(use_lazy_zarr and not use_preloaded))
    lazy_extra = {"read_stride": read_stride} if any(s != 1 for s in read_stride) else {}

    if native:
        if use_preloaded:
            selected_loader = "preloaded"
        elif use_lazy_zarr:
            selected_loader = "lazy_zarr"
        elif use_lazy_h5:
            selected_loader = "lazy_h5"
        elif dataset_type == "filename":
            selected_loader = "filename"
        else:
            selected_loader = "standard"
        validate_native_backend_config(cfg, loader_kind=selected_loader)

    # Build transforms
    train_transforms = (
        build_train_transforms(cfg) if mode == "train" and not native else Compose([])
    )
    val_transforms = (
        build_val_transforms(cfg)
        if mode == "val" or (mode == "train" and (val_data_dicts or dataset_type == "filename"))
        else Compose([])
    )
    dataloader_cfg = cfg.data.dataloader
    lazy_test_inference = bool(
        mode in ["test", "tune"]
        and (
            getattr(dataloader_cfg, "use_lazy_zarr", False)
            or getattr(dataloader_cfg, "use_lazy_h5", False)
            or dataset_type_name == "tile"
        )
    )
    if lazy_test_inference:
        test_transforms = Compose([])
        logger.info(
            "Lazy sliding-window inference enabled for %s mode: test volumes will stay on disk "
            "and be read ROI-by-ROI during inference.",
            mode,
        )
    else:
        test_transforms = (
            build_test_transforms(cfg, mode=mode) if mode in ["test", "tune"] else val_transforms
        )

    logger.info(f"Train transforms: {len(train_transforms.transforms)} steps")
    logger.info(f"Val transforms: {len(val_transforms.transforms)} steps")
    if mode in ["test", "tune"]:
        logger.info(
            f"Test transforms: {len(test_transforms.transforms)} steps (no sliding-window crop)"
        )

    if use_preloaded:
        datamodule = _build_preloaded_datamodule(
            cfg,
            train_data_dicts,
            val_data_dicts,
            val_transforms,
            iter_num=iter_num,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers_cfg=persistent_workers_cfg,
            train_preload_cfg=train_preload_cfg,
            val_preload_cfg=val_preload_cfg,
        )
    elif use_lazy_zarr or use_lazy_h5:
        datamodule = _build_lazy_datamodule(
            cfg,
            train_data_dicts,
            val_data_dicts,
            iter_num=iter_num,
            use_lazy_h5=use_lazy_h5,
            lazy_extra=lazy_extra,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers_cfg=persistent_workers_cfg,
        )
    elif dataset_type == "filename":
        datamodule = _build_filename_datamodule(
            cfg,
            train_transforms,
            val_transforms,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers_cfg=persistent_workers_cfg,
        )
    else:
        datamodule = _build_standard_datamodule(
            cfg,
            mode,
            train_data_dicts,
            val_data_dicts,
            test_data_dicts,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_transforms=test_transforms,
            iter_num_for_dataset=iter_num_for_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers_cfg=persistent_workers_cfg,
        )

    # Print dataset info based on mode without constructing throwaway DataLoaders
    if mode == "train":
        train_batches = _estimate_num_batches(datamodule, "train")
        if train_batches is not None:
            logger.info(f"Train batches: {train_batches}")
        if val_data_dicts:
            val_batches = _estimate_num_batches(datamodule, "val")
            if val_batches is not None:
                logger.info(f"Val batches: {val_batches}")
    elif mode in ["test", "tune"]:
        test_batches = _estimate_num_batches(datamodule, "test")
        if test_batches is not None:
            logger.info(f"Test batches: {test_batches}")

    return datamodule


__all__ = ["create_datamodule"]
