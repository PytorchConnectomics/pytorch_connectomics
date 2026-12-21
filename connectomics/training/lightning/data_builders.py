"""Dataset / datamodule construction for each data backend, plus epoch-length sizing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Optional

from connectomics.utils.monai_compat import Compose

from ...config import Config
from ...data.augmentation.build import build_train_transforms, build_val_transforms
from ...data.io import get_vol_shape
from .data import (
    ConnectomicsDataModule,
    SimpleDataModule,
    collate_dict,
    connectomics_worker_init_fn,
)
from .patch_geometry import (
    _apply_split_slices_to_shape,
    _effective_patch_size,
    _extract_spatial_shape,
    _read_patch_size,
    _volume_crop,
)

logger = logging.getLogger(__name__)


def _validation_dataset_mode(cfg: Config) -> str:
    return "train" if bool(getattr(cfg.data.dataloader, "val_random_sampling", False)) else "val"


def _calculate_validation_steps_per_epoch(
    val_data_dicts: List[dict],
    patch_size: tuple[int, ...],
    min_steps: int = 50,
    max_steps: Optional[int] = 200,
    default_steps: int = 100,
    fallback_volume_shape: Optional[tuple[int, int, int]] = None,
    return_default_on_error: bool = True,
) -> int:
    """
    Calculate validation steps per epoch based on validation volume size and patch size.

    Args:
        val_data_dicts: Validation data dictionaries
        patch_size: Patch size (D, H, W)
        min_steps: Minimum steps per epoch
        max_steps: Maximum steps per epoch
        default_steps: Default steps per epoch when calculation fails
        fallback_volume_shape: Volume shape fallback for unknown file formats
        return_default_on_error: Return default_steps on errors instead of raising

    Returns:
        Calculated validation steps per epoch
    """
    try:
        # Get first validation volume size
        img_path = Path(val_data_dicts[0]["image"])

        # Load volume to get shape (get_vol_shape handles all supported formats)
        supported_suffixes = {".nii", ".gz", ".h5", ".hdf5", ".tif", ".tiff", ".zarr"}
        img_path_str = str(val_data_dicts[0]["image"])
        if img_path.suffix in supported_suffixes or ".zarr" in img_path_str:
            vol_shape = get_vol_shape(img_path_str)
        elif fallback_volume_shape is not None:
            vol_shape = fallback_volume_shape
        else:
            # Unknown format, use default
            logger.warning(
                f"Unknown file format {img_path.suffix}, "
                f"using default validation steps={default_steps}"
            )
            return default_steps

        # Handle channel dimension and optional volumetric split slices
        vol_shape = _extract_spatial_shape(tuple(vol_shape))
        vol_shape = _apply_split_slices_to_shape(vol_shape, val_data_dicts[0].get("split_slices"))

        # Calculate number of possible patches (with 50% overlap)
        stride = tuple(p // 2 for p in patch_size)  # 50% overlap
        num_patches_per_dim = [
            max(1, (vol_shape[i] - patch_size[i]) // stride[i] + 1) for i in range(3)
        ]
        total_possible_patches = (
            num_patches_per_dim[0] * num_patches_per_dim[1] * num_patches_per_dim[2]
        )

        # Calculate validation steps as a fraction of possible patches
        val_steps = int(total_possible_patches * 0.075)  # 7.5% of possible patches
        val_steps = max(min_steps, val_steps)
        if max_steps is not None:
            val_steps = min(max_steps, val_steps)

        logger.info(f"Validation volume shape: {vol_shape}")
        logger.info(f"Patch size: {patch_size}")
        logger.info(f"Stride (50% overlap): {stride}")
        logger.info(f"Possible patches per dim: {num_patches_per_dim}")
        logger.info(f"Total possible patches: {total_possible_patches}")
        logger.info(f"Using 7.5% of patches: {val_steps}")

        return val_steps

    except Exception as e:
        if not return_default_on_error:
            raise
        logger.warning(f"Error calculating validation steps: {e}")
        logger.info(f"Using default validation steps={default_steps}")
        return default_steps


def _compute_iter_num(
    cfg: Config, mode: str, dataset_type: Any, train_data_dicts: List[dict]
) -> Optional[int]:
    """Per-epoch training sample count for the dataset (None outside train mode)."""
    # Auto-compute iter_num from volume size if not specified (only for training).
    # IMPORTANT: cfg.optimization.n_steps_per_epoch is interpreted as optimizer steps/epoch.
    # Dataset iter_num is sample-count based, so we convert steps -> samples.
    iter_num = None
    if mode == "train":
        iter_num_cfg = cfg.optimization.n_steps_per_epoch
        if iter_num_cfg > 0:
            # Convert requested steps/epoch to per-epoch sample count expected by datasets.
            # Account for per-device batch size, number of training devices, and
            # gradient accumulation (each optimizer step consumes accumulate_grad_batches
            # dataloader batches).
            num_devices = cfg.system.num_gpus if cfg.system.num_gpus > 0 else 1
            accumulate = max(1, int(cfg.optimization.accumulate_grad_batches))
            iter_num = int(iter_num_cfg * cfg.data.dataloader.batch_size * num_devices * accumulate)
            logger.info(
                f"Requested n_steps_per_epoch={iter_num_cfg} steps -> "
                f"dataset samples={iter_num} "
                f"(batch_size={cfg.data.dataloader.batch_size}, devices={num_devices}, "
                f"accumulate_grad_batches={accumulate})"
            )
        elif iter_num_cfg == -1 and dataset_type != "filename":
            # For filename datasets, iter_num is determined by the number of files
            logger.info("Auto-computing iter_num from volume size...")

            from ...data.datasets.sampling import compute_total_samples

            # Get volume sizes
            volume_sizes = []
            for data_dict in train_data_dicts:
                vol_shape = _extract_spatial_shape(tuple(get_vol_shape(str(data_dict["image"]))))
                vol_shape = _apply_split_slices_to_shape(vol_shape, data_dict.get("split_slices"))
                volume_sizes.append(vol_shape)

            # Compute total possible samples
            total_samples, samples_per_vol = compute_total_samples(
                volume_sizes=volume_sizes,
                patch_size=_effective_patch_size(cfg),
                stride=tuple(cfg.data.data_transform.stride),
            )

            iter_num = total_samples
            logger.info(f"Volume sizes: {volume_sizes}")
            logger.info(f"Patch size: {cfg.data.dataloader.patch_size}")
            logger.info(f"Stride: {cfg.data.data_transform.stride}")
            logger.info(f"Samples per volume: {samples_per_vol}")
            logger.info(f"Total possible samples (iter_num): {iter_num:,}")
            # Approximate optimizer steps/epoch for informational logging.
            num_devices = cfg.system.num_gpus if cfg.system.num_gpus > 0 else 1
            accumulate = max(1, int(cfg.optimization.accumulate_grad_batches))
            denom = max(1, cfg.data.dataloader.batch_size * num_devices * accumulate)
            logger.info(f"Approx optimizer steps per epoch: {iter_num // denom:,}")
        elif iter_num_cfg == -1 and dataset_type == "filename":
            # For filename datasets, iter_num will be determined by dataset length
            logger.info("Filename dataset: iter_num will be determined by number of files in JSON")

    return iter_num


def _build_preloaded_datamodule(
    cfg: Config,
    train_data_dicts: List[dict],
    val_data_dicts: Optional[List[dict]],
    val_transforms: Compose,
    *,
    iter_num: Optional[int],
    batch_size: int,
    num_workers: int,
    persistent_workers_cfg: bool,
    train_preload_cfg: bool,
    val_preload_cfg: bool,
) -> SimpleDataModule:
    """Pre-loaded volume cache: volumes load once, crops are taken in memory."""
    logger.info("Using pre-loaded volume cache (loads once, crops in memory)")
    from torch.utils.data import DataLoader

    from ...data.datasets.dataset_volume_cached import CachedVolumeDataset

    def _build_preloaded_nnunet_preprocess(split: str):
        nnunet_pre_cfg = getattr(cfg.data, "nnunet_preprocessing", None)
        if not bool(getattr(nnunet_pre_cfg, "enabled", False)):
            return None

        if split == "val":
            source_spacing = getattr(cfg.data.val, "resolution", None) or getattr(
                cfg.data.train, "resolution", None
            )
        else:
            source_spacing = getattr(cfg.data.train, "resolution", None)
        source_spacing = getattr(nnunet_pre_cfg, "source_spacing", None) or source_spacing

        logger.info(f"Applying nnU-Net preprocessing before caching ({split})")
        from connectomics.utils.monai_compat import require_optional_packages

        require_optional_packages("nnunet_preprocessing", [("scipy", "scipy")])
        from ...data.processing.nnunet_preprocess import NNUNetPreprocessd

        return NNUNetPreprocessd(
            keys=["image", "label", "mask"],
            image_key="image",
            enabled=True,
            crop_to_nonzero=getattr(nnunet_pre_cfg, "crop_to_nonzero", True),
            source_spacing=source_spacing,
            target_spacing=getattr(nnunet_pre_cfg, "target_spacing", None),
            normalization=getattr(nnunet_pre_cfg, "normalization", "zscore"),
            normalization_use_nonzero_mask=getattr(
                nnunet_pre_cfg, "normalization_use_nonzero_mask", True
            ),
            clip_percentile_low=getattr(nnunet_pre_cfg, "clip_percentile_low", 0.0),
            clip_percentile_high=getattr(nnunet_pre_cfg, "clip_percentile_high", 1.0),
            force_separate_z=getattr(nnunet_pre_cfg, "force_separate_z", None),
            anisotropy_threshold=getattr(nnunet_pre_cfg, "anisotropy_threshold", 3.0),
            image_order=getattr(nnunet_pre_cfg, "image_order", 3),
            label_order=getattr(nnunet_pre_cfg, "label_order", 0),
            order_z=getattr(nnunet_pre_cfg, "order_z", 0),
            allow_missing_keys=True,
        )

    # Build transforms without loading/cropping (handled by dataset)
    from ...data.augmentation.native_adapter import (
        build_native_gpu_pipeline,
        is_native_augmentation_backend,
    )

    train_patch_size = _read_patch_size(cfg)
    use_native_backend = is_native_augmentation_backend(cfg)
    if use_native_backend:
        native_pipeline = build_native_gpu_pipeline(cfg, loader_kind="preloaded")
        train_patch_size = native_pipeline.expanded_patch_size()
        augment_only_transforms: Any = native_pipeline.cpu_sample_transform
        logger.info(
            "Using native GPU-first augmentation backend: CPU workers crop %s -> GPU aug to %s (effective %s)",
            train_patch_size,
            native_pipeline.out_shape,
            native_pipeline.effective_shape,
        )
    else:
        augment_only_transforms = build_train_transforms(cfg, skip_loading=True)
    train_pre_cache_transforms = _build_preloaded_nnunet_preprocess("train")

    # Get padding parameters from data_transform config
    pad_size = cfg.data.data_transform.pad_size
    pad_mode = cfg.data.data_transform.pad_mode

    # Create optimized cached datasets
    assert iter_num is not None
    train_split_slices = train_data_dicts[0].get("split_slices") if train_data_dicts else None
    train_dataset = CachedVolumeDataset(
        image_paths=[d["image"] for d in train_data_dicts],
        label_paths=[d.get("label") for d in train_data_dicts],
        label_aux_paths=(
            [d.get("label_aux") for d in train_data_dicts]
            if any(d.get("label_aux") for d in train_data_dicts)
            else None
        ),
        mask_paths=[d.get("mask") for d in train_data_dicts],
        patch_size=train_patch_size,
        iter_num=int(iter_num),
        transforms=augment_only_transforms,
        pre_cache_transforms=train_pre_cache_transforms,
        mode="train",
        pad_size=tuple(pad_size) if pad_size else None,
        pad_mode=pad_mode,
        max_attempts=cfg.data.dataloader.cached_sampling_max_attempts,
        foreground_threshold=cfg.data.dataloader.cached_sampling_foreground_threshold,
        crop_to_nonzero_mask=cfg.data.dataloader.cached_sampling_crop_to_nonzero_mask,
        sample_nonzero_mask=cfg.data.dataloader.cached_sampling_sample_nonzero_mask,
        volume_crop=_volume_crop(cfg, "train"),
        split_slices=train_split_slices,
        label_pad_value=-1 if use_native_backend else None,
    )

    preloaded_num_workers = num_workers
    logger.info(f"Using {preloaded_num_workers} workers")

    # Create simple dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,  # Already random
        num_workers=preloaded_num_workers,
        pin_memory=cfg.data.dataloader.pin_memory,
        persistent_workers=persistent_workers_cfg and preloaded_num_workers > 0,
        worker_init_fn=(connectomics_worker_init_fn if preloaded_num_workers > 0 else None),
    )

    logger.info(f"Preload policy: train={train_preload_cfg}, val={val_preload_cfg}")

    # Create validation dataset and loader if validation data exists
    val_loader = None
    if val_data_dicts and len(val_data_dicts) > 0:
        if val_preload_cfg:
            logger.info("Creating validation dataset with pre-loaded cache...")
        else:
            logger.info("Creating validation dataset without pre-loaded cache...")

        # Build validation transforms (no augmentation, only normalization)
        val_only_transforms = build_val_transforms(cfg, skip_loading=True)
        val_pre_cache_transforms = _build_preloaded_nnunet_preprocess("val")

        # Get validation steps/epoch (auto-calculate if not specified)
        val_steps_per_epoch = cfg.optimization.val_steps_per_epoch

        if val_steps_per_epoch is None:
            # Auto-calculate validation steps from volume size
            logger.info("Auto-calculating validation steps from volume size...")
            val_steps_per_epoch = _calculate_validation_steps_per_epoch(
                val_data_dicts=val_data_dicts,
                patch_size=_effective_patch_size(cfg),
                min_steps=1,
                max_steps=None,
                default_steps=100,
                fallback_volume_shape=(100, 4096, 4096),
                return_default_on_error=False,
            )
            logger.info(f"Validation steps: {val_steps_per_epoch} (auto-calculated)")

        # Create validation dataset
        if val_preload_cfg:
            val_split_slices = val_data_dicts[0].get("split_slices")
            val_split_pad = bool(val_data_dicts[0].get("split_pad", False))
            val_split_pad_mode = val_data_dicts[0].get("split_pad_mode", pad_mode)
            val_dataset = CachedVolumeDataset(
                image_paths=[d["image"] for d in val_data_dicts],
                label_paths=[d.get("label") for d in val_data_dicts],
                label_aux_paths=(
                    [d.get("label_aux") for d in val_data_dicts]
                    if any(d.get("label_aux") for d in val_data_dicts)
                    else None
                ),
                mask_paths=[d.get("mask") for d in val_data_dicts],
                patch_size=_read_patch_size(cfg),
                iter_num=val_steps_per_epoch,
                transforms=val_only_transforms,
                pre_cache_transforms=val_pre_cache_transforms,
                mode=_validation_dataset_mode(cfg),
                pad_size=tuple(pad_size) if pad_size else None,
                pad_mode=pad_mode,
                max_attempts=cfg.data.dataloader.cached_sampling_max_attempts,
                foreground_threshold=cfg.data.dataloader.cached_sampling_foreground_threshold,
                crop_to_nonzero_mask=cfg.data.dataloader.cached_sampling_crop_to_nonzero_mask,
                sample_nonzero_mask=cfg.data.dataloader.cached_sampling_sample_nonzero_mask,
                volume_crop=_volume_crop(cfg, "val"),
                split_slices=val_split_slices,
                split_pad=val_split_pad,
                split_pad_mode=val_split_pad_mode,
            )
        else:
            from connectomics.utils.monai_compat import CacheDataset, Dataset

            from .data import _IterNumDataset

            use_cache = cfg.data.dataloader.use_cache
            if use_cache:
                val_dataset = CacheDataset(
                    data=val_data_dicts,
                    transform=val_transforms,
                    cache_rate=cfg.data.dataloader.cache_rate,
                )
            else:
                val_dataset = Dataset(
                    data=val_data_dicts,
                    transform=val_transforms,
                )

            if val_steps_per_epoch and val_steps_per_epoch > 0:
                val_dataset = _IterNumDataset(val_dataset, val_steps_per_epoch)

        # Create validation dataloader
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=preloaded_num_workers,
            pin_memory=cfg.data.dataloader.pin_memory,
            persistent_workers=persistent_workers_cfg and preloaded_num_workers > 0,
            worker_init_fn=(connectomics_worker_init_fn if preloaded_num_workers > 0 else None),
            collate_fn=None if val_preload_cfg else collate_dict,
        )
        logger.info(f"Validation dataloader created with {val_steps_per_epoch} steps")

    return SimpleDataModule(train_loader, val_loader)


def _build_lazy_datamodule(
    cfg: Config,
    train_data_dicts: List[dict],
    val_data_dicts: Optional[List[dict]],
    *,
    iter_num: Optional[int],
    use_lazy_h5: bool,
    lazy_extra: dict,
    batch_size: int,
    num_workers: int,
    persistent_workers_cfg: bool,
) -> SimpleDataModule:
    """Lazy zarr/h5 volumes: handles stay open, only sampled patches are read."""
    # Lazy crop loading: keep volume handles open, read only sampled patches.
    if use_lazy_h5:
        from ...data.datasets.dataset_volume_h5_lazy import LazyH5VolumeDataset

        LazyDatasetCls = LazyH5VolumeDataset
        backend_name = "h5"
        flag_name = "use_lazy_h5"

        def _path_ok(p) -> bool:
            s = str(p)
            return ".h5" in s or ".hdf5" in s

    else:
        from ...data.datasets.dataset_volume_zarr_lazy import LazyZarrVolumeDataset

        LazyDatasetCls = LazyZarrVolumeDataset
        backend_name = "zarr"
        flag_name = "use_lazy_zarr"

        def _path_ok(p) -> bool:
            return ".zarr" in str(p)

    train_images = [d["image"] for d in train_data_dicts]
    train_labels = [d.get("label") for d in train_data_dicts]
    train_label_auxs = [d.get("label_aux") for d in train_data_dicts]
    train_masks = [d.get("mask") for d in train_data_dicts]
    if not all(_path_ok(p) for p in train_images):
        raise ValueError(
            f"data.{flag_name}=true requires {backend_name} image paths. Got: {train_images[:3]}"
        )

    logger.info("Using lazy %s volume loading (crop-on-read, no full preload)", backend_name)
    from torch.utils.data import DataLoader

    from ...data.augmentation.native_adapter import (
        build_native_gpu_pipeline,
        is_native_augmentation_backend,
    )

    lazy_train_patch_size = _read_patch_size(cfg)
    use_native_backend = is_native_augmentation_backend(cfg)
    if use_native_backend:
        loader_kind = "lazy_h5" if use_lazy_h5 else "lazy_zarr"
        native_pipeline = build_native_gpu_pipeline(cfg, loader_kind=loader_kind)
        lazy_train_patch_size = native_pipeline.expanded_patch_size()
        train_transforms_lazy: Any = native_pipeline.cpu_sample_transform
        logger.info(
            "Using native GPU-first augmentation backend (lazy %s): CPU workers crop %s -> GPU aug to %s (effective %s)",
            backend_name,
            lazy_train_patch_size,
            native_pipeline.out_shape,
            native_pipeline.effective_shape,
        )
    else:
        train_transforms_lazy = build_train_transforms(cfg, skip_loading=True)
    train_split_slices = train_data_dicts[0].get("split_slices") if train_data_dicts else None

    train_dataset = LazyDatasetCls(
        image_paths=train_images,
        label_paths=None if all(p is None for p in train_labels) else train_labels,
        label_aux_paths=None if all(p is None for p in train_label_auxs) else train_label_auxs,
        mask_paths=None if all(p is None for p in train_masks) else train_masks,
        patch_size=lazy_train_patch_size,
        iter_num=iter_num,
        transforms=train_transforms_lazy,
        mode="train",
        max_attempts=cfg.data.dataloader.cached_sampling_max_attempts,
        foreground_threshold=cfg.data.dataloader.cached_sampling_foreground_threshold,
        transpose_axes=(
            cfg.data.data_transform.train_transpose
            if cfg.data.data_transform.train_transpose
            else None
        ),
        split_slices=train_split_slices,
        volume_crop=_volume_crop(cfg, "train"),
        label_pad_value=-1 if use_native_backend else None,
        **lazy_extra,
    )

    lazy_num_workers = num_workers
    logger.info(f"Using {lazy_num_workers} workers")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=lazy_num_workers,
        pin_memory=cfg.data.dataloader.pin_memory,
        persistent_workers=persistent_workers_cfg and lazy_num_workers > 0,
        worker_init_fn=(connectomics_worker_init_fn if lazy_num_workers > 0 else None),
    )

    val_loader = None
    if val_data_dicts and len(val_data_dicts) > 0:
        val_images = [d["image"] for d in val_data_dicts]
        val_labels = [d.get("label") for d in val_data_dicts]
        val_label_aux = [d.get("label_aux") for d in val_data_dicts]
        val_masks = [d.get("mask") for d in val_data_dicts]
        if not all(_path_ok(p) for p in val_images):
            raise ValueError(f"data.{flag_name}=true requires {backend_name} val image paths.")

        val_transforms_lazy = build_val_transforms(cfg, skip_loading=True)
        val_steps_per_epoch = cfg.optimization.val_steps_per_epoch
        if val_steps_per_epoch is None:
            logger.info("Auto-calculating validation steps from volume size...")
            val_steps_per_epoch = _calculate_validation_steps_per_epoch(
                val_data_dicts=val_data_dicts,
                patch_size=_effective_patch_size(cfg),
                min_steps=50,
                max_steps=200,
            )
            logger.info(f"Validation steps: {val_steps_per_epoch} (auto-calculated)")

        val_split_slices = val_data_dicts[0].get("split_slices")
        val_split_pad = bool(val_data_dicts[0].get("split_pad", False))
        val_split_pad_mode = val_data_dicts[0].get("split_pad_mode", "reflect")
        val_dataset = LazyDatasetCls(
            image_paths=val_images,
            label_paths=None if all(p is None for p in val_labels) else val_labels,
            label_aux_paths=None if all(p is None for p in val_label_aux) else val_label_aux,
            mask_paths=None if all(p is None for p in val_masks) else val_masks,
            patch_size=_read_patch_size(cfg),
            iter_num=val_steps_per_epoch,
            transforms=val_transforms_lazy,
            mode=_validation_dataset_mode(cfg),
            max_attempts=cfg.data.dataloader.cached_sampling_max_attempts,
            foreground_threshold=cfg.data.dataloader.cached_sampling_foreground_threshold,
            transpose_axes=(
                cfg.data.data_transform.val_transpose
                if cfg.data.data_transform.val_transpose
                else None
            ),
            split_slices=val_split_slices,
            split_pad=val_split_pad,
            split_pad_mode=val_split_pad_mode,
            volume_crop=_volume_crop(cfg, "val"),
            **lazy_extra,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=lazy_num_workers,
            pin_memory=cfg.data.dataloader.pin_memory,
            persistent_workers=persistent_workers_cfg and lazy_num_workers > 0,
            worker_init_fn=(connectomics_worker_init_fn if lazy_num_workers > 0 else None),
        )
        logger.info(f"Validation dataloader created with {val_steps_per_epoch} steps")

    return SimpleDataModule(train_loader, val_loader)


def _build_filename_datamodule(
    cfg: Config,
    train_transforms: Compose,
    val_transforms: Compose,
    *,
    batch_size: int,
    num_workers: int,
    persistent_workers_cfg: bool,
) -> SimpleDataModule:
    """Filename-based dataset built from a JSON file list."""
    # Filename-based dataset using JSON file lists
    logger.info("Creating filename-based datamodule...")
    from torch.utils.data import DataLoader

    from ...data.datasets.dataset_filename import create_filename_datasets

    # Create train and val datasets from JSON
    if cfg.data.train.json is None:
        raise ValueError("dataset_type=filename requires data.train.json")
    train_dataset, val_dataset = create_filename_datasets(
        json_path=cfg.data.train.json,
        train_transforms=train_transforms,
        val_transforms=val_transforms,
        train_val_split=cfg.data.train.split_ratio if cfg.data.train.split_ratio else 0.9,
        random_seed=cfg.system.seed,
        images_key=cfg.data.train.image_key,
        labels_key=cfg.data.train.label_key,
        use_labels=True,
    )

    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Val dataset size: {len(val_dataset)}")

    # Build DataLoaders and wrap with SimpleDataModule
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=cfg.data.dataloader.pin_memory,
        persistent_workers=persistent_workers_cfg and num_workers > 0,
        worker_init_fn=(connectomics_worker_init_fn if num_workers > 0 else None),
    )

    val_loader = None
    if val_dataset is not None and len(val_dataset) > 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=cfg.data.dataloader.pin_memory,
            persistent_workers=persistent_workers_cfg and num_workers > 0,
            worker_init_fn=(connectomics_worker_init_fn if num_workers > 0 else None),
        )

    return SimpleDataModule(train_loader, val_loader)


def _build_standard_datamodule(
    cfg: Config,
    mode: str,
    train_data_dicts: List[dict],
    val_data_dicts: Optional[List[dict]],
    test_data_dicts: Optional[List[dict]],
    *,
    train_transforms: Compose,
    val_transforms: Compose,
    test_transforms: Compose,
    iter_num_for_dataset: Optional[int],
    batch_size: int,
    num_workers: int,
    persistent_workers_cfg: bool,
) -> ConnectomicsDataModule:
    """Standard ``ConnectomicsDataModule`` (train, and whole-volume test/tune)."""
    # Standard data module
    # Disable caching for test/tune modes to avoid issues with partial cache returning 0 length
    use_cache = cfg.data.dataloader.use_cache and mode == "train"
    tta_cfg = getattr(getattr(cfg, "inference", None), "test_time_augmentation", None)
    sliding_cfg = getattr(getattr(cfg, "inference", None), "window", None)
    inference_cfg = getattr(cfg, "inference", None)
    execution_cfg = getattr(inference_cfg, "execution", None)
    chunking_cfg = getattr(inference_cfg, "chunking", None)
    distributed_tta_sharding = bool(
        mode in ["test", "tune"]
        and tta_cfg is not None
        and getattr(tta_cfg, "enabled", False)
        and getattr(tta_cfg, "distributed_sharding", False)
    )
    distributed_window_sharding = bool(
        mode in ["test", "tune"]
        and sliding_cfg is not None
        and getattr(sliding_cfg, "distributed_sharding", False)
        and (
            getattr(cfg.data.dataloader, "use_lazy_zarr", False)
            or getattr(cfg.data.dataloader, "use_lazy_h5", False)
        )
    )
    distributed_chunked_raw_sharding = bool(
        mode in ["test", "tune"]
        and test_data_dicts is not None
        and len(test_data_dicts) == 1
        and (
            str(getattr(execution_cfg, "strategy", "whole_volume")).lower() == "chunked"
            or getattr(chunking_cfg, "enabled", False)
        )
        and str(getattr(chunking_cfg, "output_mode", "decoded")).lower() == "raw_prediction"
    )

    if mode in ["test", "tune"] and cfg.data.dataloader.use_cache:
        logger.warning("Caching disabled for test/tune mode (incompatible with partial cache)")

    # Note: transpose_axes handled in transform builders (build_train/val/test_transforms)
    # They embed the transpose in LoadVolumed, so no need to pass it here

    # Get validation steps/epoch (separate from training n_steps_per_epoch)
    val_steps_per_epoch = cfg.optimization.val_steps_per_epoch
    if val_steps_per_epoch is None and val_data_dicts:
        # Auto-calculate validation steps based on volume size and patch size
        logger.info("Auto-calculating validation steps from volume size...")
        val_steps_per_epoch = _calculate_validation_steps_per_epoch(
            val_data_dicts=val_data_dicts,
            patch_size=_effective_patch_size(cfg),
            min_steps=50,
            max_steps=200,
        )
        logger.info(f"Validation steps: {val_steps_per_epoch} (auto-calculated)")

    datamodule = ConnectomicsDataModule(
        train_data_dicts=train_data_dicts,
        val_data_dicts=val_data_dicts,
        test_data_dicts=test_data_dicts,
        transforms={
            "train": train_transforms,
            "val": val_transforms,
            "test": test_transforms,
        },
        dataset_type="cached" if use_cache else "standard",
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=cfg.data.dataloader.pin_memory,
        persistent_workers=persistent_workers_cfg,
        cache_rate=cfg.data.dataloader.cache_rate if use_cache else 0.0,
        iter_num=iter_num_for_dataset,
        val_steps_per_epoch=val_steps_per_epoch,
        seed=cfg.system.seed,  # [FIX 1] Pass seed for validation reseeding
        distributed_tta_sharding=distributed_tta_sharding,
        distributed_window_sharding=distributed_window_sharding,
        distributed_chunked_raw_sharding=distributed_chunked_raw_sharding,
        sample_size=_effective_patch_size(cfg),
        do_2d=bool(
            getattr(cfg.data.train, "do_2d", False) or getattr(cfg.data.val, "do_2d", False)
        ),
    )
    # Setup datasets based on mode
    if mode == "train":
        datamodule.setup(stage="fit")
    elif mode in ["test", "tune"]:
        datamodule.setup(stage="test")

    return datamodule
