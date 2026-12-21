"""
Build MONAI transform pipelines from OmegaConf configuration.

Modern replacement for monai_compose.py that works with the new OmegaConf config system.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import torch

# Import custom loader for HDF5/TIFF volumes
from connectomics.data.io.transforms import LoadVolumed
from connectomics.utils.monai_compat import (
    BorderPadd,
    CenterSpatialCropd,
    Compose,
    CopyItemsd,
    Lambdad,
    MapTransform,
    RandSpatialCropd,
    Resized,
    SpatialPadd,
    ToTensord,
    require_monai,
)

from ...config.schema import Config
from .build_helpers import (
    _append_banis_pre_target_transforms,
    _append_target_context_crop,
    _build_nnunet_preprocess_transform,
    _build_normalize_transform,
    _check_aligned_intensity,
    _check_label_appearance,
    _decodes_before_resample,
    _effective_patch_size,
    _label_mask_keys,
    _strict_binarize_mask,
)


def build_train_transforms(
    cfg: Config, keys: list[str] | None = None, skip_loading: bool = False
) -> Compose:
    """
    Build training transforms from OmegaConf config.

    Args:
        cfg: Config object
        keys: Keys to transform (default: ['image', 'label'] or
            ['image', 'label', 'mask'] if masks are used)
        skip_loading: Skip LoadVolumed (for pre-cached datasets)

    Returns:
        Composed MONAI transforms
    """
    if keys is None:
        keys = ["image", "label"]
        if cfg.data.train.label_aux is not None:
            keys.append("label_aux")
        if cfg.data.train.mask is not None:
            keys.append("mask")

    transforms = []

    # Load images first (unless using pre-cached dataset)
    if not skip_loading:
        # Use appropriate loader based on dataset type
        dataset_type = (
            getattr(cfg.data.train, "dataset_type", None)
            or getattr(cfg.data.val, "dataset_type", None)
            or "volume"
        )

        if dataset_type == "filename":
            require_monai("dataset_type='filename'")
            from monai.transforms import EnsureChannelFirstd, LoadImaged

            # For filename-based datasets (PNG, JPG, etc.), use MONAI's LoadImaged
            transforms.append(LoadImaged(keys=keys, image_only=False))
            # Ensure channel-first format [C, H, W] or [C, D, H, W]
            transforms.append(EnsureChannelFirstd(keys=keys))
        else:
            # For volume-based datasets (HDF5, TIFF volumes), use custom LoadVolumed
            train_transpose = (
                cfg.data.data_transform.train_transpose
                if cfg.data.data_transform.train_transpose
                else []
            )
            transforms.append(
                LoadVolumed(keys=keys, transpose_axes=train_transpose if train_transpose else None)
            )

    nnunet_pre_cfg = getattr(cfg.data, "nnunet_preprocessing", None)
    nnunet_pre_enabled = bool(getattr(nnunet_pre_cfg, "enabled", False))
    if not skip_loading and nnunet_pre_enabled:
        source_spacing = getattr(cfg.data.train, "resolution", None)
        transforms.append(_build_nnunet_preprocess_transform(keys, nnunet_pre_cfg, source_spacing))

    # Apply volumetric split if enabled (pre-cropped datasets apply splits internally)
    if not skip_loading and cfg.data.split_enabled:
        from connectomics.data.datasets.split import ApplyVolumetricSplitd

        transforms.append(ApplyVolumetricSplitd(keys=keys, allow_missing_keys=True))

    decode_first = _decodes_before_resample(cfg.data.image_transform, nnunet_pre_enabled)
    _check_aligned_intensity(cfg)
    _check_label_appearance(cfg)
    if decode_first:
        transforms.append(_build_normalize_transform(cfg.data.image_transform))

    # Apply resize if configured (before cropping)
    resize_size = cfg.data.data_transform.resize

    if resize_size:
        # Use bilinear for images, nearest for labels/masks
        transforms.append(
            Resized(
                keys=["image"],
                spatial_size=resize_size,  # Target size [H, W] or [D, H, W]
                mode="bilinear",  # Bilinear interpolation for images
                align_corners=True,
            )
        )
        # Resize labels, masks, and label_aux with nearest-neighbor: preserves
        # integer label/skeleton IDs and avoids interpolating across the
        # normalized-SDT border discontinuity (-1 bg -> 0 boundary).
        label_mask_keys = [k for k in keys if k in ["label", "mask", "label_aux"]]
        if label_mask_keys:
            transforms.append(
                Resized(
                    keys=label_mask_keys,
                    spatial_size=resize_size,  # Same target size
                    mode="nearest",  # Nearest neighbor for labels/masks
                    align_corners=None,  # Not used for nearest mode
                )
            )

    # Ensure target patch size is respected (unless using pre-cached dataset)
    if not skip_loading:
        patch_size = _effective_patch_size(cfg)
        if patch_size and all(size > 0 for size in patch_size):
            # Pad smaller volumes so random crops always succeed
            transforms.append(_patch_size_pad(keys, patch_size, cfg.data))
            transforms.append(
                RandSpatialCropd(
                    keys=keys,
                    roi_size=patch_size,
                    random_center=True,
                    random_size=False,
                )
            )

    # Normalization - use smart normalization
    if (
        (not nnunet_pre_enabled)
        and (not decode_first)
        and cfg.data.image_transform.normalize != "none"
    ):
        transforms.append(_build_normalize_transform(cfg.data.image_transform))

    label_cfg = getattr(cfg.data, "label_transform", None)
    if "label" in keys and label_cfg is not None:
        _append_banis_pre_target_transforms(transforms, label_cfg)

    # Add augmentations if enabled
    if cfg.data.augmentation is not None:
        require_monai("data.augmentation.backend='monai' (switch to 'native' for native loaders)")
        from .build_augmentations import _build_augmentations

        # Pass do_2d flag to augmentation builder
        do_2d = bool(
            getattr(getattr(cfg.data, "train", None), "do_2d", False)
            or getattr(getattr(cfg.data, "val", None), "do_2d", False)
        )
        transforms.extend(_build_augmentations(cfg.data.augmentation, keys, do_2d=do_2d))

    # Label transformations (affinity, distance transform, etc.)
    if label_cfg is not None:
        from ..processing.build import create_label_transform_pipeline
        from ..processing.transforms import SegErosionInstanced

        # Apply instance erosion first if specified
        if hasattr(label_cfg, "erosion") and label_cfg.erosion > 0:
            transforms.append(SegErosionInstanced(keys=["label"], tsz_h=label_cfg.erosion))
        if label_cfg.emit_gt_seg:
            transforms.append(CopyItemsd(keys="label", names="gt_seg"))

        # Build label transform pipeline directly from label_transform config
        label_transform = create_label_transform_pipeline(label_cfg)
        if isinstance(label_transform, Compose):
            transforms.extend(label_transform.transforms)
        else:
            transforms.append(label_transform)

    _append_target_context_crop(transforms, cfg)

    # NOTE: Do NOT squeeze labels here!
    # - DiceLoss needs (B, 1, H, W) with to_onehot_y=True
    # - CrossEntropyLoss needs (B, H, W)
    # Squeezing is handled in the loss wrapper instead

    # Final conversion to tensor with float32 dtype.
    transforms.append(ToTensord(keys=keys, dtype=torch.float32))
    # Affinity loss-masks emitted by MultiTaskLabelTransformd are bool;
    # convert separately so they keep the bool dtype (saves 4x memory and
    # is dtype-checked by the loss orchestrator).
    mask_keys = _label_mask_keys(cfg, keys)
    if mask_keys:
        transforms.append(ToTensord(keys=mask_keys, dtype=torch.bool, allow_missing_keys=True))

    return Compose(transforms)


def _build_eval_transforms_impl(
    cfg: Config, mode: str = "val", keys: list[str] | None = None, skip_loading: bool = False
) -> Compose:
    """
    Internal implementation for building evaluation transforms (validation or test).

    This function contains the shared logic between validation and test transforms,
    with mode-specific branching for key differences.

    Args:
        cfg: Config object
        mode: 'val' or 'test' mode
        keys: Keys to transform (default: auto-detected based on mode)
        skip_loading: Skip LoadVolumed (for pre-cached datasets)

    Returns:
        Composed MONAI transforms (no augmentation)
    """
    data_cfg = cfg.data

    def _resolve_eval_split():
        if mode == "val":
            return data_cfg.val
        if mode == "tune":
            return data_cfg.val
        return data_cfg.test

    if keys is None:
        # Auto-detect keys based on mode
        if mode == "val":
            # Validation: default to image+label
            keys = ["image", "label"]
            if (getattr(getattr(data_cfg, "val", None), "label_aux", None) is not None) or (
                getattr(getattr(data_cfg, "train", None), "label_aux", None) is not None
            ):
                keys.append("label_aux")
            # Add mask if val_mask or train_mask exists
            if (
                hasattr(data_cfg, "val")
                and hasattr(data_cfg.val, "mask")
                and data_cfg.val.mask is not None
            ) or (
                hasattr(data_cfg, "train")
                and hasattr(data_cfg.train, "mask")
                and data_cfg.train.mask is not None
            ):
                keys.append("mask")
        else:  # mode == "test" or "tune"
            # Test/inference: default to image only
            eval_split = _resolve_eval_split()
            keys = ["image"]
            if eval_split.label is not None:
                keys.append("label")
            if eval_split.label_aux is not None:
                keys.append("label_aux")

            if eval_split.mask is not None:
                keys.append("mask")

    transforms = []

    # Load images first - use appropriate loader based on dataset type
    # Skip loading if using pre-cached datasets
    if not skip_loading:
        dataset_type = (
            getattr(_resolve_eval_split(), "dataset_type", None)
            or getattr(data_cfg.train, "dataset_type", None)
            or getattr(data_cfg.val, "dataset_type", None)
            or "volume"
        )

        if dataset_type == "filename":
            require_monai("dataset_type='filename'")
            from monai.transforms import EnsureChannelFirstd, LoadImaged

            # For filename-based datasets (PNG, JPG, etc.), use MONAI's LoadImaged
            transforms.append(LoadImaged(keys=keys, image_only=False))
            # Ensure channel-first format [C, H, W] or [C, D, H, W]
            transforms.append(EnsureChannelFirstd(keys=keys))
        else:
            # For volume-based datasets (HDF5, TIFF volumes), use custom LoadVolumed
            transpose_axes = (
                data_cfg.data_transform.val_transpose
                if data_cfg.data_transform.val_transpose
                else []
            )

            transforms.append(
                LoadVolumed(keys=keys, transpose_axes=transpose_axes if transpose_axes else None)
            )

    nnunet_pre_cfg = getattr(data_cfg, "nnunet_preprocessing", None)
    if mode in {"test", "tune"}:
        source_spacing = _resolve_eval_split().resolution
    elif mode == "val":
        source_spacing = getattr(data_cfg.val, "resolution", None) or getattr(
            data_cfg.train, "resolution", None
        )
    else:
        source_spacing = getattr(data_cfg.train, "resolution", None)

    nnunet_pre_enabled = bool(getattr(nnunet_pre_cfg, "enabled", False))
    if not skip_loading and nnunet_pre_enabled:
        transforms.append(_build_nnunet_preprocess_transform(keys, nnunet_pre_cfg, source_spacing))

    # Apply volumetric split if enabled (pre-cropped datasets apply splits internally)
    if not skip_loading and data_cfg.split_enabled:
        from connectomics.data.datasets.split import ApplyVolumetricSplitd

        transforms.append(ApplyVolumetricSplitd(keys=keys, allow_missing_keys=True))

    image_transform = data_cfg.image_transform
    decode_first = _decodes_before_resample(image_transform, nnunet_pre_enabled)
    if decode_first:
        transforms.append(_build_normalize_transform(image_transform))

    # Apply resize if configured (before cropping).
    # Validation uses target spatial size so patch-based val can mirror train-time
    # crop-then-upsample workflows. Test/tune interpret data_transform.resize as
    # the model-space patch size and derive full-volume scale factors from
    # resize / dataloader.patch_size.
    paired_resize_size = data_cfg.data_transform.resize if mode == "val" else None
    paired_resize_factors = None
    mask_cfg = getattr(data_cfg, "mask_transform", None) or data_cfg.data_transform
    if mode in {"test", "tune"} and data_cfg.data_transform.resize:
        patch_size_cfg = data_cfg.dataloader.patch_size
        if (
            patch_size_cfg
            and len(patch_size_cfg) == len(data_cfg.data_transform.resize)
            and all(float(v) > 0 for v in patch_size_cfg)
        ):
            paired_resize_factors = [
                float(out_size) / float(in_size)
                for out_size, in_size in zip(data_cfg.data_transform.resize, patch_size_cfg)
            ]

    if paired_resize_size:
        transforms.append(
            Resized(
                keys=["image"],
                spatial_size=paired_resize_size,
                mode="bilinear",
                align_corners=True,
            )
        )
        label_mask_keys = [k for k in keys if k in ["label", "mask", "label_aux"]]
        if label_mask_keys:
            transforms.append(
                Resized(
                    keys=label_mask_keys,
                    spatial_size=paired_resize_size,
                    mode="nearest",
                    align_corners=None,
                )
            )
    elif paired_resize_factors:
        from .spatial import ResizeByFactord

        transforms.append(
            ResizeByFactord(
                keys=["image"],
                scale_factors=paired_resize_factors,
                mode="bilinear",
                align_corners=True,
            )
        )
        label_mask_keys = [k for k in keys if k in ["label", "mask", "label_aux"]]
        if label_mask_keys:
            transforms.append(
                ResizeByFactord(
                    keys=label_mask_keys,
                    scale_factors=paired_resize_factors,
                    mode="nearest",
                    align_corners=None,
                )
            )
    else:
        image_resize_factors = getattr(data_cfg.image_transform, "resize", None)

        mask_resize_factors = None
        if mode in {"test", "tune"} and mask_cfg.resize is not None:
            mask_resize_factors = mask_cfg.resize

        if image_resize_factors or mask_resize_factors:
            from .spatial import ResizeByFactord
        if image_resize_factors is not None and image_resize_factors:
            transforms.append(
                ResizeByFactord(
                    keys=["image"],
                    scale_factors=image_resize_factors,
                    mode="bilinear",
                    align_corners=True,
                )
            )
            if "label" in keys:
                transforms.append(
                    ResizeByFactord(
                        keys=["label"],
                        scale_factors=image_resize_factors,
                        mode="nearest",
                        align_corners=None,
                    )
                )
            # By default, mask follows image resize unless mask_transform explicitly overrides it.
            if "mask" in keys and mask_resize_factors is None:
                transforms.append(
                    ResizeByFactord(
                        keys=["mask"],
                        scale_factors=image_resize_factors,
                        mode="nearest",
                        align_corners=None,
                    )
                )

        if mask_resize_factors is not None and mask_resize_factors and "mask" in keys:
            transforms.append(
                ResizeByFactord(
                    keys=["mask"],
                    scale_factors=mask_resize_factors,
                    mode="nearest",
                    align_corners=None,
                )
            )

    # Optional mask binarization for inference masks (e.g., enforce mask > 0).
    mask_binarize = False
    mask_threshold = 0.0
    if mode in {"test", "tune"}:
        mask_binarize = bool(getattr(mask_cfg, "binarize", False))
        mask_threshold = float(getattr(mask_cfg, "threshold", 0.0))

    if "mask" in keys and mask_binarize:
        transforms.append(
            Lambdad(
                keys=["mask"],
                func=partial(_strict_binarize_mask, threshold=mask_threshold),
            )
        )

    patch_size = (
        _effective_patch_size(cfg)
        if mode == "val"
        else tuple(data_cfg.dataloader.patch_size)
        if data_cfg.dataloader.patch_size
        else None
    )
    if patch_size and all(size > 0 for size in patch_size):
        transforms.append(_patch_size_pad(keys, patch_size, data_cfg))

    if mode in {"test", "tune"}:
        context_pad = getattr(data_cfg.data_transform, "pad_size", None)
        if context_pad and any(int(v) > 0 for v in context_pad):
            # Explicit test-time context padding is only for inference inputs.
            # Labels stay in the original FOV; masks get zero-padded to match the image.
            transforms.append(
                BorderPadd(
                    keys=["image"],
                    spatial_border=tuple(int(v) for v in context_pad),
                    mode=getattr(data_cfg.data_transform, "pad_mode", "reflect"),
                )
            )
            if "mask" in keys:
                # Keep mask context empty outside the source FOV.
                transforms.append(
                    BorderPadd(
                        keys=["mask"],
                        spatial_border=tuple(int(v) for v in context_pad),
                        mode="constant",
                        constant_values=0.0,
                    )
                )

    # Add spatial cropping - MODE-SPECIFIC
    # Validation: Apply center crop for patch-based validation
    # Test: Skip cropping to enable sliding window inference on full volumes
    if mode == "val":
        if patch_size and all(size > 0 for size in patch_size):
            if bool(getattr(data_cfg.dataloader, "val_random_sampling", False)):
                transforms.append(
                    RandSpatialCropd(
                        keys=keys,
                        roi_size=patch_size,
                        random_center=True,
                        random_size=False,
                    )
                )
            else:
                transforms.append(
                    CenterSpatialCropd(
                        keys=keys,
                        roi_size=patch_size,
                    )
                )
    # else: mode == "test" -> no cropping for sliding window inference

    # Normalization - use smart normalization
    if (not nnunet_pre_enabled) and (not decode_first) and image_transform.normalize != "none":
        transforms.append(_build_normalize_transform(image_transform))

    label_cfg = getattr(data_cfg, "label_transform", None)
    if mode == "val" and "label" in keys and label_cfg is not None:
        _append_banis_pre_target_transforms(transforms, label_cfg)

    # Only process labels if 'label' is in keys
    if "label" in keys:
        # Label transformations (affinity, distance transform, etc.)
        # For test/tune modes: NEVER apply label transforms
        # (keep raw instance labels for evaluation)
        # For val mode: use training label_transform config
        label_cfg = None
        if mode == "val":
            # Validation always uses training label_transform
            if hasattr(data_cfg, "label_transform"):
                label_cfg = data_cfg.label_transform

        # Apply label transforms if configured
        if label_cfg is not None:
            from ..processing.build import create_label_transform_pipeline
            from ..processing.transforms import SegErosionInstanced

            # Apply instance erosion first if specified
            if hasattr(label_cfg, "erosion") and label_cfg.erosion > 0:
                transforms.append(SegErosionInstanced(keys=["label"], tsz_h=label_cfg.erosion))
            if label_cfg.emit_gt_seg:
                transforms.append(CopyItemsd(keys="label", names="gt_seg"))

            # Build label transform pipeline directly from label_transform config
            label_transform = create_label_transform_pipeline(label_cfg)
            if isinstance(label_transform, Compose):
                transforms.extend(label_transform.transforms)
            else:
                transforms.append(label_transform)

    if mode == "val":
        _append_target_context_crop(transforms, cfg)

    # NOTE: Do NOT squeeze labels here!
    # - DiceLoss needs (B, 1, H, W) with to_onehot_y=True
    # - CrossEntropyLoss needs (B, H, W)
    # Squeezing is handled in the loss wrapper instead

    # Final conversion to tensor with float32 dtype
    transforms.append(ToTensord(keys=keys, dtype=torch.float32))
    mask_keys = _label_mask_keys(cfg, keys)
    if mask_keys:
        transforms.append(ToTensord(keys=mask_keys, dtype=torch.bool, allow_missing_keys=True))

    return Compose(transforms)


def build_val_transforms(
    cfg: Config, keys: list[str] | None = None, skip_loading: bool = False
) -> Compose:
    """
    Build validation transforms from OmegaConf config.

    Args:
        cfg: Config object
        keys: Keys to transform (default: auto-detected as ['image', 'label'])
        skip_loading: Skip LoadVolumed (for pre-cached datasets)

    Returns:
        Composed MONAI transforms (no augmentation, center cropping)
    """
    return _build_eval_transforms_impl(cfg, mode="val", keys=keys, skip_loading=skip_loading)


def build_test_transforms(
    cfg: Config, keys: list[str] | None = None, mode: str = "test"
) -> Compose:
    """
    Build test/tune inference transforms from OmegaConf config.

    Similar to validation transforms but WITHOUT cropping to enable
    sliding window inference on full volumes.

    Args:
        cfg: Config object
        keys: Keys to transform (default: auto-detected as ['image'] only)
        mode: 'test' or 'tune' to choose the correct eval split

    Returns:
        Composed MONAI transforms (no augmentation, no cropping)
    """
    return _build_eval_transforms_impl(cfg, mode=mode, keys=keys)


class _PatchSizePadd(MapTransform):
    """Pad axes shorter than the patch so a full window fits.

    The image (and its labels, so they stay aligned with it) use
    ``data_transform.pad_mode`` (default ``reflect``): a zero-filled slab is
    black EM the model never saw and biases predictions near it, and edge
    replication repeats one section into a constant "tube" that is also
    out of distribution. Masks stay zero so padded voxels are excluded
    wherever a mask is used. When the pad is longer than the axis, torch
    reflection fails; numpy's reflect mode then mirrors repeatedly.
    """

    def __init__(self, keys, patch_size, pad_mode: str = "reflect"):
        super().__init__(keys, allow_missing_keys=False)
        self.patch_size = tuple(int(v) for v in patch_size)
        self.pad_mode = pad_mode
        modes = ["constant" if key == "mask" else pad_mode for key in self.keys]
        self.pad = SpatialPadd(keys=self.keys, spatial_size=self.patch_size, mode=modes)

    def __call__(self, data):
        try:
            return self.pad(data)
        except ValueError:
            if self.pad_mode != "reflect":
                raise
        d = dict(data)
        for key in self.keys:
            x = d[key]
            spatial = x.shape[-len(self.patch_size) :]
            widths = [(0, 0)] * (x.ndim - len(self.patch_size))
            for size, target in zip(spatial, self.patch_size):
                diff = max(int(target) - int(size), 0)
                widths.append((diff // 2, diff - diff // 2))
            arr = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
            mode = "constant" if key == "mask" else "reflect"
            out = np.pad(arr, widths, mode=mode)
            d[key] = torch.as_tensor(out) if isinstance(x, torch.Tensor) else out
        return d


def _patch_size_pad(keys, patch_size, data_cfg) -> MapTransform:
    pad_mode = getattr(data_cfg.data_transform, "pad_mode", "reflect")
    return _PatchSizePadd(keys, patch_size, pad_mode)


__all__ = [
    "build_train_transforms",
    "build_val_transforms",
    "build_test_transforms",
]
