"""
Shared helpers for the train/val/test transform pipeline builders.

Target-context geometry, label-mask key bookkeeping, and the normalization /
nnU-Net preprocessing transform constructors used by ``build.py``.
"""

from __future__ import annotations

import torch

from ...config.schema import Config
from .intensity import SmartNormalizeIntensityd


def _strict_binarize_mask(mask, threshold: float = 0.0):
    """Binarize mask with strict greater-than semantics (mask > threshold)."""
    if torch.is_tensor(mask):
        return (mask > threshold).to(dtype=mask.dtype)
    return (mask > threshold).astype(mask.dtype, copy=False)


def _target_context(cfg: Config) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(pre, post)`` per-axis voxel counts for target_context extension.

    Length-3 configs ``[a, b, c]`` are interpreted as trailing-only extension
    (``pre = (0,...,0)``, ``post = (a, b, c)``) for legacy compatibility.
    Length-6 configs ``[pre0, pre1, pre2, post0, post1, post2]`` are taken
    literally.
    """
    spatial_ndim = len(cfg.data.dataloader.patch_size) if cfg.data.dataloader.patch_size else 0
    raw = getattr(cfg.data.dataloader, "target_context", None) or []
    values = [int(v) for v in raw]
    if not values:
        zero = tuple(0 for _ in range(spatial_ndim))
        return zero, zero
    if len(values) == spatial_ndim:
        return tuple(0 for _ in range(spatial_ndim)), tuple(values)
    if len(values) == 2 * spatial_ndim:
        return tuple(values[:spatial_ndim]), tuple(values[spatial_ndim:])
    raise ValueError(
        "data.dataloader.target_context length must be 0, "
        f"{spatial_ndim} (trailing-only), or {2 * spatial_ndim} (pre+post). "
        f"Got {raw}."
    )


def _effective_patch_size(cfg: Config) -> tuple[int, ...] | None:
    patch_size = tuple(cfg.data.dataloader.patch_size) if cfg.data.dataloader.patch_size else None
    if patch_size is None:
        return None
    pre, post = _target_context(cfg)
    return tuple(int(patch_size[i]) + pre[i] + post[i] for i in range(len(patch_size)))


def _append_banis_pre_target_transforms(transforms: list, label_cfg) -> None:
    if bool(getattr(label_cfg, "relabel_connected_components", False)):
        from ..processing.transforms import RelabelConnectedComponentsd

        transforms.append(
            RelabelConnectedComponentsd(
                keys=["label"],
                connectivity=int(getattr(label_cfg, "relabel_connectivity", 6)),
            )
        )
    pre_erosion = getattr(label_cfg, "erosion_pre_augment", None)
    if pre_erosion:
        from ..processing.transforms import SegErosionInstanced

        transforms.append(
            SegErosionInstanced(keys=["label"], tsz_h=tuple(int(v) for v in pre_erosion))
        )


def _label_transform_emits_mask(label_cfg) -> bool:
    """Return True when label_transform.targets includes an affinity task.

    Affinity target generation emits a paired ``f"{key}_mask"`` key carrying
    the per-channel loss-mask; downstream pipeline steps (target_context crop,
    ToTensor, collate) need to know to forward that key.
    """
    if label_cfg is None:
        return False
    targets = getattr(label_cfg, "targets", None) or []
    for task in targets:
        if isinstance(task, dict):
            name = task.get("name") or task.get("task") or task.get("type")
        else:
            name = (
                getattr(task, "name", None)
                or getattr(task, "task", None)
                or getattr(task, "type", None)
            )
        if name == "affinity":
            return True
    return False


def _label_mask_keys(cfg: Config, keys: list[str]) -> list[str]:
    """Return the mask keys that ``MultiTaskLabelTransformd`` will emit."""
    label_cfg = getattr(cfg.data, "label_transform", None)
    if not _label_transform_emits_mask(label_cfg):
        return []
    return [f"{k}_mask" for k in keys if k == "label"]


def _append_target_context_crop(transforms: list, cfg: Config) -> None:
    pre, post = _target_context(cfg)
    if not any(v > 0 for v in pre) and not any(v > 0 for v in post):
        return

    from ..processing.transforms import LeadingSpatialCropd

    transforms.append(
        LeadingSpatialCropd(
            roi_size=tuple(cfg.data.dataloader.patch_size),
            roi_start=pre,
        )
    )


def _decodes_before_resample(image_transform, nnunet_pre_enabled: bool) -> bool:
    """Whether image normalization must run before resizing, padding and cropping.

    'aligned-u8' stores square-root codes: interpolating codes and decoding
    afterwards biases intensities, so the codes are decoded right after loading.
    """
    from ..normalization.codec import ALIGNED_NORMALIZE_LEVELS

    if image_transform.normalize not in ALIGNED_NORMALIZE_LEVELS:
        return False
    if nnunet_pre_enabled:
        raise ValueError(
            f"normalize {image_transform.normalize!r} cannot be combined with nnunet_preprocessing, "
            "which applies its own normalization and resampling."
        )
    return True


def _check_label_appearance(cfg) -> None:
    """label_appearance is defined in decoded aligned units and on a declared voxel grid."""
    aug = cfg.data.augmentation
    if aug is None or not aug.label_appearance.enabled:
        return
    from ..normalization.codec import ALIGNED_NORMALIZE_LEVELS

    if cfg.data.image_transform.normalize not in ALIGNED_NORMALIZE_LEVELS:
        raise ValueError(
            "data.augmentation.label_appearance requires image_transform.normalize "
            f"'aligned-u8' or 'aligned-u10', got {cfg.data.image_transform.normalize!r}."
        )
    vs = aug.label_appearance.voxel_size_zyx_nm
    if vs is None or len(vs) != 3:
        raise ValueError(
            "data.augmentation.label_appearance.voxel_size_zyx_nm must give the model grid "
            f"(train resolution x read_stride), e.g. [36, 18, 18]; got {vs!r}."
        )


def _check_aligned_intensity(cfg) -> None:
    """aligned_intensity is defined in decoded aligned-u8 units only."""
    aug = getattr(cfg.data, "augmentation", None)
    aligned = getattr(aug, "aligned_intensity", None)
    if aug is None or aligned is None or not aligned.enabled:
        return
    from ..normalization.codec import ALIGNED_NORMALIZE_LEVELS

    if cfg.data.image_transform.normalize not in ALIGNED_NORMALIZE_LEVELS:
        raise ValueError(
            "data.augmentation.aligned_intensity requires image_transform.normalize "
            f"'aligned-u8' or 'aligned-u10', got {cfg.data.image_transform.normalize!r}."
        )
    if aug.intensity.enabled:
        raise ValueError(
            "data.augmentation.aligned_intensity and data.augmentation.intensity are both "
            "enabled; the generic block is in 0-1 units and would swamp aligned-u8 input."
        )


def _build_normalize_transform(image_transform) -> SmartNormalizeIntensityd:
    return SmartNormalizeIntensityd(
        keys=["image"],
        mode=image_transform.normalize,
        clip_percentile_low=getattr(image_transform, "clip_percentile_low", 0.0),
        clip_percentile_high=getattr(image_transform, "clip_percentile_high", 1.0),
        channelwise=bool(getattr(image_transform, "channelwise", False)),
    )


def _build_nnunet_preprocess_transform(keys, nnunet_pre_cfg, source_spacing):
    """Build NNUNetPreprocessd transform from config."""
    source_spacing = getattr(nnunet_pre_cfg, "source_spacing", None) or source_spacing
    from connectomics.utils.monai_compat import require_optional_packages

    require_optional_packages("nnunet_preprocessing", [("scipy", "scipy")])
    from connectomics.data.processing.nnunet_preprocess import NNUNetPreprocessd

    return NNUNetPreprocessd(
        keys=keys,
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
    )
