"""
Build the augmentation transform list from ``AugmentationConfig``.
"""

from __future__ import annotations

import torch
from monai.transforms import (
    OneOf,
    RandRotate90d,
    RandShiftIntensityd,
)

from ...config.schema import AugmentationConfig
from ._fast_transforms import (
    RandAdjustContrastd,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
)
from .artifact_sim import (
    RandCutBlurd,
    RandCutNoised,
    RandLostSectiond,
    RandMisAlignmentd,
    RandMissingPartsd,
    RandMissingSectiond,
    RandMotionBlurd,
    RandSliceDropd,
    RandSliceDropZd,
    RandSliceShiftd,
    RandSliceShiftZd,
    RandStriped,
)
from .intensity import (
    RandAlignedIntensityd,
    RandLabelAppearanced,
    RandMulAddIntensityd,
    RandViewDropoutd,
)
from .spatial import (
    RandAxisPermuted,
    RandCopyPasted,
    RandElasticd,
    RandRotate90Alld,
)


def _build_augmentations(aug_cfg: AugmentationConfig, keys: list[str], do_2d: bool = False) -> list:
    """
    Build augmentation transforms from config.

    Args:
        aug_cfg: AugmentationConfig object
        keys: Keys to augment
        do_2d: Whether data is 2D (True) or 3D (False)

    Returns:
        List of MONAI transforms
    """
    transforms = []

    # Standard geometric augmentations
    if aug_cfg.axis_permute.enabled and not do_2d:
        transforms.append(
            RandAxisPermuted(
                keys=keys,
                prob=aug_cfg.axis_permute.prob,
                include_identity=aug_cfg.axis_permute.include_identity,
                axes=getattr(aug_cfg.axis_permute, "axes", None),
            )
        )

    if aug_cfg.rotate90_all.enabled and not do_2d:
        transforms.append(
            RandRotate90Alld(
                keys=keys,
                prob=aug_cfg.rotate90_all.prob,
                include_identity=aug_cfg.rotate90_all.include_identity,
                axes=getattr(aug_cfg.rotate90_all, "axes", None),
            )
        )

    if aug_cfg.flip.enabled:
        spatial_axis = aug_cfg.flip.spatial_axis
        if isinstance(spatial_axis, (list, tuple)):
            # Fuse independent per-axis flips into a single memory pass.
            transforms.append(
                RandFlipd(
                    keys=keys,
                    prob=aug_cfg.flip.prob,
                    spatial_axis=spatial_axis[0] if spatial_axis else None,
                    independent_axes=spatial_axis,
                )
            )
        else:
            transforms.append(
                RandFlipd(keys=keys, prob=aug_cfg.flip.prob, spatial_axis=spatial_axis)
            )

    if aug_cfg.rotate.enabled:
        spatial_axes_cfg = tuple(getattr(aug_cfg.rotate, "spatial_axes", ()) or ())
        if spatial_axes_cfg:
            spatial_axes = spatial_axes_cfg
        else:
            spatial_axes = (0, 1) if do_2d else (1, 2)

        transforms.append(
            RandRotate90d(
                keys=keys,
                prob=aug_cfg.rotate.prob,
                spatial_axes=spatial_axes,
            )
        )

    # BANIS-style sparse slice defects are independent augmentations applied to
    # images only. They are separate from the legacy z-only defect family below.
    if aug_cfg.slice_drop.enabled:
        transforms.append(
            RandSliceDropd(
                keys=["image"],
                prob=aug_cfg.slice_drop.prob,
                slice_prob=aug_cfg.slice_drop.slice_prob,
                spatial_axis=aug_cfg.slice_drop.spatial_axis,
                fill_value=aug_cfg.slice_drop.fill_value,
                preserve_boundaries=aug_cfg.slice_drop.preserve_boundaries,
            )
        )

    if aug_cfg.slice_shift.enabled:
        transforms.append(
            RandSliceShiftd(
                keys=["image"],
                prob=aug_cfg.slice_shift.prob,
                slice_prob=aug_cfg.slice_shift.slice_prob,
                shift_magnitude=aug_cfg.slice_shift.shift_magnitude,
                spatial_axis=aug_cfg.slice_shift.spatial_axis,
                wrap=aug_cfg.slice_shift.wrap,
            )
        )

    if aug_cfg.affine.enabled:
        # Adjust affine parameters for 2D vs 3D data
        # For 2D: use only the first element of each range
        # For 3D: use all three elements
        rotate_range: tuple[float, ...]
        scale_range: tuple[float, ...]
        shear_range: tuple[float, ...]
        if do_2d:
            rotate_range = (aug_cfg.affine.rotate_range[0],)
            scale_range = (aug_cfg.affine.scale_range[0],)
            shear_range = (aug_cfg.affine.shear_range[0],)
        else:
            rotate_range = tuple(aug_cfg.affine.rotate_range)
            scale_range = tuple(aug_cfg.affine.scale_range)
            shear_range = tuple(aug_cfg.affine.shear_range)
            if len(shear_range) not in (3, 6):
                raise ValueError(
                    f"data.augmentation.affine.shear_range needs 3 or 6 values, got {shear_range}"
                )

        # Interpolation per key: bilinear for images, nearest for labels/masks
        affine_modes = ["bilinear" if k == "image" else "nearest" for k in keys]

        rand_affine = RandAffined(
            keys=keys,
            prob=aug_cfg.affine.prob,
            rotate_range=rotate_range,
            scale_range=scale_range,
            shear_range=shear_range,
            mode=affine_modes,
            padding_mode="reflection",
        )
        if aug_cfg.affine.fast_resample:
            from .fast_resample import NUMBA_AVAILABLE, NumbaAffineResample

            if not NUMBA_AVAILABLE:
                raise ImportError(
                    "data.augmentation.affine.fast_resample requires a working numba installation"
                )
            rand_affine.rand_affine.resampler = NumbaAffineResample(dtype=torch.float32)
        transforms.append(rand_affine)

    if aug_cfg.elastic.enabled:
        # Unified elastic deformation that supports both 2D and 3D
        elastic_modes = ["bilinear" if k == "image" else "nearest" for k in keys]
        transforms.append(
            RandElasticd(
                keys=keys,
                do_2d=do_2d,
                prob=aug_cfg.elastic.prob,
                sigma_range=aug_cfg.elastic.sigma_range,
                magnitude_range=aug_cfg.elastic.magnitude_range,
                mode=elastic_modes,
            )
        )

    # Intensity augmentations (only for images)
    if aug_cfg.intensity.enabled:
        if getattr(aug_cfg.intensity, "banis_style", False):
            transforms.append(
                RandMulAddIntensityd(
                    keys=["image"],
                    prob=aug_cfg.intensity.mul_add_prob,
                    mul_range=aug_cfg.intensity.mul_range,
                    add_range=aug_cfg.intensity.add_range,
                )
            )
            if aug_cfg.intensity.gaussian_noise_prob > 0:
                transforms.append(
                    RandGaussianNoised(
                        keys=["image"],
                        prob=aug_cfg.intensity.gaussian_noise_prob,
                        std=aug_cfg.intensity.gaussian_noise_std,
                        sample_std=True,
                    )
                )
        else:
            if aug_cfg.intensity.gaussian_noise_prob > 0:
                transforms.append(
                    RandGaussianNoised(
                        keys=["image"],
                        prob=aug_cfg.intensity.gaussian_noise_prob,
                        std=aug_cfg.intensity.gaussian_noise_std,
                        sample_std=True,
                    )
                )

            if aug_cfg.intensity.shift_intensity_prob > 0:
                transforms.append(
                    RandShiftIntensityd(
                        keys=["image"],
                        prob=aug_cfg.intensity.shift_intensity_prob,
                        offsets=aug_cfg.intensity.shift_intensity_offset,
                    )
                )

            if aug_cfg.intensity.contrast_prob > 0:
                transforms.append(
                    RandAdjustContrastd(
                        keys=["image"],
                        prob=aug_cfg.intensity.contrast_prob,
                        gamma=aug_cfg.intensity.contrast_range,
                    )
                )

    label_app = aug_cfg.label_appearance
    if label_app.enabled:
        from ..normalization.codec import CODEC_R_MAX

        if "label" not in keys:
            raise ValueError(
                "data.augmentation.label_appearance needs the instance label ('label' key)."
            )
        transforms.append(
            RandLabelAppearanced(
                keys=["image"],
                voxel_size_zyx_nm=label_app.voxel_size_zyx_nm,
                label_key="label",
                divisor=CODEC_R_MAX,
                interior_prob=label_app.interior_prob,
                interior_gain_range=label_app.interior_gain_range,
                interior_depth_nm_range=label_app.interior_depth_nm_range,
                interior_object_prob=label_app.interior_object_prob,
                interior_object_jitter=label_app.interior_object_jitter,
                rim_prob=label_app.rim_prob,
                rim_gain_range=label_app.rim_gain_range,
                rim_width_nm=label_app.rim_width_nm,
                puncta_prob=label_app.puncta_prob,
                puncta_knee_pct_range=label_app.puncta_knee_pct_range,
                puncta_slope_range=label_app.puncta_slope_range,
                haze_prob=label_app.haze_prob,
                haze_weight_range=label_app.haze_weight_range,
                haze_sigma_nm_range=label_app.haze_sigma_nm_range,
                haze_offset_r_range=label_app.haze_offset_r_range,
                zblur_prob=label_app.zblur_prob,
                zblur_sigma_nm_range=label_app.zblur_sigma_nm_range,
                znoise_prob=label_app.znoise_prob,
                znoise_std_r_max=label_app.znoise_std_r_max,
                znoise_corr_z_range=label_app.znoise_corr_z_range,
                znoise_corr_xy=label_app.znoise_corr_xy,
                znoise_model=label_app.znoise_model,
                haze_sigma_z_planes_range=label_app.haze_sigma_z_planes_range,
                psf_prob=label_app.psf_prob,
                psf_sigma_xy_nm_range=label_app.psf_sigma_xy_nm_range,
                psf_sigma_z_nm_range=label_app.psf_sigma_z_nm_range,
                psf_vary_prob=label_app.psf_vary_prob,
            )
        )

    aligned_cfg = getattr(aug_cfg, "aligned_intensity", None)
    if aligned_cfg is not None and aligned_cfg.enabled:
        from ..normalization.codec import CODEC_R_MAX

        transforms.append(
            RandAlignedIntensityd(
                keys=["image"],
                mul_add_prob=aligned_cfg.mul_add_prob,
                mul_range=aligned_cfg.mul_range,
                add_range_r=aligned_cfg.add_range_r,
                noise_prob=aligned_cfg.noise_prob,
                noise_std_r_max=aligned_cfg.noise_std_r_max,
                divisor=CODEC_R_MAX,
                gamma_prob=aligned_cfg.gamma_prob,
                gamma_range=aligned_cfg.gamma_range,
                blur_prob=aligned_cfg.blur_prob,
                blur_sigma_max_zyx=aligned_cfg.blur_sigma_max_zyx,
                noise_model=aligned_cfg.noise_model,
            )
        )

    # EM-specific defect augmentations.
    # When defect_mutex is True, at most one defect fires per sample.
    defect_transforms = []

    if aug_cfg.slice_shift_z.enabled:
        defect_transforms.append(
            RandSliceShiftZd(
                keys=["image"],
                prob=aug_cfg.slice_shift_z.prob,
                displacement=aug_cfg.slice_shift_z.displacement,
                rotate_ratio=aug_cfg.slice_shift_z.rotate_ratio,
            )
        )

    if aug_cfg.slice_drop_z.enabled:
        defect_transforms.append(
            RandSliceDropZd(
                keys=["image"],
                prob=aug_cfg.slice_drop_z.prob,
                num_sections=aug_cfg.slice_drop_z.num_sections,
                full_section_prob=aug_cfg.slice_drop_z.full_section_prob,
                partial_ratio_range=aug_cfg.slice_drop_z.partial_ratio_range,
                fill_value_range=aug_cfg.slice_drop_z.fill_value_range,
            )
        )

    if aug_cfg.lost_section.enabled:
        defect_transforms.append(
            RandLostSectiond(
                keys=["image"],
                prob=aug_cfg.lost_section.prob,
                num_sections=aug_cfg.lost_section.num_sections,
                mode=aug_cfg.lost_section.mode,
            )
        )

    if aug_cfg.misalignment.enabled:
        defect_transforms.append(
            RandMisAlignmentd(
                keys=["image"],
                prob=aug_cfg.misalignment.prob,
                displacement=aug_cfg.misalignment.displacement,
                rotate_ratio=aug_cfg.misalignment.rotate_ratio,
            )
        )

    if aug_cfg.missing_section.enabled:
        defect_transforms.append(
            RandMissingSectiond(
                keys=["image"],
                prob=aug_cfg.missing_section.prob,
                num_sections=aug_cfg.missing_section.num_sections,
                full_section_prob=aug_cfg.missing_section.full_section_prob,
                partial_ratio_range=aug_cfg.missing_section.partial_ratio_range,
                fill_value_range=aug_cfg.missing_section.fill_value_range,
            )
        )

    if aug_cfg.motion_blur.enabled:
        defect_transforms.append(
            RandMotionBlurd(
                keys=["image"],
                prob=aug_cfg.motion_blur.prob,
                sections=aug_cfg.motion_blur.sections,
                kernel_size=aug_cfg.motion_blur.kernel_size,
                sigma_range=aug_cfg.motion_blur.sigma_range,
                full_section_prob=aug_cfg.motion_blur.full_section_prob,
                partial_ratio_range=aug_cfg.motion_blur.partial_ratio_range,
            )
        )

    if aug_cfg.missing_parts.enabled:
        defect_transforms.append(
            RandMissingPartsd(
                keys=["image"],
                prob=aug_cfg.missing_parts.prob,
                hole_range=aug_cfg.missing_parts.hole_range,
            )
        )

    if defect_transforms:
        if getattr(aug_cfg, "defect_mutex", False) and len(defect_transforms) > 1:
            # Mutual exclusion: randomly pick one defect per sample.
            transforms.append(OneOf(transforms=defect_transforms))
        else:
            transforms.extend(defect_transforms)

    if aug_cfg.cut_noise.enabled:
        transforms.append(
            RandCutNoised(
                keys=["image"],
                prob=aug_cfg.cut_noise.prob,
                length_ratio=aug_cfg.cut_noise.length_ratio,
                noise_scale=aug_cfg.cut_noise.noise_scale,
            )
        )

    if aug_cfg.cut_blur.enabled:
        transforms.append(
            RandCutBlurd(
                keys=["image"],
                prob=aug_cfg.cut_blur.prob,
                length_ratio=aug_cfg.cut_blur.length_ratio,
                down_ratio_range=aug_cfg.cut_blur.down_ratio_range,
                downsample_z=aug_cfg.cut_blur.downsample_z,
            )
        )

    if aug_cfg.stripe.enabled:
        transforms.append(
            RandStriped(
                keys=["image"],
                prob=aug_cfg.stripe.prob,
                num_stripes_range=aug_cfg.stripe.num_stripes_range,
                thickness_range=aug_cfg.stripe.thickness_range,
                intensity_range=aug_cfg.stripe.intensity_range,
                angle_range=aug_cfg.stripe.angle_range,
                orientation=aug_cfg.stripe.orientation,
                mode=aug_cfg.stripe.mode,
            )
        )

    # Advanced augmentations
    if aug_cfg.mixup.enabled:
        # Mixup blends two samples; this pipeline transforms one (C, D, H, W)
        # sample at a time, where RandMixupd is a no-op. Fail instead of silently
        # training without the requested augmentation.
        raise ValueError(
            "data.augmentation.mixup.enabled=true is not supported: the per-sample "
            "augmentation pipeline has no second sample to mix with. Set "
            "data.augmentation.mixup.enabled=false."
        )

    if aug_cfg.copy_paste.enabled:
        transforms.append(
            RandCopyPasted(
                keys=["image"],
                label_key="label",
                prob=aug_cfg.copy_paste.prob,
                max_obj_ratio=aug_cfg.copy_paste.max_obj_ratio,
                rotation_angles=aug_cfg.copy_paste.rotation_angles,
                border=aug_cfg.copy_paste.border,
            )
        )

    # Apply whole-view dropout last so later intensity/noise transforms cannot
    # turn the intentionally absent view into a nonzero pseudo-measurement.
    if aug_cfg.view_dropout.enabled:
        transforms.append(
            RandViewDropoutd(
                keys=["image"],
                prob=aug_cfg.view_dropout.prob,
                channels=tuple(aug_cfg.view_dropout.channels),
                fill_value=aug_cfg.view_dropout.fill_value,
            )
        )

    return transforms
