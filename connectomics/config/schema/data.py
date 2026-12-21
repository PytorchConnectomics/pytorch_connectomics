from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# Label transformation configurations
@dataclass
class LabelTargetConfig:
    """Configuration for one label transform target."""

    name: Optional[str] = None
    kwargs: Dict[str, Any] = field(default_factory=dict)
    output_key: Optional[str] = None


@dataclass
class LabelTransformConfig:
    """Multi-channel label transformation configuration.

    Comprehensive configuration for label transformations including boundary detection,
    affinity maps, distance transforms, and multi-task learning setups. Supports
    various edge detection modes and transformation strategies.

    Key Features:
    - Multiple edge detection modes for boundary generation
    - Affinity map generation for instance segmentation
    - Skeleton-aware distance transforms
    - Multi-task learning support
    - Configurable output formats and data types

    Edge Mode Options:
    - "all": All boundaries (instance-to-instance and instance-to-background)
    - "seg-all": Only instance-to-instance boundaries (no background edges)
    - "seg-no-bg": Instance boundaries excluding background interactions
    """

    normalize: bool = True  # Convert labels to 0-1 range
    erosion: int = 0  # Border erosion kernel half-size (0 = disabled, uses seg_widen_border)
    # Per-array-axis erosion half-sizes applied before augmentation (None = off); pair with erosion=0.
    erosion_pre_augment: Optional[List[int]] = None
    emit_gt_seg: bool = False  # Emit post-augmentation/post-erosion segmentation for MALIS.
    keys: List[str] = field(default_factory=lambda: ["label"])
    stack_outputs: bool = True
    retain_original: bool = False
    output_dtype: Optional[str] = "float32"
    output_key_format: str = "{key}_{task}"
    allow_missing_keys: bool = False
    relabel_connected_components: bool = False  # Relabel disconnected same-ID crop components.
    relabel_connectivity: int = 6  # Connectivity for relabel_connected_components in 3D.
    segment_id: Optional[List[int]] = None
    resolution: Optional[List[float]] = None  # Forwarded into compatible label targets.
    cache_dir: str = ""  # Optional output directory for auto-precomputed label_aux caches.
    targets: List[Any] = field(default_factory=list)


@dataclass
class DataTransformConfig:
    """Data transformation configuration applied to all data (image/label/mask).

    These transforms are applied to paired data (image, label, mask) to ensure
    spatial alignment. Each transform uses appropriate interpolation:
    - Image: bilinear interpolation (smooth)
    - Label/Mask: nearest-neighbor interpolation (preserves integer values)
    """

    resize: Optional[List[float]] = (
        None  # Resize to target size [H, W] for 2D or [D, H, W] for 3D. None = no resize.
    )
    align_to_image: bool = (
        False  # For mask transforms: allow minor center pad/crop to match image/prediction size.
    )
    binarize: bool = False  # If True, convert values to {0,1} via `value > threshold`
    threshold: float = 0.0  # Threshold used when binarize=True

    # Data properties
    pad_size: List[int] = field(default_factory=lambda: [0, 0, 0])
    pad_mode: str = "reflect"  # Padding mode: 'reflect', 'replicate', 'constant', 'edge'
    stride: List[int] = field(default_factory=lambda: [1, 1, 1])  # Sampling stride (z, y, x)

    # Axis transposition (empty list = no transpose)
    train_transpose: List[int] = field(
        default_factory=list
    )  # Axis permutation for training data (e.g., [2,1,0] for xyz->zyx)
    val_transpose: List[int] = field(default_factory=list)  # Axis permutation for validation data

    # Dataset statistics (for auto-planning)
    target_spacing: Optional[List[float]] = None  # Target voxel spacing [z, y, x] in mm
    median_shape: Optional[List[int]] = None  # Median dataset shape [D, H, W] in voxels


@dataclass
class ImageTransformConfig:
    """Image transformation configuration (applied to image only)."""

    transform_profile: Optional[str] = None
    # "none", "normal" (z-score), "0-1" (min-max), "divide-K", or "aligned-u8"
    # (decode fixed aligned-intensity uint8 codes, then divide by 32 for float32 [0, 1];
    # no patch statistics, matching the aligned_u8_v1 preprocessing recipe), or
    # "aligned-u10" (the same curve with 1023 levels in uint16, sqrt_aligned_u10_v1).
    normalize: str = "0-1"
    clip_percentile_low: float = (
        0.0  # Lower percentile for clipping (0.0 = no clip, 0.05 = 5th percentile)
    )
    clip_percentile_high: float = (
        1.0  # Upper percentile for clipping (1.0 = no clip, 0.95 = 95th percentile)
    )
    channelwise: bool = False  # Normalize each CZYX input channel independently.


@dataclass
class NNUNetPreprocessingConfig:
    """nnU-Net-style preprocessing configuration.

    This block controls preprocessing that should mirror nnU-Net's behavior:
    - foreground crop
    - spacing-aware resampling
    - z-score or simple intensity normalization
    - optional restoration to input space before saving predictions
    """

    enabled: bool = False
    crop_to_nonzero: bool = True
    target_spacing: Optional[List[float]] = None  # [z, y, x] for 3D, [y, x] for 2D
    source_spacing: Optional[List[float]] = None  # If None, falls back to *_resolution fields
    normalization: str = "zscore"  # "zscore", "none", "0-1", or "divide-K"
    normalization_use_nonzero_mask: bool = True
    clip_percentile_low: float = 0.0  # Optional clipping before normalization (fraction)
    clip_percentile_high: float = 1.0  # Optional clipping before normalization (fraction)
    force_separate_z: Optional[bool] = None  # None = auto
    anisotropy_threshold: float = 3.0
    image_order: int = 3
    label_order: int = 0
    order_z: int = 0
    restore_to_input_space: bool = True


@dataclass
class DataloaderConfig:
    """Data loading and sampling configuration."""

    batch_size: int = 4
    patch_size: List[int] = field(default_factory=lambda: [128, 128, 128])
    target_context: List[int] = field(
        default_factory=lambda: [0, 0, 0, 0, 0, 0]
    )  # Per-axis voxels of extra context fed to target generation, then cropped
    # away before training. Length 3 ``[a, b, c]`` extends only the trailing
    # side per axis (legacy; equivalent to ``[0, 0, 0, a, b, c]``). Length 6
    # ``[pre0, pre1, pre2, post0, post1, post2]`` is the canonical asymmetric
    # form.
    read_downscale: Any = 1.0
    # Train/val read-size shrink factor in (0, 1]. The dataset reads a
    # ``round(effective_patch_size * read_downscale)`` native crop and then a
    # ``data.data_transform.resize`` step upsamples it back to the effective
    # patch size, so erosion/affinity/model sizing are unchanged while the
    # per-sample disk read changes by the product of per-axis factors (e.g.
    # ``[1, 2, 2]`` reads a 2x wider XY crop before downsampling it). A scalar
    # applies to every axis. 1.0 (default) is a complete no-op. When any
    # factor differs from 1.0,
    # ``data.data_transform.resize`` MUST equal the effective patch size so the
    # native crop is upsampled back exactly (a guard enforces this).
    read_stride: Any = 1
    # Train/val read stride per axis (scalar = Z only is NOT implied: a scalar
    # applies to every axis). The lazy zarr dataset reads a contiguous crop of
    # (patch - 1) * stride + 1 voxels and keeps every stride-th one, so e.g.
    # [4, 1, 1] trains on 12 nm Z data as exact 48 nm Z decimation. Every Z phase
    # is sampled because the crop start is random. Requires use_lazy_zarr and
    # read_downscale == 1. Set data.<split>.resolution to the STORED grid.
    pin_memory: bool = True
    use_preloaded_cache_train: bool = True  # Preload training volumes into memory
    use_preloaded_cache_val: bool = True  # Preload validation volumes into memory
    persistent_workers: bool = True
    # Caching (MONAI)
    use_cache: bool = False
    cache_rate: float = 1.0
    use_lazy_zarr: bool = False  # Lazy crop-on-read for zarr volumes (no full preload)
    use_lazy_h5: bool = False  # Lazy crop-on-read for HDF5 volumes (no full preload)
    cached_sampling_max_attempts: int = 10  # Retry attempts for foreground-aware sampling
    cached_sampling_foreground_threshold: float = (
        0.0  # Minimum (label > 0) fraction required for training crops.
        # Zero disables foreground sampling.
    )
    cached_sampling_crop_to_nonzero_mask: bool = (
        False  # Bbox approach: constrain crops to intersect the nonzero mask bounding box
    )
    cached_sampling_sample_nonzero_mask: bool = (
        False  # Voxel approach: center crops on random nonzero mask voxels (stronger guarantee)
    )
    val_random_sampling: bool = (
        False  # If true, validation samples random patches, not center crops.
    )


@dataclass
class DataInputConfig:
    """Dataset input paths and source selection configuration."""

    # Dataset type
    dataset_type: Optional[str] = None  # Type of dataset: None (volume), 'filename', 'tile', etc.

    # 2D data support
    do_2d: bool = False  # Enable 2D data processing (extract 2D slices from 3D volumes)

    # Base path (prepended to image/label/mask/json if set)
    path: str = ""  # Base path for this data split (e.g., "/path/to/dataset/")

    # Paths - Volume-based datasets
    # These can be strings (single file), lists (multiple files), or None
    # Using Any to support both str and List[str] (OmegaConf doesn't support Union of containers)
    image: Any = None  # str, List[str], or None
    label: Any = None  # str, List[str], or None
    label_aux: Any = None  # str, List[str], or None (auto-derived from label if null)
    label_aux_type: str = "skeleton"  # "skeleton", "sdt", or "none"
    mask: Any = None  # str, List[str], or None (Valid region mask)

    # Paths - JSON/filename-based datasets
    json: Optional[str] = None  # JSON file with image/label file lists
    image_key: str = "images"  # Key in JSON for image files
    label_key: str = "masks"  # Key in JSON for label files
    split_ratio: Optional[float] = None  # Auto split ratio (e.g., 0.9 = 90% train, 10% val)

    # Voxel resolution (physical dimensions in nm)
    resolution: Optional[List[float]] = None  # Data resolution [z, y, x] in nm

    # Sub-volume kept from every volume in this split, as
    # half-open voxel bounds (e.g. [z0, z1, y0, y1, x0, x1] for ZYX), applied identically
    # to image/label/label_aux/mask straight after read and before any other
    # transform. ``None`` (default) keeps the whole volume.
    #
    # For datasets whose annotation covers only part of the stored volume:
    # uniform patches over the full volume spend most of their loss mask on the
    # ignore sentinel, so cropping to the annotated region plus a context halo
    # raises the supervised fraction of every patch without rewriting the
    # volumes on disk. Every axis of the crop must be at least the read patch
    # size (``patch_size + target_context``) or the dataset would silently pad;
    # ``runtime.preflight`` enforces that.
    #
    # The pairs follow the stored spatial axes, before any transpose (XYZ
    # on NISB). Cached and lazy Zarr/H5 loaders share this convention.
    # Lazy datasets also check the full strided or augmentation-expanded read.
    crop: Optional[List[int]] = None

    # Skeleton ground-truth for NERL evaluation. str path (.pkl skeleton or
    # .npz ERLGraph), per-volume dict {volume_name: path}, or None.
    skeleton: Any = None
    skeleton_mask: Any = None

    # Optional per-volume name(s) used to build per-volume output subfolders
    # in test/tune modes. None → fallback to filename stem heuristics
    # (`utils/output_naming.resolve_dataset_volume_stems`). str → applied
    # to every dataset item. List[str] → indexed per item.
    # On data.train this field is advisory; train mode does not write
    # per-volume artifacts.
    name: Any = None  # str | List[str] | None — Any for OmegaConf


@dataclass
class FlipConfig:
    """Flip augmentation configuration."""

    enabled: bool = False
    prob: float = 0.5
    spatial_axis: Any = field(default_factory=lambda: [0, 1, 2])


@dataclass
class AffineConfig:
    """Affine augmentation configuration."""

    enabled: bool = False
    prob: float = 0.0
    # MONAI RandAffine ranges. rotate_range[0] rotates in the YX plane, so
    # [pi, 0, 0] keeps Z fixed. shear_range takes 3 or 6 coefficients; MONAI's
    # 3D shear matrix is [[1, c0, c1], [c2, 1, c3], [c4, c5, 1]] (row = output
    # axis ZYX), so three values shear Z by Y/X; [0, 0, 0, s, 0, s] shears in YX only.
    rotate_range: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale_range: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    shear_range: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # Use optional numba kernels for CPU float32 affine resampling.
    fast_resample: bool = False


@dataclass
class RotateConfig:
    """Rotation augmentation configuration."""

    enabled: bool = False
    prob: float = 0.5
    spatial_axes: Tuple[int, int] = (1, 2)


@dataclass
class AxisPermuteConfig:
    """Random spatial-axis permutation augmentation."""

    enabled: bool = False
    prob: float = 1.0
    include_identity: bool = True
    # Spatial axes (ZYX = 0, 1, 2) that may be exchanged. None = all three.
    # Use [1, 2] for anisotropic data so Z is never swapped with an in-plane axis.
    axes: Optional[List[int]] = None


@dataclass
class Rotate90AllConfig:
    """Sequential quarter-turn rotations over all 3D spatial plane pairs."""

    enabled: bool = False
    prob: float = 1.0
    include_identity: bool = True
    # Spatial axes (ZYX = 0, 1, 2) whose plane pairs may rotate. None = all three
    # planes. [1, 2] rotates in the YX plane only (anisotropic data).
    axes: Optional[List[int]] = None


@dataclass
class ElasticConfig:
    """Elastic deformation configuration."""

    enabled: bool = False
    prob: float = 0.0
    sigma_range: Tuple[float, float] = (3.0, 6.0)
    magnitude_range: Tuple[float, float] = (10.0, 20.0)


@dataclass
class IntensityConfig:
    """Intensity augmentation configuration."""

    enabled: bool = False
    gaussian_noise_prob: float = 0.5
    gaussian_noise_std: float = 0.1
    banis_style: bool = False
    mul_add_prob: float = 0.0
    mul_range: Tuple[float, float] = (0.9, 1.1)
    add_range: Tuple[float, float] = (-0.1, 0.1)
    shift_intensity_prob: float = 0.5
    shift_intensity_offset: float = 0.1
    contrast_prob: float = 0.5
    contrast_range: Tuple[float, float] = (0.9, 1.1)


@dataclass
class AlignedIntensityConfig:
    """Intensity jitter for ``normalize: aligned-u8`` (aligned_u8_v1) input.

    Runs after decode, so values are model units = aligned intensity r / 32
    (tissue median r = 1, i.e. ~1/32). Ranges are given in r units and divided
    by the codec ceiling, so they mean the same physical thing on every volume.
    Applied in acquisition order, each step independently with its own prob:

    1. blur: Gaussian, per-axis sigma ~ U(0, blur_sigma_max_zyx) voxels of the
       model grid (optics / PSF and fold mismatch);
    2. gain and offset: r * mul + add (flat-field, staining, noise-offset error);
    3. gamma: r ** gamma (contrast / texture);
    4. noise: SD s ~ U(0, noise_std_r_max) at r = 1. noise_model "shot" scales
       it by sqrt(r) (the v1 model: variance proportional to signal; ExPID82's fit
       gives ~0.25 r at the tissue median), "gaussian" keeps it flat.

    Output is clipped to [0, 1]. The generic ``intensity`` block (0-1 units) must
    stay off with aligned-u8; this block refuses any other normalization.
    """

    enabled: bool = False
    mul_add_prob: float = 0.5
    mul_range: Tuple[float, float] = (0.9, 1.1)
    add_range_r: Tuple[float, float] = (-0.1, 0.1)
    gamma_prob: float = 0.0
    gamma_range: Tuple[float, float] = (0.7, 1.4)
    blur_prob: float = 0.0
    blur_sigma_max_zyx: Tuple[float, float, float] = (1.0, 1.5, 1.5)
    noise_prob: float = 0.5
    noise_std_r_max: float = 0.25  # per-sample SD drawn from U(0, max), in r units at r = 1
    noise_model: str = "gaussian"  # "gaussian" (flat) or "shot" (SD proportional to sqrt(r))


@dataclass
class LabelAppearanceConfig:
    """Label-conditioned appearance family for microscopy domain transfer (e.g. confocal -> light-sheet).

    Randomises the image *where the labels say it matters* instead of fitting one forward model.
    Runs on the decoded aligned input (model units r / 32, tissue median r = 1) and the instance
    label, after the geometric augmentations and before ``aligned_intensity`` (which then adds
    blur, gain / offset, gamma and shot noise). Each op fires independently with its own prob:

    1. interior gain: labelled objects' interiors scaled by g ~ U(interior_gain_range), ramping
       from 1 at the object boundary to g at depth d ~ U(interior_depth_nm_range) nm; each object
       is touched with interior_object_prob and gets its own jitter (x U(1 -+ jitter)). The range
       spans both directions on purpose: S4 light-sheet interiors are brighter relative to p99
       but *lower* relative to the extracellular space than ExPID82 (DATA-030).
    2. rim gain: the labelled voxels within rim_width_nm of an object boundary (default one XY
       voxel) scaled by U(rim_gain_range).
    3. puncta soft-clip: above the patch's q-th percentile (q ~ U(puncta_knee_pct_range)) the
       slope becomes c ~ U(puncta_slope_range): compressed bright tails / sparse puncta.
    4. haze: r <- (1 - w) r + w G_sigma(r) + b, w ~ U(haze_weight_range), sigma ~ U(haze_sigma_nm_range)
       nm (isotropic in nm), b ~ U(haze_offset_r_range) r units: out-of-focus light lifting the lows.
    5. Z-only blur: Gaussian along Z only, sigma ~ U(zblur_sigma_nm_range) nm. Light-sheet S4 keeps its
       XY texture but is far more coherent across planes than confocal ExPID82 decimated to the same
       grid; aligned_intensity's blur acts on XY and Z together and cannot produce that.
    6. Z-correlated noise: Gaussian noise smoothed with sigma (U(znoise_corr_z_range), znoise_corr_xy)
       voxels, renormalised, SD ~ U(0, znoise_std_r_max) at r = 1 (times sqrt(r) for "shot"):
       fused multi-view light-sheet noise.
    7. PSF (off by default; runs after 5, before 6): anisotropic Gaussian, sigma_xy ~ U(psf_sigma_xy_nm_range),
       sigma_z ~ U(psf_sigma_z_nm_range) nm. With psf_vary_prob a second PSF is drawn and the two are
       blended along a random direction, so the PSF varies *within* the patch (fused multi-camera
       light-sheet, sheet waist). Set the ranges from a measured target PSF, not by eye.
    haze_sigma_z_planes_range gives op 4 a Z extent in planes (thick-sheet out-of-focus light).

    Labelled-only ops (1, 2) never touch label 0. Where the GT is sparse (ExPID82 is ~57 %
    labelled), interior_object_prob < 1 and a gain range on both sides of 1 keep brightness from
    becoming a "this is a labelled object" cue. voxel_size_zyx_nm is the model grid the patch
    is on (train resolution x read_stride) and is required when enabled.
    """

    enabled: bool = False
    voxel_size_zyx_nm: Optional[List[float]] = None
    interior_prob: float = 0.5
    interior_gain_range: Tuple[float, float] = (0.75, 1.5)
    interior_depth_nm_range: Tuple[float, float] = (30.0, 60.0)
    interior_object_prob: float = 0.7
    interior_object_jitter: float = 0.1
    rim_prob: float = 0.5
    rim_gain_range: Tuple[float, float] = (0.8, 1.3)
    rim_width_nm: Optional[float] = None  # None = one XY voxel
    puncta_prob: float = 0.5
    puncta_knee_pct_range: Tuple[float, float] = (99.0, 99.9)
    puncta_slope_range: Tuple[float, float] = (0.1, 0.5)
    haze_prob: float = 0.5
    haze_weight_range: Tuple[float, float] = (0.0, 0.6)
    haze_sigma_nm_range: Tuple[float, float] = (50.0, 300.0)
    haze_offset_r_range: Tuple[float, float] = (0.0, 0.3)
    zblur_prob: float = 0.5
    zblur_sigma_nm_range: Tuple[float, float] = (36.0, 72.0)
    znoise_prob: float = 0.5
    znoise_std_r_max: float = 0.05
    znoise_corr_z_range: Tuple[float, float] = (2.0, 3.0)
    znoise_corr_xy: float = 0.5
    znoise_model: str = "shot"  # "shot" (SD x sqrt(r)) or "gaussian"
    # None = haze is isotropic in nm (above). A range = the haze Gaussian's Z sigma in planes
    # (XY stays haze_sigma_nm_range): a sheet thicker than the Z step lights the neighbouring planes.
    haze_sigma_z_planes_range: Optional[Tuple[float, float]] = None
    psf_prob: float = 0.0
    psf_sigma_xy_nm_range: Tuple[float, float] = (0.0, 0.0)
    psf_sigma_z_nm_range: Tuple[float, float] = (0.0, 0.0)
    psf_vary_prob: float = (
        0.0  # given the PSF op fires: blend two PSF draws along a random direction
    )


@dataclass
class ViewDropoutConfig:
    """Drop exactly one input view for robustness to degraded acquisitions."""

    enabled: bool = False
    prob: float = 0.0
    channels: List[int] = field(default_factory=lambda: [0, 1])
    fill_value: float = 0.0


@dataclass
class MisalignmentConfig:
    """Misalignment augmentation configuration."""

    enabled: bool = False
    prob: float = 0.0
    displacement: int = 16
    rotate_ratio: float = 0.0


@dataclass
class MissingSectionConfig:
    """Missing section augmentation configuration."""

    enabled: bool = False
    prob: float = 0.0
    num_sections: Any = 2
    full_section_prob: float = 0.5
    partial_ratio_range: Tuple[float, float] = (0.25, 0.75)
    fill_value_range: Tuple[float, float] = (0.0, 1.0)


@dataclass
class LostSectionConfig:
    """Lost section augmentation configuration."""

    enabled: bool = False
    prob: float = 0.0
    num_sections: Any = 1
    mode: str = "random_neighbor"


@dataclass
class SliceShiftConfig:
    """BANIS-style independent per-slice shift augmentation."""

    enabled: bool = False
    prob: float = 0.0
    slice_prob: float = 0.05
    shift_magnitude: int = 10
    spatial_axis: Any = field(default_factory=lambda: [0, 1, 2])
    wrap: bool = True


@dataclass
class SliceDropConfig:
    """BANIS-style independent per-slice drop augmentation."""

    enabled: bool = False
    prob: float = 0.0
    slice_prob: float = 0.05
    spatial_axis: Any = field(default_factory=lambda: [0, 1, 2])
    fill_value: float = 0.0
    preserve_boundaries: bool = False


@dataclass
class SliceShiftZConfig:
    """Legacy z-only misalignment artifact with clearer naming."""

    enabled: bool = False
    prob: float = 0.0
    displacement: int = 16
    rotate_ratio: float = 0.0


@dataclass
class SliceDropZConfig:
    """Legacy z-only missing-section artifact with clearer naming."""

    enabled: bool = False
    prob: float = 0.0
    num_sections: Any = 2
    full_section_prob: float = 0.5
    partial_ratio_range: Tuple[float, float] = (0.25, 0.75)
    fill_value_range: Tuple[float, float] = (0.0, 1.0)


@dataclass
class MotionBlurConfig:
    """Out-of-focus blur augmentation configuration."""

    enabled: bool = False
    prob: float = 0.0
    sections: Any = (1, 3)
    kernel_size: int = 9
    sigma_range: Tuple[float, float] = (1.0, 3.0)
    full_section_prob: float = 0.5
    partial_ratio_range: Tuple[float, float] = (0.25, 0.75)


@dataclass
class CutNoiseConfig:
    """Cut noise augmentation configuration."""

    enabled: bool = False
    prob: float = 0.0
    length_ratio: Tuple[float, float] = (0.1, 0.4)
    noise_scale: Tuple[float, float] = (0.05, 0.15)


@dataclass
class CutBlurConfig:
    """Cut blur augmentation configuration."""

    enabled: bool = False
    prob: float = 0.0
    length_ratio: Tuple[float, float] = (0.1, 0.4)
    down_ratio_range: Tuple[float, float] = (2.0, 8.0)
    downsample_z: bool = False


@dataclass
class MissingPartsConfig:
    """Missing parts augmentation configuration."""

    enabled: bool = False
    prob: float = 0.0
    hole_range: Tuple[float, float] = (0.1, 0.3)


@dataclass
class MixupConfig:
    """Mixup augmentation configuration."""

    enabled: bool = False
    alpha: float = 0.2
    prob: float = 0.0
    alpha_range: Tuple[float, float] = (0.1, 0.4)


@dataclass
class CopyPasteConfig:
    """Copy-paste augmentation configuration."""

    enabled: bool = False
    prob: float = 0.0
    max_obj_ratio: float = 0.05
    rotation_angles: Tuple[int, int, int] = (0, 90, 180)
    border: int = 8


@dataclass
class StripeConfig:
    """Stripe artifact augmentation configuration.

    Simulates stripe artifacts often seen in microscopy images.
    """

    enabled: bool = False
    prob: float = 0.0
    num_stripes_range: Tuple[int, int] = (1, 5)
    thickness_range: Tuple[int, int] = (1, 3)
    intensity_range: Tuple[float, float] = (0.7, 1.3)
    angle_range: Tuple[float, float] = (-10.0, 10.0)
    orientation: str = "random"
    mode: str = "multiply"


@dataclass
class AugmentationConfig:
    """Data augmentation configuration.

    Comprehensive augmentation pipeline for training data including geometric,
    intensity, and artifact simulation augmentations. Each augmentation is
    individually controlled via its ``enabled`` flag.
    """

    # Execution backend: "monai" (default legacy CPU MONAI pipeline) or "native"
    # (GPU-first batched pipeline in ``connectomics/augment/`` with over-cropping).
    backend: str = "monai"
    # When backend == "native", expand dataset crops by each spatial transform's
    # required halo so warps/misalignments sample real border tissue.
    overcrop: bool = True
    # Native elastic displacement field generator: "coarse" or "simplex".
    elastic_mode: str = "coarse"

    # Mutual exclusion for the legacy/heavier defect family. BANIS-style
    # slice_drop/slice_shift remain independent to match their original event
    # model and are not included in this OneOf group.
    defect_mutex: bool = False

    # Individual augmentation blocks (disabled unless enabled: true is set)
    flip: FlipConfig = field(default_factory=FlipConfig)
    axis_permute: AxisPermuteConfig = field(default_factory=AxisPermuteConfig)
    rotate90_all: Rotate90AllConfig = field(default_factory=Rotate90AllConfig)
    affine: AffineConfig = field(default_factory=AffineConfig)
    rotate: RotateConfig = field(default_factory=RotateConfig)
    elastic: ElasticConfig = field(default_factory=ElasticConfig)
    intensity: IntensityConfig = field(default_factory=IntensityConfig)
    aligned_intensity: AlignedIntensityConfig = field(default_factory=AlignedIntensityConfig)
    label_appearance: LabelAppearanceConfig = field(default_factory=LabelAppearanceConfig)
    view_dropout: ViewDropoutConfig = field(default_factory=ViewDropoutConfig)

    # Artifact simulation augmentations
    slice_shift: SliceShiftConfig = field(default_factory=SliceShiftConfig)
    slice_drop: SliceDropConfig = field(default_factory=SliceDropConfig)
    slice_shift_z: SliceShiftZConfig = field(default_factory=SliceShiftZConfig)
    slice_drop_z: SliceDropZConfig = field(default_factory=SliceDropZConfig)

    # Backward-compatible aliases for legacy z-only artifact names.
    misalignment: MisalignmentConfig = field(default_factory=MisalignmentConfig)
    missing_section: MissingSectionConfig = field(default_factory=MissingSectionConfig)
    lost_section: LostSectionConfig = field(default_factory=LostSectionConfig)
    motion_blur: MotionBlurConfig = field(default_factory=MotionBlurConfig)
    cut_noise: CutNoiseConfig = field(default_factory=CutNoiseConfig)
    cut_blur: CutBlurConfig = field(default_factory=CutBlurConfig)
    missing_parts: MissingPartsConfig = field(default_factory=MissingPartsConfig)
    stripe: StripeConfig = field(default_factory=StripeConfig)

    # Advanced augmentations
    mixup: MixupConfig = field(default_factory=MixupConfig)
    copy_paste: CopyPasteConfig = field(default_factory=CopyPasteConfig)


@dataclass
class DataConfig:
    """Dataset and data loading configuration.

    Comprehensive configuration for data loading, preprocessing, augmentation,
    and dataset management. Supports both volume-based and file-based datasets
    with extensive transformation and augmentation options.

    Key Features:
    - Support for volume-based and JSON-based datasets
    - Configurable data augmentation pipelines
    - Multi-channel label transformations
    - Train/validation splitting options
    - Caching and performance optimization
    - 2D data support with do_2d parameter
    """

    # Root path prepended to train/val/test split paths (empty = no prefix)
    root_path: str = ""

    # Train/Val Split (inspired by DeepEM)
    split_enabled: bool = False  # Enable automatic train/val split (default: False)
    split_train_range: List[float] = field(default_factory=lambda: [0.0, 0.8])  # Train: 0-80%
    split_val_range: List[float] = field(default_factory=lambda: [0.8, 1.0])  # Val: 80-100%
    split_axis: int = 0  # Axis to split along (0=Z, 1=Y, 2=X)
    split_pad_val: bool = True  # Pad validation to patch_size if smaller
    split_pad_mode: str = "reflect"  # Padding mode: 'reflect', 'replicate', 'constant'

    # Structured train/val input configuration
    train: DataInputConfig = field(default_factory=DataInputConfig)
    val: DataInputConfig = field(default_factory=DataInputConfig)
    # Optional explicit test split for inference-mode datasets.
    # If left empty, runtime falls back to `val`.
    test: DataInputConfig = field(default_factory=DataInputConfig)

    # Data loading
    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)

    # Data transformation (applied to image/label/mask)
    data_transform: DataTransformConfig = field(default_factory=DataTransformConfig)

    # Image transformation (applied to image only)
    image_transform: ImageTransformConfig = field(default_factory=ImageTransformConfig)

    # nnU-Net-style preprocessing
    nnunet_preprocessing: NNUNetPreprocessingConfig = field(
        default_factory=NNUNetPreprocessingConfig
    )

    # Mask-specific transformation (overrides data_transform for masks when present)
    mask_transform: Optional[DataTransformConfig] = None

    # Multi-channel label transformation (for affinity maps, distance transforms, etc.)
    label_transform: LabelTransformConfig = field(default_factory=LabelTransformConfig)

    # Augmentation configuration (nested under data in YAML)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
