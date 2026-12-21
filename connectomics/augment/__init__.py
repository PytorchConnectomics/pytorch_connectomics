"""Standalone GPU-first 3D connectomics augmentation & target package.

Strictly isolated from MONAI, Lightning, OmegaConf, and the rest of
``connectomics.*`` (depends only on Python stdlib, NumPy, and PyTorch).
"""

from .defects import (
    BoxOcclusion,
    LostSection,
    OutOfFocusBlur,
    SectionGap,
    SliceDropAll,
    SliceDropZ,
    SliceShiftAll,
    SliceShiftZ,
)
from .geometry import (
    ANISO_16_SYMMETRIES,
    ISO_48_SYMMETRIES,
    FusedSpatialWarp,
)
from .intensity import (
    BrightnessContrastGamma,
    FIBSEMDegradation,
    GaussianNoise,
)
from .relabel import (
    FLOAT32_EXACT_INT_MAX,
    normalize_image_gpu,
    relabel_patch_local,
)
from .spec import (
    BatchSample,
    BatchTransform,
    Compose,
    CropMargin,
    OneOf,
    Shape3D,
    center_crop_5d,
    make_rng,
)
from .targets import (
    GPUTargetGenerator,
    seg_erosion_instance_gpu,
    seg_to_affinity_gpu,
    seg_to_binary_gpu,
)

__all__ = [
    "ANISO_16_SYMMETRIES",
    "BatchSample",
    "BatchTransform",
    "BoxOcclusion",
    "BrightnessContrastGamma",
    "Compose",
    "CropMargin",
    "FIBSEMDegradation",
    "FLOAT32_EXACT_INT_MAX",
    "FusedSpatialWarp",
    "GPUTargetGenerator",
    "GaussianNoise",
    "ISO_48_SYMMETRIES",
    "LostSection",
    "OneOf",
    "OutOfFocusBlur",
    "SectionGap",
    "Shape3D",
    "SliceDropAll",
    "SliceDropZ",
    "SliceShiftAll",
    "SliceShiftZ",
    "center_crop_5d",
    "make_rng",
    "normalize_image_gpu",
    "relabel_patch_local",
    "seg_erosion_instance_gpu",
    "seg_to_affinity_gpu",
    "seg_to_binary_gpu",
]
