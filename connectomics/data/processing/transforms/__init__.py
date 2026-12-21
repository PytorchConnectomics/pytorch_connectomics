"""
MONAI-native transforms for PyTorch Connectomics processing.

This module provides MONAI MapTransform implementations of all the processing
functions previously handled by the custom DataProcessor system.
"""

from .masks import (
    LeadingSpatialCropd,
    RelabelConnectedComponentsd,
    SegDilationd,
    SegErosiond,
    SegErosionInstanced,
    SegSelectiond,
    SegToBinaryMaskd,
    SegToInstanceBoundaryMaskd,
)
from .targets import (
    DecodeQuantized,
    EnergyQuantized,
    MultiTaskLabelTransformd,
    SegToAffinityMapd,
    SegToFlowFieldd,
    SegToInstanceEDTd,
    SegToLocalShapeDescriptord,
    SegToSemanticEDTd,
    SegToSkeletonAwareEDTd,
    SegToSmallObjectd,
    SegToSynapticPolarityd,
)
from .weights import ComputeBinaryRatioWeightd, ComputeUNet3DWeightd

__all__ = [
    "SegToBinaryMaskd",
    "SegToAffinityMapd",
    "SegToInstanceBoundaryMaskd",
    "SegToInstanceEDTd",
    "SegToSkeletonAwareEDTd",
    "SegToSemanticEDTd",
    "SegToFlowFieldd",
    "SegToSynapticPolarityd",
    "SegToSmallObjectd",
    "SegToLocalShapeDescriptord",
    "ComputeBinaryRatioWeightd",
    "ComputeUNet3DWeightd",
    "SegErosiond",
    "SegDilationd",
    "SegErosionInstanced",
    "RelabelConnectedComponentsd",
    "LeadingSpatialCropd",
    "EnergyQuantized",
    "DecodeQuantized",
    "SegSelectiond",
    "MultiTaskLabelTransformd",
]
