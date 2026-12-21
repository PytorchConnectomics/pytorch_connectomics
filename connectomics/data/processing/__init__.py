from importlib import import_module

# Core processing functions
from .bbox import bbox_ND, crop_ND, replace_ND
from .iou import seg_to_iou, segs_to_iou

# Utility functions used by decoding
from .misc import get_seg_type

# MONAI transforms and the pipeline builder need torch; the numpy kernels above are
# also used by decoding and error correction, which must import without it.
_LAZY_EXPORTS = {
    "BBoxInstanceProcessor": "connectomics.data.processing.bbox_processor",
    "BBoxProcessorConfig": "connectomics.data.processing.bbox_processor",
    "LsdExtractor": "connectomics.data.processing.lsd",
    "seg_to_lsd": "connectomics.data.processing.lsd",
    "create_label_transform_pipeline": "connectomics.data.processing.build",
    "NNUNetPreprocessd": "connectomics.data.processing.nnunet_preprocess",
    "restore_prediction_to_input_space": "connectomics.data.processing.nnunet_preprocess",
    "ComputeBinaryRatioWeightd": "connectomics.data.processing.transforms",
    "ComputeUNet3DWeightd": "connectomics.data.processing.transforms",
    "DecodeQuantized": "connectomics.data.processing.transforms",
    "EnergyQuantized": "connectomics.data.processing.transforms",
    "MultiTaskLabelTransformd": "connectomics.data.processing.transforms",
    "SegDilationd": "connectomics.data.processing.transforms",
    "SegErosiond": "connectomics.data.processing.transforms",
    "SegErosionInstanced": "connectomics.data.processing.transforms",
    "SegSelectiond": "connectomics.data.processing.transforms",
    "SegToAffinityMapd": "connectomics.data.processing.transforms",
    "SegToBinaryMaskd": "connectomics.data.processing.transforms",
    "SegToFlowFieldd": "connectomics.data.processing.transforms",
    "SegToInstanceBoundaryMaskd": "connectomics.data.processing.transforms",
    "SegToInstanceEDTd": "connectomics.data.processing.transforms",
    "SegToLocalShapeDescriptord": "connectomics.data.processing.transforms",
    "SegToSemanticEDTd": "connectomics.data.processing.transforms",
    "SegToSkeletonAwareEDTd": "connectomics.data.processing.transforms",
    "SegToSmallObjectd": "connectomics.data.processing.transforms",
    "SegToSynapticPolarityd": "connectomics.data.processing.transforms",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    # Bbox processing
    "BBoxProcessorConfig",
    "BBoxInstanceProcessor",
    # Utility helpers
    "get_seg_type",
    "bbox_ND",
    "crop_ND",
    "replace_ND",
    # MONAI transforms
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
    "LsdExtractor",
    "seg_to_lsd",
    "ComputeBinaryRatioWeightd",
    "ComputeUNet3DWeightd",
    "SegErosiond",
    "SegDilationd",
    "SegErosionInstanced",
    "EnergyQuantized",
    "DecodeQuantized",
    "SegSelectiond",
    "MultiTaskLabelTransformd",
    "NNUNetPreprocessd",
    "restore_prediction_to_input_space",
    # Pipelines
    "create_label_transform_pipeline",
    # IoU
    "seg_to_iou",
    "segs_to_iou",
]
