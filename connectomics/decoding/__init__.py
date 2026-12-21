"""Decoding package for PyTorch Connectomics.

Subpackages:
    decoders/    - Segmentation decoder implementations
    postprocess.py - Post-processing utilities for segmentation refinement
    tuning/      - Hyperparameter tuning for decoding parameters
"""

# --- Framework / Infrastructure ---
from .output import write_decoded_outputs
from .pipeline import (
    apply_decode_mode,
    apply_decode_pipeline,
)
from .registry import (
    _BUILTIN_MODULES,
    DecoderRegistry,
    _load_feature,
    get_decoder,
    list_decoders,
    register_builtin_decoders,
    register_decoder,
)
from .stage import (
    DecodingStageResult,
    apply_decoding_postprocessing,
    run_decoding_stage,
)

__all__ = [
    # Registry / pipeline
    "DecoderRegistry",
    "register_decoder",
    "register_builtin_decoders",
    "get_decoder",
    "list_decoders",
    "apply_decode_pipeline",
    "apply_decode_mode",
    "DecodingStageResult",
    "apply_decoding_postprocessing",
    "run_decoding_stage",
    "write_decoded_outputs",
    # Segmentation decoding
    "decode_instance_binary_contour_distance",
    "decode_affinity_cc",
    "decode_distance_watershed",
    "decode_waterz",
    "longrange_guided_split",
    "segmentation_grow",
    "branch_merge",
    "branch_split",
    "decode_abiss",
    # Synapse decoding
    "polarity2instance",
    # Post-processing
    "binarize_and_median",
    "remove_masks",
    "add_masks",
    "merge_masks",
    "watershed_split",
    "stitch_3d",
    "intersection_over_union",
    "apply_binary_postprocessing",
    # Cell-type classification and class-specific error correction
    "CELL_TYPES",
    "MorphCellTypeConfig",
    "SegmentMorphology",
    "classify_segments",
    "CellTypeECConfig",
    "CellTypeECReport",
    "correct_by_cell_type",
    # Utilities
    "cast2dtype",
    "remove_small_instances",
    "remove_large_instances",
    "merge_small_objects",
]

_LAZY_EXPORTS = {
    "add_masks": "connectomics.decoding.postprocess",
    "apply_binary_postprocessing": "connectomics.decoding.postprocess",
    "binarize_and_median": "connectomics.decoding.postprocess",
    "intersection_over_union": "connectomics.decoding.postprocess",
    "merge_masks": "connectomics.decoding.postprocess",
    "remove_masks": "connectomics.decoding.postprocess",
    "stitch_3d": "connectomics.decoding.postprocess",
    "watershed_split": "connectomics.decoding.postprocess",
    "cast2dtype": "connectomics.decoding.utils",
    "merge_small_objects": "connectomics.decoding.utils",
    "remove_large_instances": "connectomics.decoding.utils",
    "CELL_TYPES": "connectomics.decoding.morph_celltype",
    "MorphCellTypeConfig": "connectomics.decoding.morph_celltype",
    "SegmentMorphology": "connectomics.decoding.morph_celltype",
    "classify_segments": "connectomics.decoding.morph_celltype",
    "CellTypeECConfig": "connectomics.decoding.morph_celltype_ec",
    "CellTypeECReport": "connectomics.decoding.morph_celltype_ec",
    "correct_by_cell_type": "connectomics.decoding.morph_celltype_ec",
    **{name: module for name, module in _BUILTIN_MODULES.items() if name in __all__},
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = _load_feature(module_name, name)
    globals()[name] = value
    return value
