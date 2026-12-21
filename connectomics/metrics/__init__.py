"""
Evaluation metrics for PyTorch Connectomics.

This package provides comprehensive evaluation metrics:
- metrics_seg.py: Segmentation metrics (Adapted Rand, VOI, instance matching)
- metrics_skel.py: Skeleton-based metrics for curvilinear structures
- nerl.py: NERL scoring helpers backed by em_erl
- oracle.py: oracle-merge transform (attainable false-merge-free ceiling)
- tube.py: GT-free completeness and geometric analysis for tube-like structures
- unsupervised/: physical morphology, skeleton arbors and no-GT candidate classes

Note: PyTorch Lightning handles training monitoring and logging.

Import patterns:
    from connectomics.metrics import AdaptedRandError, VariationOfInformation
    from connectomics.metrics import evaluate_image_pair
    from connectomics.evaluation import evaluate_directory
    from connectomics.metrics.segmentation_numpy import adapted_rand, instance_matching
"""

from importlib import import_module

from .oracle import oracle_merge_segmentation

# torchmetrics wrappers need torch; the numpy metrics above do not.
_LAZY_EXPORTS = {
    "NerlGraphOptions": "connectomics.metrics.nerl",
    "NerlScoreResult": "connectomics.metrics.nerl",
    "compute_nerl_score": "connectomics.metrics.nerl",
    "compute_nerl_score_details": "connectomics.metrics.nerl",
    "import_em_erl": "connectomics.metrics.nerl",
    "evaluate_image_pair": "connectomics.metrics.metrics_skel",
    "adapted_rand": "connectomics.metrics.segmentation_numpy",
    "instance_matching": "connectomics.metrics.segmentation_numpy",
    "instance_matching_simple": "connectomics.metrics.segmentation_numpy",
    "matching_criteria": "connectomics.metrics.segmentation_numpy",
    "TubeAnalysis": "connectomics.metrics.tube",
    "TubeAnalysisConfig": "connectomics.metrics.tube",
    "TubeAnalysisSummary": "connectomics.metrics.tube",
    "TubeRecord": "connectomics.metrics.tube",
    "analyze_tubes": "connectomics.metrics.tube",
    "completeness_report": "connectomics.metrics.tube",
    "format_tube_analysis": "connectomics.metrics.tube",
    "AdaptedRandError": "connectomics.metrics.metrics_seg",
    "InstanceAccuracy": "connectomics.metrics.metrics_seg",
    "InstanceAccuracySimple": "connectomics.metrics.metrics_seg",
    "VariationOfInformation": "connectomics.metrics.metrics_seg",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    # Segmentation metrics (numpy)
    "adapted_rand",
    "instance_matching",
    "instance_matching_simple",
    "matching_criteria",
    # Segmentation metrics (torchmetrics wrappers)
    "AdaptedRandError",
    "VariationOfInformation",
    "InstanceAccuracy",
    "InstanceAccuracySimple",
    # Skeleton metrics
    "evaluate_image_pair",
    # NERL metrics
    "NerlGraphOptions",
    "NerlScoreResult",
    "compute_nerl_score",
    "compute_nerl_score_details",
    "import_em_erl",
    # Oracle ceilings / GT-free rankers
    "oracle_merge_segmentation",
    "TubeAnalysis",
    "TubeAnalysisConfig",
    "TubeAnalysisSummary",
    "TubeRecord",
    "analyze_tubes",
    "completeness_report",
    "format_tube_analysis",
]
