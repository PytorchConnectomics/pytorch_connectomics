"""Evaluation stage orchestration."""

from importlib import import_module

from .context import EvaluationContext

_LAZY_EXPORTS = {
    "evaluate_directory": "connectomics.evaluation.curvilinear",
    "evaluate_file_pair": "connectomics.evaluation.curvilinear",
    "compute_test_metrics": "connectomics.evaluation.report",
    "configured_evaluation_metrics": "connectomics.evaluation.report",
    "evaluation_metric_requested": "connectomics.evaluation.report",
    "save_metrics_to_file": "connectomics.evaluation.report",
    "EvaluationStageResult": "connectomics.evaluation.stage",
    "run_evaluation_stage": "connectomics.evaluation.stage",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    "EvaluationContext",
    "EvaluationStageResult",
    "compute_test_metrics",
    "configured_evaluation_metrics",
    "evaluation_metric_requested",
    "run_evaluation_stage",
    "save_metrics_to_file",
    "evaluate_file_pair",
    "evaluate_directory",
]
