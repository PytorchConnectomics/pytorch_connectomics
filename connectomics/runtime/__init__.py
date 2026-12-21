"""Runtime and CLI support helpers."""

from importlib import import_module

_LAZY_EXPORTS = {
    "handle_test_cache_hit": "connectomics.runtime.cache_resolver",
    "has_assigned_test_shard": "connectomics.runtime.sharding",
    "load_and_apply_best_params": "connectomics.runtime.tune_runner",
    "maybe_enable_independent_test_sharding": "connectomics.runtime.sharding",
    "maybe_limit_test_devices": "connectomics.runtime.sharding",
    "parse_args": "connectomics.runtime.cli",
    "preflight_check": "connectomics.runtime.preflight",
    "preflight_test_cache_hit": "connectomics.runtime.cache_resolver",
    "print_preflight_issues": "connectomics.runtime.preflight",
    "resolve_test_stage_runtime": "connectomics.runtime.sharding",
    "run_tuning": "connectomics.runtime.tune_runner",
    "setup_config": "connectomics.runtime.cli",
    "shard_test_datamodule": "connectomics.runtime.sharding",
    "temporary_tuning_inference_overrides": "connectomics.runtime.tune_runner",
    "try_cache_only_test_execution": "connectomics.runtime.cache_resolver",
    "try_skip_tune_with_cached_results": "connectomics.runtime.tune_runner",
    "validate_runtime_coherence": "connectomics.runtime.preflight",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    "handle_test_cache_hit",
    "has_assigned_test_shard",
    "load_and_apply_best_params",
    "maybe_enable_independent_test_sharding",
    "maybe_limit_test_devices",
    "parse_args",
    "preflight_test_cache_hit",
    "preflight_check",
    "print_preflight_issues",
    "resolve_test_stage_runtime",
    "run_tuning",
    "setup_config",
    "shard_test_datamodule",
    "temporary_tuning_inference_overrides",
    "try_cache_only_test_execution",
    "try_skip_tune_with_cached_results",
    "validate_runtime_coherence",
]
