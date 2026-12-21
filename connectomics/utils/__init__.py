"""
Shared cross-cutting utilities for PyTorch Connectomics.

This package contains only genuinely cross-cutting helpers used by 2+ packages:
- channel_slices.py: Channel selector parsing and resolution (inference, data, training)
- decode_spec.py: Decode step/graph specs normalized from config (decoding, naming, evaluation)
- label_overlap.py: Label overlap computation (metrics, decoding)
- model_outputs.py: Model-output head selection helpers (config, training, inference)
- output_naming.py: Artifact naming contract (inference, evaluation, training, runtime)
- path_utils.py: File path / glob expansion (training, naming, runtime)
- provenance.py: Cache provenance records and verification (inference, runtime)
- tta_combinations.py: TTA flip/rotation combinations (inference, naming)
- torch_safe_globals.py: Checkpoint safe-global registration (training, runtime)
"""

from importlib import import_module

from .channel_slices import (
    infer_min_required_channels,
    normalize_channel_range_selector,
    normalize_channel_selector,
    resolve_channel_index,
    resolve_channel_indices,
    resolve_channel_range,
)
from .label_overlap import compute_label_overlap

# Model-output helpers need torch; resolve them on first use so torch-free packages
# (chunked, decoding, error_correction) can import connectomics.utils.
_LAZY_EXPORTS = {
    "get_model_head_names": "connectomics.utils.model_outputs",
    "get_total_model_head_channels": "connectomics.utils.model_outputs",
    "resolve_configured_output_channels": "connectomics.utils.model_outputs",
    "resolve_configured_output_head": "connectomics.utils.model_outputs",
    "resolve_head_target_slice": "connectomics.utils.model_outputs",
    "resolve_output_channels": "connectomics.utils.model_outputs",
    "resolve_output_head": "connectomics.utils.model_outputs",
    "resolve_output_heads": "connectomics.utils.model_outputs",
    "select_output_tensor": "connectomics.utils.model_outputs",
    "unwrap_main_output": "connectomics.utils.model_outputs",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    "infer_min_required_channels",
    "normalize_channel_range_selector",
    "normalize_channel_selector",
    "resolve_channel_index",
    "resolve_channel_indices",
    "resolve_channel_range",
    "compute_label_overlap",
    "get_model_head_names",
    "get_total_model_head_channels",
    "resolve_configured_output_channels",
    "resolve_configured_output_head",
    "resolve_head_target_slice",
    "resolve_output_channels",
    "resolve_output_head",
    "resolve_output_heads",
    "select_output_tensor",
    "unwrap_main_output",
]
