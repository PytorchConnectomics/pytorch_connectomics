"""Decoder registry for configurable decode pipelines."""

from __future__ import annotations

from functools import wraps
from importlib import import_module
from typing import Dict, List

from .base import DecodeFunction, GraphOp


def as_graph_op(fn: DecodeFunction) -> GraphOp:
    """Wrap a unary decoder so it satisfies the graph-op call contract."""

    @wraps(fn)
    def _wrapped(inputs, **kwargs):
        if len(inputs) != 1:
            raise ValueError(
                f"Unary decoder '{getattr(fn, '__name__', type(fn).__name__)}' "
                f"expects exactly one input, got {len(inputs)}."
            )
        return fn(inputs[0], **kwargs)

    return _wrapped


def as_binary_graph_op(fn) -> GraphOp:
    """Wrap a two-array decoder so it satisfies the graph-op call contract."""

    @wraps(fn)
    def _wrapped(inputs, **kwargs):
        if len(inputs) != 2:
            raise ValueError(
                f"Binary decoder '{getattr(fn, '__name__', type(fn).__name__)}' "
                f"expects exactly two inputs, got {len(inputs)}."
            )
        return fn(inputs[0], inputs[1], **kwargs)

    return _wrapped


class DecoderRegistry:
    """Name -> decoder function registry."""

    def __init__(self) -> None:
        # Built-in entries start as module paths and resolve on first selection.
        self._decoders: Dict[str, GraphOp | str] = {}

    def register(self, name: str, fn: DecodeFunction, *, overwrite: bool = False) -> None:
        """Register a decoder function."""
        self.register_graph_op(name, as_graph_op(fn), overwrite=overwrite)

    def register_graph_op(self, name: str, fn: GraphOp, *, overwrite: bool = False) -> None:
        """Register a native graph operation without unary wrapping."""
        if not name or not isinstance(name, str):
            raise ValueError("Decoder name must be a non-empty string.")
        if not callable(fn):
            raise TypeError(f"Decoder '{name}' must be callable.")

        existing = self._decoders.get(name)
        if existing is not None and not overwrite and existing is not fn:
            raise ValueError(
                f"Decoder '{name}' already registered. Use overwrite=True to replace it."
            )
        self._decoders[name] = fn

    def get(self, name: str) -> GraphOp:
        """Get decoder function by name."""
        try:
            entry = self._decoders[name]
        except KeyError as exc:
            available = ", ".join(self.available())
            raise KeyError(f"Unknown decoder '{name}'. Available decoders: [{available}]") from exc
        if not isinstance(entry, str):
            return entry
        symbol = (
            "decode_instance_binary_contour_distance"
            if name == "decode_binary_contour_distance_watershed"
            else "decode_cell_type_correction"
            if name == "correct_by_cell_type"
            else name
        )
        fn = _load_feature(entry, symbol)
        if name == "combine_split":
            op = fn
        elif name.startswith("branch_"):
            op = as_binary_graph_op(fn)
        else:
            op = as_graph_op(fn)
        self._decoders[name] = op
        return op

    def available(self) -> List[str]:
        """Return registered decoder names."""
        return sorted(self._decoders)


DEFAULT_DECODER_REGISTRY = DecoderRegistry()
_BUILTINS_REGISTERED = False


def register_decoder(name: str, fn: DecodeFunction, *, overwrite: bool = False) -> None:
    """Register decoder in the default registry."""
    DEFAULT_DECODER_REGISTRY.register(name, fn, overwrite=overwrite)


def register_graph_op(name: str, fn: GraphOp, *, overwrite: bool = False) -> None:
    """Register a native graph operation in the default registry."""
    DEFAULT_DECODER_REGISTRY.register_graph_op(name, fn, overwrite=overwrite)


def get_decoder(name: str) -> GraphOp:
    """Get decoder from the default registry."""
    ensure_builtin_decoders_registered()
    return DEFAULT_DECODER_REGISTRY.get(name)


def list_decoders() -> List[str]:
    """List names in the default registry."""
    ensure_builtin_decoders_registered()
    return DEFAULT_DECODER_REGISTRY.available()


def ensure_builtin_decoders_registered() -> None:
    """Register built-in decoders on first use."""
    register_builtin_decoders()


def register_builtin_decoders() -> None:
    """Populate registry with built-in decoders."""
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return

    # Resolve only the selected op. In particular, array-only graph nodes do
    # not require the segmentation or branch postprocessing dependencies.
    DEFAULT_DECODER_REGISTRY._decoders.update(_BUILTIN_MODULES)
    _BUILTINS_REGISTERED = True


def _load_feature(module_name: str, name: str):
    try:
        return getattr(import_module(module_name), name)
    except ModuleNotFoundError as exc:
        packages = {"skimage": "scikit-image", "scipy": "scipy", "mahotas": "mahotas"}
        if exc.name not in packages:
            raise
        package = packages[exc.name]
        raise ImportError(
            f"{name} requires {package}. Install with: pip install {package}"
        ) from exc


_BUILTIN_MODULES = {
    "remove_small_instances": "connectomics.decoding.utils",
    "branch_merge": "connectomics.decoding.decoders.branch.merge",
    "branch_split": "connectomics.decoding.decoders.branch.split",
    "decode_abiss": "connectomics.decoding.decoders.abiss",
    "agglomerate_guarded": "connectomics.decoding.decoders.affinity_agglomeration",
    "reconnect_snemi": "connectomics.decoding.snemi",
    "reconnect_gaps": "connectomics.decoding.decoders.orphans",
    "reconnect_orphans": "connectomics.decoding.decoders.orphans",
    "decode_affinity_cc": "connectomics.decoding.decoders.segmentation",
    "decode_distance_watershed": "connectomics.decoding.decoders.segmentation",
    "decode_instance_binary_contour_distance": "connectomics.decoding.decoders.segmentation",
    "decode_waterz": "connectomics.decoding.decoders.waterz",
    "longrange_guided_split": "connectomics.decoding.decoders.longrange_guided_split",
    "segmentation_grow": "connectomics.decoding.decoders.segmentation_grow",
    "polarity2instance": "connectomics.decoding.decoders.synapse",
    "decode_binary_contour_distance_watershed": "connectomics.decoding.decoders.segmentation",
    "channel_gate": "connectomics.decoding.decoders.transforms",
    "select_channels": "connectomics.decoding.decoders.transforms",
    "naive_waterz": "connectomics.decoding.decoders.waterz",
    "decode_mutex_watershed": "connectomics.decoding.decoders.mutex_watershed",
    "branch_link": "connectomics.decoding.decoders.branch",
    "branch_extend": "connectomics.decoding.decoders.branch",
    "seg_2d": "connectomics.decoding.decoders.branch",
    "segmentation_merge": "connectomics.decoding.decoders.segmentation_merge",
    "shape_smooth": "connectomics.decoding.decoders.shape_smooth",
    "correct_by_cell_type": "connectomics.decoding.morph_celltype_ec",
    "combine_split": "connectomics.decoding.decoders.combine",
}
