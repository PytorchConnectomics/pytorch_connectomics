"""Decode step and graph specs: config entries normalized into typed steps and nodes.

Pure functions of config values, shared by decoding (which executes the spec), artifact
naming and the decode experiment log.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence

from .channel_slices import normalize_channel_range_selector
from .config_access import cfg_get

RAW_REF = "raw"


@dataclass
class DecodeStep:
    """Single step in a decoding pipeline."""

    enabled: bool = True
    name: str = ""
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecodeNode:
    """Single named node in a decoding graph."""

    enabled: bool = True
    name: str = ""
    op: str = ""
    inputs: List[str] = field(default_factory=list)
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecodeGraph:
    """Decoder graph with one declared output node."""

    nodes: List[DecodeNode] = field(default_factory=list)
    output: str = ""


def _coerce_kwargs(kwargs: Any) -> dict:
    if kwargs is None:
        return {}
    if hasattr(kwargs, "items"):
        return dict(kwargs)
    raise TypeError(f"Decode kwargs must be a mapping, got {type(kwargs).__name__}")


def _resolve_enabled(mode: Any) -> bool:
    """Extract the ``enabled`` flag from a decode mode entry (default ``True``)."""
    if isinstance(mode, dict):
        return bool(mode.get("enabled", True))
    return bool(getattr(mode, "enabled", True))


def normalize_decode_modes(decode_modes: Iterable[Any]) -> List[DecodeStep]:
    """Normalize decode configuration entries into DecodeStep objects.

    Entries with ``enabled: false`` are silently skipped.
    """
    steps: List[DecodeStep] = []
    for mode in decode_modes:
        enabled = _resolve_enabled(mode)

        if isinstance(mode, DecodeStep):
            steps.append(
                DecodeStep(enabled=enabled, name=mode.name, kwargs=_coerce_kwargs(mode.kwargs))
            )
            continue

        if hasattr(mode, "name"):
            name = mode.name
            kwargs = _coerce_kwargs(getattr(mode, "kwargs", {}))
            steps.append(DecodeStep(enabled=enabled, name=name, kwargs=kwargs))
            continue

        if isinstance(mode, dict):
            raw_name = mode.get("name")
            name = "" if raw_name is None else str(raw_name)
            kwargs = _coerce_kwargs(mode.get("kwargs", {}))
            steps.append(DecodeStep(enabled=enabled, name=name, kwargs=kwargs))
            continue

        raise TypeError(f"Unsupported decode mode type: {type(mode).__name__}")

    for step in steps:
        if step.enabled and not step.name:
            raise ValueError("Decode step is missing required field 'name'.")

    return steps


def resolve_decode_modes_from_cfg(cfg: Any) -> Sequence[Any] | None:
    """Resolve decode mode list from config.

    Uses the top-level ``cfg.decoding.steps`` section.
    """
    decoding = getattr(cfg, "decoding", None)
    if not decoding:
        return None
    steps = getattr(decoding, "steps", None)
    if steps:
        return steps
    return None


def _coerce_node_kwargs(kwargs: Any) -> dict[str, Any]:
    if kwargs is None:
        return {}
    if hasattr(kwargs, "items"):
        return dict(kwargs)
    raise TypeError(f"Decode node kwargs must be a mapping, got {type(kwargs).__name__}.")


def _normalize_node(node: Any) -> DecodeNode:
    if isinstance(node, DecodeNode):
        return DecodeNode(
            enabled=bool(node.enabled),
            name=str(node.name),
            op=str(node.op),
            inputs=list(node.inputs),
            kwargs=_coerce_node_kwargs(node.kwargs),
        )

    enabled = bool(cfg_get(node, "enabled", True))
    name = cfg_get(node, "name", "")
    op = cfg_get(node, "op", "")
    inputs = cfg_get(node, "inputs", [])
    kwargs = _coerce_node_kwargs(cfg_get(node, "kwargs", {}))
    return DecodeNode(
        enabled=enabled,
        name=str(name),
        op=str(op),
        inputs=[str(ref) for ref in (inputs or [])],
        kwargs=kwargs,
    )


def normalize_graph(cfg: Any) -> DecodeGraph:
    """Normalize dict/dataclass/OmegaConf graph config into a ``DecodeGraph``."""
    if isinstance(cfg, DecodeGraph):
        return DecodeGraph(
            nodes=[_normalize_node(node) for node in cfg.nodes],
            output=str(cfg.output),
        )
    if cfg is None:
        raise ValueError("Decode graph configuration is missing.")

    nodes = cfg_get(cfg, "nodes", [])
    output = cfg_get(cfg, "output", "")
    return DecodeGraph(nodes=[_normalize_node(node) for node in (nodes or [])], output=str(output))


def _validate_input_ref(ref: str, kept_names: set[str], disabled_names: set[str]) -> str | None:
    if ref == RAW_REF:
        return None
    if ref.startswith("raw[") and ref.endswith("]"):
        selector = ref[4:-1]
        if not selector:
            raise ValueError("Raw input slice must not be empty.")
        normalize_channel_range_selector(selector, context=f"graph input reference {ref}")
        return None
    if ref.startswith("raw[") or ref.endswith("]"):
        raise ValueError(f"Invalid graph input reference {ref!r}.")
    if ref in kept_names:
        return ref
    if ref in disabled_names:
        raise ValueError(f"Graph input reference {ref!r} points to a disabled node.")
    raise ValueError(f"Graph input reference {ref!r} is unknown.")


def _toposort(nodes: Sequence[DecodeNode]) -> List[DecodeNode]:
    by_name = {node.name: node for node in nodes}
    deps = {node.name: [ref for ref in node.inputs if ref in by_name] for node in nodes}
    state: dict[str, str] = {}
    ordered: List[DecodeNode] = []

    def visit(name: str, stack: list[str]) -> None:
        marker = state.get(name)
        if marker == "done":
            return
        if marker == "visiting":
            cycle = " -> ".join([*stack, name])
            raise ValueError(f"Decode graph contains a cycle: {cycle}.")
        state[name] = "visiting"
        for dep in deps[name]:
            visit(dep, [*stack, name])
        state[name] = "done"
        ordered.append(by_name[name])

    for node in nodes:
        visit(node.name, [])
    return ordered


def _output_ancestors(nodes: Sequence[DecodeNode], output: str) -> set[str]:
    """Return the output node and every enabled node needed to compute it."""
    by_name = {node.name: node for node in nodes}
    required = {output}
    pending = [output]
    while pending:
        name = pending.pop()
        for ref in by_name[name].inputs:
            if ref in by_name and ref not in required:
                required.add(ref)
                pending.append(ref)
    return required


def validate_graph(graph: Any) -> DecodeGraph:
    """Validate a graph and return a graph containing kept nodes in topological order."""
    normalized = normalize_graph(graph)
    names = [node.name for node in normalized.nodes]
    for idx, node in enumerate(normalized.nodes):
        if not node.name:
            raise ValueError(f"Decode graph node {idx} is missing required field 'name'.")
        if node.name == RAW_REF:
            raise ValueError("'raw' is a reserved graph input reference, not a legal node name.")
        if not node.op:
            raise ValueError(f"Decode graph node {node.name!r} is missing required field 'op'.")

    duplicate_names = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicate_names:
        raise ValueError(
            f"Decode graph node names must be unique, got duplicates {duplicate_names}."
        )

    kept = [node for node in normalized.nodes if node.enabled]
    if not kept:
        raise ValueError("Decode graph must contain at least one enabled node.")
    kept_names = {node.name for node in kept}
    disabled_names = {node.name for node in normalized.nodes if not node.enabled}

    if not normalized.output:
        raise ValueError("Decode graph is missing required field 'output'.")
    if normalized.output in disabled_names:
        raise ValueError(f"Decode graph output {normalized.output!r} points to a disabled node.")
    if normalized.output not in kept_names:
        raise ValueError(
            f"Decode graph output {normalized.output!r} does not name an enabled node."
        )

    for node in kept:
        if not node.inputs:
            raise ValueError(f"Decode graph node {node.name!r} must declare at least one input.")
        for ref in node.inputs:
            _validate_input_ref(ref, kept_names, disabled_names)

    ordered = _toposort(kept)
    required = _output_ancestors(kept, normalized.output)
    executable = [node for node in ordered if node.name in required]
    return DecodeGraph(nodes=executable, output=normalized.output)


__all__ = [
    "RAW_REF",
    "DecodeGraph",
    "DecodeNode",
    "DecodeStep",
    "normalize_decode_modes",
    "normalize_graph",
    "resolve_decode_modes_from_cfg",
    "validate_graph",
]
