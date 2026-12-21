"""Decoder graph execution; the graph spec lives in ``utils/decode_spec.py``."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, List, Mapping, Sequence

import numpy as np

from ..utils.channel_slices import resolve_channel_indices, resolve_channel_range
from ..utils.decode_spec import (
    RAW_REF,
    DecodeGraph,
    DecodeNode,
    normalize_decode_modes,
    validate_graph,
)
from .pipeline import (
    _apply_spatial_transpose,
    _invert_axis_permutation,
    _prepare_batched_input,
)
from .registry import DEFAULT_DECODER_REGISTRY, DecoderRegistry, ensure_builtin_decoders_registered


def _is_raw_ref(ref: str) -> bool:
    return ref == RAW_REF or (ref.startswith("raw[") and ref.endswith("]"))


def steps_to_graph(steps: Iterable[Any]) -> DecodeGraph:
    """Lower a linear decode step list into a chain-shaped graph."""
    normalized = [step for step in normalize_decode_modes(steps) if step.enabled]
    nodes: List[DecodeNode] = []
    previous = RAW_REF
    for idx, step in enumerate(normalized):
        name = f"node_{idx}"
        nodes.append(
            DecodeNode(
                enabled=True,
                name=name,
                op=step.name,
                inputs=[previous],
                kwargs=dict(step.kwargs),
            )
        )
        previous = name

    output = nodes[-1].name if nodes else ""
    return DecodeGraph(nodes=nodes, output=output)


def _resolve_raw_ref(ref: str, raw: np.ndarray) -> np.ndarray:
    if ref == RAW_REF:
        return raw
    if not (ref.startswith("raw[") and ref.endswith("]")):
        raise KeyError(ref)
    selector = ref[4:-1]
    start, stop = resolve_channel_range(
        selector,
        num_channels=int(raw.shape[0]),
        context=f"graph input reference {ref}",
    )
    return raw[start:stop]


def _resolve_inputs(
    node: DecodeNode,
    raw: np.ndarray,
    values: Mapping[str, np.ndarray],
) -> list[np.ndarray]:
    inputs: list[np.ndarray] = []
    for ref in node.inputs:
        if _is_raw_ref(ref):
            inputs.append(_resolve_raw_ref(ref, raw))
        else:
            inputs.append(values[ref])
    return inputs


def _resolve_decoder_kwargs(node: DecodeNode, inputs: Sequence[np.ndarray]) -> dict[str, Any]:
    kwargs = dict(node.kwargs)
    # `tag` is reserved for output naming (utils.output_naming reads it to
    # replace the auto-generated kwargs slug) and is never a decoder argument.
    # Without this pop the naming feature is unusable: passing it would reach
    # the decoder as an unexpected keyword.
    kwargs.pop("tag", None)
    for key, value in list(kwargs.items()):
        if not key.endswith("_channels"):
            continue
        if not inputs:
            raise ValueError(f"Cannot resolve {node.op}.{key}: node has no inputs.")
        first = inputs[0]
        if first.ndim < 1:
            raise ValueError(f"Cannot resolve {node.op}.{key}: first input has no channel axis.")
        kwargs[key] = resolve_channel_indices(
            value,
            num_channels=int(first.shape[0]),
            context=f"decode kwargs {node.op}.{key}",
        )
    return kwargs


def _node_dependencies(node: DecodeNode) -> list[str]:
    return [ref for ref in node.inputs if not _is_raw_ref(ref)]


def _consumer_counts(nodes: Sequence[DecodeNode]) -> Counter:
    counts: Counter = Counter()
    for node in nodes:
        counts.update(_node_dependencies(node))
    return counts


def run_decode_graph(
    data: np.ndarray,
    graph: Any,
    registry: DecoderRegistry | None = None,
    *,
    on_node_complete: Any = None,
) -> np.ndarray:
    """Run a decoder graph over raw prediction data."""
    validated = validate_graph(graph)
    if registry is None:
        ensure_builtin_decoders_registered()
        registry = DEFAULT_DECODER_REGISTRY

    batched, batch_size = _prepare_batched_input(data)
    results: list[np.ndarray] = []
    for batch_idx in range(batch_size):
        raw = batched[batch_idx]
        values: dict[str, np.ndarray] = {}
        consumers = _consumer_counts(validated.nodes)

        for node in validated.nodes:
            inputs = _resolve_inputs(node, raw, values)
            try:
                op = registry.get(node.op)
            except KeyError as exc:
                available = ", ".join(registry.available())
                raise ValueError(
                    f"Unknown decode function '{node.op}'. Available functions: [{available}]."
                ) from exc

            try:
                kwargs = _resolve_decoder_kwargs(node, inputs)
                spatial_transpose = kwargs.pop("spatial_transpose", None)
                use_original_input = bool(kwargs.pop("use_original_input", False))
                original_input_kwarg = kwargs.pop("original_input_kwarg", "affinities")
                op_inputs = list(inputs)
                original_for_decoder = raw
                if spatial_transpose:
                    op_inputs = [
                        _apply_spatial_transpose(input_arr, spatial_transpose)
                        for input_arr in op_inputs
                    ]
                    original_for_decoder = _apply_spatial_transpose(
                        original_for_decoder,
                        spatial_transpose,
                    )
                if use_original_input:
                    kwargs[original_input_kwarg] = original_for_decoder
                output = op(op_inputs, **kwargs)
                if spatial_transpose:
                    output = _apply_spatial_transpose(
                        output,
                        _invert_axis_permutation(spatial_transpose),
                    )
            except Exception as exc:
                raise RuntimeError(f"Error applying decode function '{node.op}': {exc}") from exc

            values[node.name] = output
            if on_node_complete is not None:
                on_node_complete(batch_idx, node, output)

            for dep in _node_dependencies(node):
                consumers[dep] -= 1
                if consumers[dep] <= 0 and dep != validated.output:
                    values.pop(dep, None)

        results.append(values[validated.output])

    if len(results) == 1:
        return results[0]
    return _stack_batch_outputs(results)


def _stack_batch_outputs(results: list[Any]) -> np.ndarray:
    """Stack per-sample outputs while preserving lossless integer label dtypes."""
    if all(
        isinstance(r, np.ndarray) and (r.dtype == bool or np.issubdtype(r.dtype, np.integer))
        for r in results
    ) and any(r.dtype != bool for r in results):
        common = np.result_type(*(r.dtype for r in results))
        if not np.issubdtype(common, np.integer):
            if any(
                np.issubdtype(r.dtype, np.signedinteger) and r.size and int(r.min()) < 0
                for r in results
            ):
                raise OverflowError(
                    "Cannot stack signed negative integer labels with uint64 without precision loss"
                )
            return np.stack([r.astype(np.uint64, copy=False) for r in results], axis=0)
    return np.stack(results, axis=0)


__all__ = [
    "run_decode_graph",
    "steps_to_graph",
]
