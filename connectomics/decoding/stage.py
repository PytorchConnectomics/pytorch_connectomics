"""Standalone decoding stage helpers."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..utils.config_access import cfg_get
from ..utils.decode_spec import normalize_graph, resolve_decode_modes_from_cfg
from .graph import run_decode_graph
from .pipeline import apply_decode_mode

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DecodingStageResult:
    """Output from a decoding stage execution."""

    decoded: np.ndarray
    postprocessed: np.ndarray
    has_decoding_config: bool
    duration_s: float


def _resolve_decode_graph_from_cfg(cfg: Any) -> Any:
    decoding = cfg_get(cfg, "decoding", None)
    if not decoding:
        return None
    return cfg_get(decoding, "graph", None)


def apply_decoding_postprocessing(cfg: Any, data: np.ndarray) -> np.ndarray:
    """Apply postprocessing configured under ``cfg.decoding.postprocessing``."""
    decoding_cfg = cfg_get(cfg, "decoding", None)
    postprocessing = cfg_get(decoding_cfg, "postprocessing", None)
    if not cfg_get(postprocessing, "enabled", False):
        return data

    output = data
    binary_config = cfg_get(postprocessing, "binary", None)
    if binary_config is not None and cfg_get(binary_config, "enabled", False):
        from . import apply_binary_postprocessing

        if output.ndim in (4, 5):
            batch_size = output.shape[0]
        elif output.ndim == 3:
            batch_size = 1
            output = output[np.newaxis, ...]
        elif output.ndim == 2:
            batch_size = 1
            output = output[np.newaxis, np.newaxis, ...]
        else:
            batch_size = 1

        results = []
        for batch_idx in range(batch_size):
            sample = output[batch_idx]
            if sample.ndim == 4:
                foreground_prob = sample[0]
            elif sample.ndim == 3:
                foreground_prob = sample
            elif sample.ndim == 2:
                foreground_prob = sample[np.newaxis, ...]
            else:
                foreground_prob = sample

            processed = apply_binary_postprocessing(foreground_prob, binary_config)
            if sample.ndim == 4:
                processed = processed[np.newaxis, ...]
            elif sample.ndim == 2:
                processed = processed[np.newaxis, np.newaxis, ...]
            results.append(processed)

        output = np.stack(results, axis=0)

    instance_cc3d_config = cfg_get(postprocessing, "instance_cc3d", None)
    if instance_cc3d_config is not None:
        import cc3d

        cc3d_cfg = dict(instance_cc3d_config) if hasattr(instance_cc3d_config, "items") else {}
        connectivity = cc3d_cfg.get("connectivity", 6)
        min_size = cc3d_cfg.get("min_size", 0)

        if output.ndim == 4:
            relabeled_items = []
            for batch_item in output:
                relabeled_item = cc3d.connected_components(
                    batch_item.astype(np.uint32), connectivity=connectivity
                )
                if min_size > 0:
                    relabeled_item = cc3d.dust(
                        relabeled_item, threshold=min_size, connectivity=connectivity
                    )
                relabeled_items.append(relabeled_item)
            output = np.stack(relabeled_items, axis=0)
            total_instances = sum(max(len(np.unique(item)) - 1, 0) for item in relabeled_items)
        else:
            relabeled = cc3d.connected_components(
                output.astype(np.uint32), connectivity=connectivity
            )
            if min_size > 0:
                relabeled = cc3d.dust(relabeled, threshold=min_size, connectivity=connectivity)
            output = relabeled
            total_instances = max(len(np.unique(relabeled)) - 1, 0)

        logger.info(
            "Instance cc3d postprocessing: connectivity=%d, min_size=%d, instances=%d",
            connectivity,
            min_size,
            total_instances,
        )

    output_transpose = cfg_get(postprocessing, "output_transpose", [])
    if output_transpose:
        try:
            output = np.transpose(output, axes=output_transpose)
        except Exception as exc:
            raise ValueError(
                f"output_transpose={output_transpose!r} failed for output shape {output.shape}: "
                f"{exc}"
            ) from exc

    return output


_AFFINITY_MASK_SPEC_ATTRS = ("low_z", "high_z", "border_width", "bg_thresh", "source_image")


def _read_affinity_mask_spec(mask_path: str) -> dict | None:
    """Return the affinity-mask spec from the h5 file's attrs, or None.

    Files produced by :func:`connectomics.decoding.qc.build_affinity_mask` carry
    the mask spec on the ``main`` dataset's ``attrs``. When all required attrs
    are present (and ``axis_order`` is the expected XYZ), the spec is enough to
    apply the mask without reading the full mask volume.
    """
    import h5py

    with h5py.File(mask_path, "r") as f:
        if "main" not in f:
            return None
        attrs = dict(f["main"].attrs)
    if not all(k in attrs for k in _AFFINITY_MASK_SPEC_ATTRS):
        return None
    axis_order = str(attrs.get("axis_order", "XYZ"))
    if axis_order != "XYZ":
        return None
    return {
        "low_z": int(attrs["low_z"]),
        "high_z": int(attrs["high_z"]),
        "border_width": int(attrs["border_width"]),
        "bg_thresh": int(attrs["bg_thresh"]),
        "image_path": str(attrs["source_image"]),
        "axis_order": axis_order,
    }


def _read_source_spatial_shape(src_image: str) -> tuple[int, ...]:
    """Read the 3D spatial shape of a Zarr array/group or HDF5 source image."""
    src_lower = str(src_image).lower()
    if src_lower.endswith((".h5", ".hdf5")):
        import h5py

        with h5py.File(src_image, "r") as handle:
            ds_name = "main" if "main" in handle else next(iter(handle.keys()))
            raw_shape = tuple(int(v) for v in handle[ds_name].shape)
    else:
        import zarr

        node = zarr.open(src_image, mode="r")
        if hasattr(node, "keys") and not hasattr(node, "shape"):
            ds_name = "main" if "main" in node else next(iter(node.keys()))
            node = node[ds_name]
        raw_shape = tuple(int(v) for v in node.shape)

    if len(raw_shape) == 4:
        return raw_shape[1:]
    return raw_shape[:3]


def _maybe_apply_affinity_mask(cfg: Any, predictions: np.ndarray) -> np.ndarray:
    """Zero affinity channels at masked-out voxels per ``decoding.affinity_mask_path``.

    Two code paths:

    - **Spec fast path** (preferred): if the mask h5 was produced by
      :func:`build_affinity_mask`, its dataset ``attrs`` carry the spec
      (``low_z``, ``high_z``, ``border_width``, ``bg_thresh``, ``source_image``).
      We apply the rules directly via slice writes + a tiny border-strip read
      from the source image, skipping the multi-GB mask load entirely.
    - **Legacy slow path**: if the spec attrs are missing (older files or
      external producers), fall back to reading the full ``(X, Y, Z) uint8``
      mask and zeroing per channel via boolean fancy indexing.
    """
    decoding_cfg = cfg_get(cfg, "decoding", None)
    mask_path = cfg_get(decoding_cfg, "affinity_mask_path", "") or ""
    if not mask_path:
        return predictions
    if predictions.ndim != 4:
        raise ValueError(
            "affinity_mask_path requires 4D predictions (C, *spatial); "
            f"got shape {predictions.shape}"
        )

    spec = _read_affinity_mask_spec(mask_path)
    if spec is not None:
        from .qc.affinity import apply_affinity_mask_from_spec

        src_image = spec.get("image_path") or spec.get("source_image") or ""
        if src_image:
            src_shape = _read_source_spatial_shape(src_image)
            if src_shape != tuple(predictions.shape[1:]):
                raise ValueError(
                    f"affinity_mask spec was built for source_image shape "
                    f"{src_shape}; current predictions have spatial shape "
                    f"{tuple(predictions.shape[1:])} ({mask_path})"
                )
        if (
            spec["low_z"] < 0
            or spec["high_z"] > predictions.shape[-1]
            or spec["high_z"] < spec["low_z"]
        ):
            raise ValueError(
                f"affinity_mask spec z range is out of bounds for prediction z extent: "
                f"[{spec['low_z']}, {spec['high_z']}) vs Z={predictions.shape[-1]}"
            )
        t0 = time.time()
        n_zero, n_total = apply_affinity_mask_from_spec(predictions, spec)
        logger.info(
            "Applied affinity mask via spec %s in %.2fs: z=[%d,%d) "
            "border_width=%d bg_thresh=%d zeroed=%d/%d (%.2f%%) across %d channels",
            mask_path,
            time.time() - t0,
            spec["low_z"],
            spec["high_z"],
            spec["border_width"],
            spec["bg_thresh"],
            n_zero,
            n_total,
            100.0 * n_zero / max(n_total, 1),
            predictions.shape[0],
        )
        return predictions

    import h5py

    with h5py.File(mask_path, "r") as f:
        if "main" in f:
            mask = f["main"][...]
        else:
            keys = list(f.keys())
            if len(keys) != 1:
                raise ValueError(
                    f"affinity_mask_path={mask_path}: expected dataset 'main' or "
                    f"a single dataset, got {keys}"
                )
            mask = f[keys[0]][...]
    if mask.shape != predictions.shape[1:]:
        raise ValueError(
            f"affinity_mask shape {mask.shape} != predictions spatial shape {predictions.shape[1:]}"
        )
    zero_idx = (mask == 0) if mask.dtype != np.bool_ else ~mask
    n_zero = int(zero_idx.sum())
    n_total = int(zero_idx.size)
    logger.info(
        "Applying affinity mask (legacy load) %s: zeroing %d/%d voxels (%.2f%%) across %d channels",
        mask_path,
        n_zero,
        n_total,
        100.0 * n_zero / max(n_total, 1),
        predictions.shape[0],
    )
    for c in range(predictions.shape[0]):
        predictions[c][zero_idx] = 0
    return predictions


def run_decoding_stage(
    cfg: Any,
    predictions: np.ndarray,
    *,
    on_node_complete: Any = None,
    on_step_complete: Any = None,
) -> DecodingStageResult:
    """Decode raw predictions and apply decoded-output postprocessing.

    ``on_node_complete``, if provided, is forwarded to the decoder graph so
    callers can write intermediate node outputs. ``on_step_complete`` is a
    compatibility alias for the legacy linear step pipeline.
    """
    start = time.time()
    if predictions.ndim == 5 and predictions.shape[0] == 1:
        predictions = predictions[0]
    graph_cfg = _resolve_decode_graph_from_cfg(cfg)
    decode_modes = resolve_decode_modes_from_cfg(cfg)
    has_decoding_cfg = graph_cfg is not None or bool(decode_modes)
    if has_decoding_cfg:
        from .qc import run_affinity_qc

        run_affinity_qc(cfg, predictions)
        predictions = _maybe_apply_affinity_mask(cfg, predictions)
    if graph_cfg is not None:
        node_callback = on_node_complete if on_node_complete is not None else on_step_complete
        decoded = run_decode_graph(
            predictions,
            normalize_graph(graph_cfg),
            on_node_complete=node_callback,
        )
    else:
        step_callback = on_step_complete if on_step_complete is not None else on_node_complete
        decoded = apply_decode_mode(cfg, predictions, on_step_complete=step_callback)
    postprocessed = apply_decoding_postprocessing(cfg, decoded) if has_decoding_cfg else decoded
    return DecodingStageResult(
        decoded=decoded,
        postprocessed=postprocessed,
        has_decoding_config=has_decoding_cfg,
        duration_s=time.time() - start,
    )


__all__ = [
    "DecodingStageResult",
    "apply_decoding_postprocessing",
    "run_decoding_stage",
]
