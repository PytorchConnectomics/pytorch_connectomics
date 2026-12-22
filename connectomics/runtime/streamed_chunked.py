"""Chunked decoding for volumes too large to decode at once.

The object-store path uses leased blocks and hierarchical seam reduction.
The local HDF5 path has two phases with files on disk between them.

1. Per chunk, independently (``chunked.run_blockwise``: resumable, shardable): predict
   the chunk with its halo, decode it, and write the core labels with *chunk-local* ids
   plus the label faces and seam affinities a neighbour needs.
2. Once, serially: give every chunk a global id offset (cumulative label count in grid
   order), union labels across every face, and write the relabelled volume.

No state is carried from one chunk to the next, so a crashed run resumes at the first
unfinished chunk and any number of shards can run phase 1 against the same output.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..chunked import ChunkRef, DoneMarkers, build_chunk_grid, run_blockwise
from ..decoding.affinity_stitch import globalize, union_face_pairs
from ..inference.chunk_grid import (
    resolve_chunk_output_mode,
    resolve_chunk_shape,
    resolve_global_prediction_crop,
    resolve_h5_spatial_chunks,
    validate_chunked_output_format,
)
from ..inference.chunked import _validate_precomputed_alignment, predict_chunk_window
from ..inference.lazy_readers import get_lazy_image_reference_shape
from ..inference.output import apply_prediction_transform
from ..utils.decode_spec import normalize_decode_modes, resolve_decode_modes_from_cfg
from ..utils.dependencies import require_optional_packages
from ..utils.provenance import raw_provenance
from ..utils.union_find import UnionFind

logger = logging.getLogger(__name__)

_AFFINITY_GRAPH_BACKENDS = frozenset({"numba", "numba_serial", "slab", "cupy"})


def _resolve_decode_affinity_cc_kwargs(cfg: Any) -> dict[str, Any]:
    steps = [
        step
        for step in normalize_decode_modes(resolve_decode_modes_from_cfg(cfg) or [])
        if step.enabled
    ]
    if len(steps) != 1 or steps[0].name != "decode_affinity_cc":
        raise ValueError(
            "Chunked decoding currently supports exactly one active decoding step: "
            "decode_affinity_cc."
        )
    kwargs = dict(steps[0].kwargs)
    # Chunk faces are merged along thresholded affinity edges. Only the affinity-graph
    # backends decode by that rule; cc3d (also the fallback of "auto") and orphan_fill
    # connect foreground voxels regardless of edges, so the stitched volume would not
    # equal a whole-volume decode.
    backend = str(kwargs.get("backend", "cc3d")).lower()
    if backend not in _AFFINITY_GRAPH_BACKENDS or kwargs.get("orphan_fill", False):
        raise ValueError(
            "Chunked decoding stitches chunks along affinity edges and needs "
            f"decode_affinity_cc backend in {sorted(_AFFINITY_GRAPH_BACKENDS)} with "
            f"orphan_fill=false; got backend={backend!r}, "
            f"orphan_fill={kwargs.get('orphan_fill', False)!r}."
        )
    if backend != "cupy":
        # The decoder falls back to cc3d without numba, which breaks the rule above.
        require_optional_packages("Chunked decoding", [("numba", "numba")])
    channels = kwargs.get("affinity_channels")
    if channels is not None and len(channels) != 3:
        raise ValueError(f"affinity_channels must select exactly 3 channels, got {len(channels)}")
    return kwargs


def _take_face(array: np.ndarray, axis: int, side: str) -> np.ndarray:
    index = 0 if side == "neg" else -1
    return np.take(array, index, axis=axis)


def _extract_positive_seam_affinity(
    pred: np.ndarray,
    *,
    axis: int,
    core_start: Sequence[int],
    core_stop: Sequence[int],
    read_start: Sequence[int],
    read_stop: Sequence[int],
    threshold: float,
    edge_offset: int,
) -> np.ndarray:
    storage_global = int(core_stop[axis]) - 1 + int(edge_offset)
    if not (int(read_start[axis]) <= storage_global < int(read_stop[axis])):
        raise ValueError(
            "Chunk halo is too small for boundary stitching: "
            f"axis={axis}, storage_global={storage_global}, "
            f"read_start={tuple(read_start)}, read_stop={tuple(read_stop)}."
        )

    slices: list[slice | int] = []
    for dim in range(3):
        if dim == axis:
            slices.append(storage_global - int(read_start[dim]))
        else:
            slices.append(
                slice(
                    int(core_start[dim]) - int(read_start[dim]),
                    int(core_stop[dim]) - int(read_start[dim]),
                )
            )
    return pred[axis][tuple(slices)] > float(threshold)


def _remap_chunk(seg: np.ndarray, uf: UnionFind, dtype: Any) -> np.ndarray:
    unique_values = np.unique(seg)
    mapped_values = np.array(
        [uf.find(int(v)) if int(v) in uf.parent else int(v) for v in unique_values],
        dtype=dtype,
    )
    return mapped_values[np.searchsorted(unique_values, seg)]


def _write_chunk_artifact(path: Path, core_seg: np.ndarray, faces: dict[str, np.ndarray]) -> None:
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("main", data=core_seg, compression="gzip")
        handle.attrs["max_label"] = int(core_seg.max(initial=0))
        for name, face in faces.items():
            handle.create_dataset(name, data=face)


def _read_chunk_dataset(path: Path, name: str) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as handle:
        return np.asarray(handle[name])


def _read_chunk_max_label(path: Path) -> int:
    import h5py

    with h5py.File(path, "r") as handle:
        return int(handle.attrs["max_label"])


def _stitch_decoded_chunks(
    chunks: Sequence[ChunkRef],
    chunk_dir: Path,
    output_path: Path,
    *,
    final_shape: tuple[int, int, int],
    min_contact: int,
    compression: str | None,
) -> int:
    """Phase 2: global offsets, cross-face unions, relabelled output. Returns union count."""
    import h5py

    offsets: np.ndarray = np.empty(len(chunks), dtype=np.uint64)
    next_offset = 0
    for i, chunk in enumerate(chunks):
        offsets[i] = next_offset
        next_offset += _read_chunk_max_label(chunk_dir / f"{chunk.key}.h5")
        if next_offset > np.iinfo(np.uint64).max:
            raise ValueError("Chunked output label IDs exceed uint64 range.")
    dtype = np.uint32 if next_offset <= np.iinfo(np.uint32).max else np.uint64

    # The complete grid is in ZYX order, with X varying fastest.
    _, last_y, last_x = chunks[-1].index
    strides = ((last_y + 1) * (last_x + 1), last_x + 1, 1)
    uf = UnionFind()
    boundary_unions = 0
    for i, chunk in enumerate(chunks):
        for axis in range(3):
            if chunk.index[axis] == 0:
                continue
            j = i - strides[axis]
            neighbor = chunks[j]
            neighbor_path = chunk_dir / f"{neighbor.key}.h5"
            boundary_unions += union_face_pairs(
                uf,
                globalize(_read_chunk_dataset(neighbor_path, f"face_pos_{axis}"), int(offsets[j])),
                globalize(
                    _read_chunk_dataset(chunk_dir / f"{chunk.key}.h5", f"face_neg_{axis}"),
                    int(offsets[i]),
                ),
                _read_chunk_dataset(neighbor_path, f"seam_pos_{axis}"),
                min_contact=min_contact,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Write beside the target and rename, so a killed stitch never leaves a partial volume.
    tmp_path = output_path.with_name(f"{output_path.name}.tmp.{os.getpid()}")
    with h5py.File(tmp_path, "w") as handle:
        dataset = handle.create_dataset(
            "main",
            shape=final_shape,
            dtype=dtype,
            chunks=resolve_h5_spatial_chunks(final_shape),
            compression=compression,
        )
        for i, chunk in enumerate(chunks):
            seg = _read_chunk_dataset(chunk_dir / f"{chunk.key}.h5", "main")
            dataset[chunk.slices] = _remap_chunk(globalize(seg, int(offsets[i])), uf, dtype)
    os.replace(tmp_path, output_path)
    return boundary_unions


def run_chunked_affinity_cc_inference(
    cfg: Any,
    forward_fn,
    image_path: str,
    *,
    output_path: str | Path,
    device: Any,
    checkpoint_path: str | Path | None = None,
    mask_path: str | None = None,
    mask_align_to_image: bool = False,
    requested_head: str | None = None,
) -> Path | str:
    """Decode haloed chunks and return the published layer URI or local artifact path.

    With store_uri set, independent workers claim blocks and merge octree nodes.
    The following static sharding rules apply to local HDF5 output.

    Every chunk is written and marked done on its own, so an interrupted run resumes at
    the first unfinished chunk. With ``inference.chunking.shard_id/num_shards`` set, this
    call processes only its share of the grid and returns the chunk directory; a later
    call without a shard finds every chunk done and only stitches.
    """
    validate_chunked_output_format(cfg)
    output_mode = resolve_chunk_output_mode(cfg)
    if output_mode != "decoded":
        raise ValueError(
            "run_chunked_affinity_cc_inference requires inference.chunking.output_mode='decoded'."
        )
    chunking_cfg = cfg.inference.chunking
    from ..decoding import decode_affinity_cc

    decode_kwargs = _resolve_decode_affinity_cc_kwargs(cfg)
    affinity_channels = decode_kwargs.get("affinity_channels")
    if affinity_channels is not None:
        affinity_channels = [int(c) for c in affinity_channels]
    local_decode_kwargs = {k: v for k, v in decode_kwargs.items() if k != "affinity_channels"}
    # The decode step owns the threshold: seams must be merged by the rule that built
    # the chunk interiors, or the partition depends on where the chunk faces fall.
    threshold = float(decode_kwargs.get("threshold", 0.5))
    stitch_threshold = getattr(chunking_cfg.stitching, "threshold", None)
    if stitch_threshold is not None and float(stitch_threshold) != threshold:
        raise ValueError(
            "inference.chunking.stitching.threshold must equal the decode_affinity_cc "
            "threshold (or be left unset): seams would be merged under a different rule "
            f"than chunk interiors (stitching={float(stitch_threshold)}, decode={threshold})."
        )
    stitch_offset = getattr(chunking_cfg.stitching, "edge_offset", None)
    edge_offset = int(
        stitch_offset if stitch_offset is not None else decode_kwargs.get("edge_offset", 0)
    )
    if edge_offset != int(decode_kwargs.get("edge_offset", 0)):
        raise ValueError(
            "inference.chunking.stitching.edge_offset must equal the decode_affinity_cc "
            f"edge_offset: seams would join a different voxel pair than chunk interiors "
            f"(stitching={edge_offset}, decode={int(decode_kwargs.get('edge_offset', 0))})."
        )
    min_contact = int(getattr(chunking_cfg.stitching, "min_contact", 1))
    if min_contact != 1:
        raise ValueError(
            "inference.chunking.stitching.min_contact must be 1: one supra-threshold edge "
            "joins two voxels inside a chunk, so a seam that needs more would make the "
            f"segmentation depend on where chunk faces fall (got {min_contact})."
        )
    method = str(getattr(chunking_cfg.stitching, "method", "affinity_cc_boundary_union"))
    if method != "affinity_cc_boundary_union":
        raise ValueError(
            "Chunked affinity decoding currently supports stitching.method="
            "'affinity_cc_boundary_union' only."
        )

    reference_shape = get_lazy_image_reference_shape(cfg, image_path, mode="test")
    input_shape = tuple(int(v) for v in reference_shape[-3:])
    crop_pad = resolve_global_prediction_crop(cfg)
    crop_before = tuple(int(crop_pad[axis][0]) for axis in range(3))
    crop_after = tuple(int(crop_pad[axis][1]) for axis in range(3))
    depth, height, width = (
        input_shape[axis] - crop_before[axis] - crop_after[axis] for axis in range(3)
    )
    final_shape = (depth, height, width)
    if any(size <= 0 for size in final_shape):
        raise ValueError(
            f"Chunked inference crop {crop_pad} is too large for input shape {input_shape}."
        )

    chunk_shape = resolve_chunk_shape(cfg, final_shape)
    halo = tuple(int(v) for v in getattr(chunking_cfg, "halo", [0, 0, 0]))
    # A face voxel can belong to an object only through the edge that crosses the face,
    # and that edge is stored on the neighbour's side for one of the two chunks. Without
    # a halo voxel that chunk decodes it as background and the seam union drops it.
    short_halo = [
        axis for axis in range(3) if final_shape[axis] > chunk_shape[axis] and halo[axis] < 1
    ]
    if short_halo:
        raise ValueError(
            "Chunked decoding needs inference.chunking.halo >= 1 on every axis split into "
            f"more than one chunk; got halo={halo}, chunk_shape={chunk_shape}, "
            f"final_shape={final_shape} (axes {short_halo})."
        )
    chunks = build_chunk_grid(final_shape, chunk_shape)
    output_path = Path(output_path)
    temp_root = (
        Path(chunking_cfg.temp_dir)
        if getattr(chunking_cfg, "temp_dir", "")
        else output_path.parent / f"{output_path.stem}_chunks"
    )
    shard_id = getattr(chunking_cfg, "shard_id", None)
    num_shards = getattr(chunking_cfg, "num_shards", None)
    if shard_id is None and num_shards is None:
        shard = (0, 1)
    elif shard_id is None or num_shards is None:
        raise ValueError("Both inference.chunking.shard_id and num_shards must be set together.")
    else:
        shard = (int(shard_id), int(num_shards))

    logger.info(
        "Chunked affinity inference: input_shape=%s, final_shape=%s, chunk_shape=%s, "
        "halo=%s, chunks=%d, shard=%d/%d, threshold=%.4f, edge_offset=%d",
        input_shape,
        final_shape,
        chunk_shape,
        halo,
        len(chunks),
        *shard,
        threshold,
        edge_offset,
    )

    manifest = {
        "image_path": str(image_path),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "raw_provenance": raw_provenance(cfg, checkpoint_path=checkpoint_path).digest,
        "output_head": requested_head,
        "input_shape": input_shape,
        "final_shape": final_shape,
        "crop_pad": crop_pad,
        "chunk_shape": chunk_shape,
        "halo": halo,
        "decode_kwargs": decode_kwargs,
        "seam_threshold": threshold,
        "seam_edge_offset": edge_offset,
    }

    def decode(chunk: ChunkRef) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        pred_core_start = tuple(chunk.start[axis] + crop_before[axis] for axis in range(3))
        pred_core_stop = tuple(chunk.stop[axis] + crop_before[axis] for axis in range(3))
        pred, read_start, read_stop, local_core_slices = predict_chunk_window(
            cfg,
            forward_fn,
            image_path,
            chunk,
            input_shape=input_shape,
            halo=halo,
            crop_before=crop_before,
            mask_path=mask_path,
            mask_align_to_image=mask_align_to_image,
            device=device,
            requested_head=requested_head,
        )
        logger.info(
            "Chunk %s: core=%s:%s read=%s:%s",
            chunk.key,
            pred_core_start,
            pred_core_stop,
            read_start,
            read_stop,
        )
        pred = apply_prediction_transform(cfg, pred)
        # Select the decoded channels once: the seam affinities below must come from
        # the same three channels the local CC uses.
        if affinity_channels is not None:
            pred = pred[affinity_channels]
        decoded = decode_affinity_cc(pred, **local_decode_kwargs)
        core_seg = np.asarray(decoded[local_core_slices])
        if core_seg.max(initial=0) > np.iinfo(np.uint32).max:
            raise ValueError("Chunked output label IDs exceed uint32 range.")
        core_seg = core_seg.astype(np.uint32, copy=False)

        faces: dict[str, np.ndarray] = {}
        for axis in range(3):
            if chunk.index[axis] > 0:
                faces[f"face_neg_{axis}"] = _take_face(core_seg, axis, "neg")
            if chunk.stop[axis] < final_shape[axis]:
                faces[f"face_pos_{axis}"] = _take_face(core_seg, axis, "pos")
                faces[f"seam_pos_{axis}"] = _extract_positive_seam_affinity(
                    pred,
                    axis=axis,
                    core_start=pred_core_start,
                    core_stop=pred_core_stop,
                    read_start=read_start,
                    read_stop=read_stop,
                    threshold=threshold,
                    edge_offset=edge_offset,
                )
        return core_seg, faces

    if chunking_cfg.store_uri:
        from .bucket_cc import run_bucket_cc

        if shard_id is not None or chunking_cfg.roi is not None:
            raise ValueError(
                "Bucket CC uses dynamic leases on the full grid. Disable shard and ROI."
            )
        if not chunking_cfg.source_revision:
            raise ValueError("Bucket CC requires an immutable source_revision.")
        resolution = tuple(chunking_cfg.precomputed_resolution or ())
        tile = tuple(chunking_cfg.precomputed_chunk_size)
        if len(resolution) != 3 or min(resolution) <= 0 or len(tile) != 3:
            raise ValueError("Specify positive XYZ precomputed_resolution and storage chunk size.")
        _validate_precomputed_alignment(chunk_shape, tile)
        manifest.update(
            source_revision=chunking_cfg.source_revision,
            mask_path=mask_path,
            mask_align_to_image=mask_align_to_image,
        )
        return run_bucket_cc(chunking_cfg.store_uri, manifest, chunks, decode, resolution, tile)

    markers = DoneMarkers(temp_root.with_name(f"{temp_root.name}.done"), manifest)

    def process(chunk: ChunkRef) -> None:
        _write_chunk_artifact(temp_root / f"{chunk.key}.h5", *decode(chunk))

    summary = run_blockwise(chunks, process, markers, shard=shard)
    logger.info(
        "Chunked affinity inference shard %d/%d: %d owned, %d already done, %d decoded",
        *shard,
        summary.selected,
        summary.skipped,
        summary.processed,
    )
    if shard != (0, 1):
        logger.info(
            "Chunk shard wrote %s; run again without a shard to stitch once all shards finish.",
            temp_root,
        )
        return temp_root

    boundary_unions = _stitch_decoded_chunks(
        chunks,
        temp_root,
        output_path,
        final_shape=final_shape,
        min_contact=min_contact,
        compression="gzip",
    )

    metadata = {
        "image_path": str(image_path),
        "output_path": str(output_path),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "input_shape": list(input_shape),
        "final_shape": list(final_shape),
        "crop_pad": [list(pair) for pair in crop_pad],
        "chunk_shape": list(chunk_shape),
        "halo": list(halo),
        "chunks": len(chunks),
        "boundary_unions": int(boundary_unions),
        "decode_kwargs": decode_kwargs,
    }
    with (temp_root / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    logger.info(
        "Chunked affinity inference wrote %s (%d boundary union pairs).",
        output_path,
        boundary_unions,
    )
    return output_path


__all__ = [
    "run_chunked_affinity_cc_inference",
]
