"""Resumable GPU inference for DeepEM affinities, written as chunks ABISS and EC read directly.

Views are applied to each window on the GPU. Every view is blended as logits, then the
sigmoid probabilities are averaged. An edge counts only in windows holding both endpoints.

Each ``chunk_z*_y*_x*.h5`` holds float16 ``main`` in BANIS form: channels Z, Y, X, the edge
``p -> p + 1`` stored at ``p``, compressed as ``sigmoid(scale * logit(p))``. That is the layout
of ``connectomics.error_correction.affinity`` and of the ABISS chunk store.
"""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any, Callable, Sequence

import h5py
import numpy as np
import torch

from ..chunked.chunk_grid import build_chunk_grid
from ..chunked.run import DoneMarkers, select_shard
from ..config.schema.inference import normalize_tta_activation_mode
from ..data.datasets.split import normalize_numpy_pad_mode
from ..data.processing import affinity
from ..utils.tta_combinations import resolve_tta_augmentation_combinations
from .snemi import _normalize_windows
from .window import compute_importance_map

__all__ = ["compress_probability", "predict_affinity_tiles"]

SIGMOID_SCALE = 0.2
UNIT_ZYX = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def compress_probability(p: torch.Tensor, scale: float = SIGMOID_SCALE) -> torch.Tensor:
    """Spread values near 0 and 1 so that float16 storage keeps their logits apart."""
    eps = torch.finfo(torch.float32).eps
    return torch.sigmoid(scale * torch.logit(p.float(), eps=eps))


def _starts(length: int, window: int, overlap: float) -> list[int]:
    if length < window:
        raise ValueError(f"Padded extent {length} is smaller than the window {window}")
    return [*range(0, length - window, max(1, int(window * (1 - overlap)))), length - window]


def _views(cfg: Any) -> list[tuple[Callable, Callable, list[tuple[int, bool]]]]:
    """Return (forward, inverse, edges). ``edges[a]`` maps axis ``a`` to (view axis, reversed)."""
    tta = cfg.inference.test_time_augmentation
    combos: list[tuple[Any, Any, int]] = [([], None, 0)]
    if tta.enabled:
        if tta.ensemble_mode != "mean":
            raise ValueError("Tiled affinity inference supports only mean TTA")
        combos = resolve_tta_augmentation_combinations(tta, spatial_dims=3)
    views = []
    for flips, plane, k in combos:
        dims = [a - 3 for a in flips]
        rot = None if plane is None else [a - 3 for a in plane]

        def forward(x, dims=dims, rot=rot, k=k):
            x = x.flip(dims) if dims else x
            return torch.rot90(x, k, rot) if rot and k else x

        def inverse(x, dims=dims, rot=rot, k=k):
            x = torch.rot90(x, -k, rot) if rot and k else x
            return x.flip(dims) if dims else x

        edges = []
        for axis in range(3):
            # Follow one edge through the view to find its axis and direction there.
            probe = torch.zeros(3, 3, 3)
            tail, head = [1, 1, 1], [1, 1, 1]
            head[axis] = 2
            probe[tuple(tail)], probe[tuple(head)] = 1, 2
            seen = forward(probe)
            step = ((seen == 2).nonzero()[0] - (seen == 1).nonzero()[0]).tolist()
            moved = next(i for i, d in enumerate(step) if d)
            edges.append((moved, step[moved] < 0))
        views.append((forward, inverse, edges))
    return views


class _Predictor:
    def __init__(self, cfg: Any, network: Callable, shape: Sequence[int], device: str):
        groups = affinity.resolve_affinity_channel_groups_from_cfg(cfg)
        if len(groups) != 1 or affinity.resolve_affinity_mode_from_cfg(cfg) != "deepem":
            raise ValueError("Tiled inference requires one DeepEM affinity target")
        offsets = [tuple(o) for o in groups[0][1]]
        self.channels = [offsets.index(unit) for unit in UNIT_ZYX]
        window = cfg.inference.window
        self.window = tuple(int(n) for n in window.window_size)
        self.batch = int(window.sw_batch_size)
        self.pad = tuple(int(n) for n in cfg.data.data_transform.pad_size)
        mode = normalize_numpy_pad_mode(cfg.data.data_transform.pad_mode)
        if mode == "constant":
            raise ValueError("Tiled inference pads by index and does not support constant mode")
        self.index = [
            np.pad(np.arange(n), p, mode=mode)  # type: ignore[call-overload]
            for n, p in zip(shape, self.pad)
        ]
        # A reversed view tiles from the far end, so views average over more window positions.
        self.starts = []
        for n, p, w in zip(shape, self.pad, self.window):
            grid = _starts(n + 2 * p, w, float(window.overlap))
            self.starts.append((grid, [n + 2 * p - w - s for s in reversed(grid)]))
        self.kernels = [
            compute_importance_map((n,), mode=window.blending, device=device).clamp_min(1e-6)
            for n in self.window
        ]
        self.views, self.network, self.device = _views(cfg), network, device
        self.activation_mode = normalize_tta_activation_mode(
            getattr(cfg.inference.test_time_augmentation, "activation_mode", "before_tta")
        )

    def plan(self, lo: Sequence[int], hi: Sequence[int]):
        """Forward and mirrored window starts touching the padded box, and the box they cover."""
        starts = [
            [[s for s in grid if s < b + p and s + w > a + p] for grid in grids]
            for grids, a, b, p, w in zip(self.starts, lo, hi, self.pad, self.window)
        ]
        spans = [
            (min(g[0] for g in grids), max(g[-1] for g in grids) + w)
            for grids, w in zip(starts, self.window)
        ]
        return starts, spans

    def read(self, source: Any, lo: Sequence[int], hi: Sequence[int]) -> np.ndarray:
        ids = [index[a:b] for index, (a, b) in zip(self.index, self.plan(lo, hi)[1])]
        block = np.asarray(source[tuple(slice(int(i.min()), int(i.max()) + 1) for i in ids)])
        for axis, i in enumerate(ids):
            if len(i) != block.shape[axis] or np.any(np.diff(i) != 1):
                block = np.take(block, i - i.min(), axis=axis)
        return block

    @torch.inference_mode()
    def __call__(self, block: np.ndarray, lo: Sequence[int], hi: Sequence[int]) -> torch.Tensor:
        """Mean probability at destination voxels in ``[lo, hi)``, channels Z, Y, X."""
        starts, span = self.plan(lo, hi)
        image = torch.from_numpy(np.ascontiguousarray(block)).to(self.device)
        core = tuple(slice(a + p - s, b + p - s) for a, b, p, (s, _) in zip(lo, hi, self.pad, span))
        weight = torch.ones((3, *self.window), device=self.device)
        # Weights are products over axes, so coverage is too: totals[c][axis][mirrored].
        totals: list[list[list[torch.Tensor]]] = [[], [], []]
        for axis, kernel in enumerate(self.kernels):
            view = [-1 if i == axis else 1 for i in range(3)]
            for c in range(3):
                line = kernel.clone()
                if c == axis:
                    line[0] = 0  # the other endpoint lies outside the window
                weight[c] *= line.view(view)
                sums = []
                for grid in starts[axis]:
                    total = torch.zeros(span[axis][1] - span[axis][0], device=self.device)
                    for s in grid:
                        total[s - span[axis][0] :][: len(line)] += line
                    sums.append(total[core[axis]].view(view))
                totals[c].append(sums)
        result = torch.zeros((3, *(b - a for a, b in zip(lo, hi))), device=self.device)
        logits = torch.empty((3, *image.shape), device=self.device)
        for forward, inverse, edges in self.views:
            logits.zero_()
            grids = [starts[axis][reverse] for axis, (_, reverse) in enumerate(edges)]
            boxes = [
                tuple(slice(s - a, s - a + w) for s, (a, _), w in zip(at, span, self.window))
                for at in product(*grids)
            ]
            for i in range(0, len(boxes), self.batch):
                group = boxes[i : i + self.batch]
                x = torch.stack([image[box] for box in group]).float()[:, None]
                x = forward(_normalize_windows(x))
                if len(group) < self.batch:  # keep one compiled shape
                    x = torch.cat([x, x[-1:].expand(self.batch - len(group), *x.shape[1:])])
                y = self.network(x)[: len(group), self.channels].float()
                y = inverse(y)
                # A reversed edge sits at the far endpoint, so shift it back to its destination.
                y = torch.stack(
                    [
                        y[:, seen].roll(1, dims=axis + 1) if reverse else y[:, seen]
                        for axis, (seen, reverse) in enumerate(edges)
                    ],
                    dim=1,
                )
                y *= weight
                for box, value in zip(group, y):
                    logits[(slice(None), *box)] += value
            for c in range(3):
                z, y, x = (totals[c][axis][reverse] for axis, (_, reverse) in enumerate(edges))
                # Only the leading face, which has no other endpoint, lacks coverage.
                cover = (z * y * x).clamp_min_(1e-30)
                view_out = logits[(c, *core)].div_(cover)
                if self.activation_mode == "before_tta":
                    view_out.sigmoid_()
                result[c] += view_out
        result /= len(self.views)
        if self.activation_mode == "after_tta":
            result.sigmoid_()
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite model output")
        for c in range(3):
            if lo[c] == 0:
                result[c].select(c, 0).zero_()
        return result


def _write(path: Path, data: np.ndarray, attrs: dict) -> None:
    partial = path.with_name(f".{path.name}.{os.getpid()}")
    with h5py.File(partial, "w") as f:
        dataset = f.create_dataset("main", data=data)
        dataset.attrs.update(attrs)
    os.replace(partial, path)


def predict_affinity_tiles(
    cfg: Any,
    network: Callable[[torch.Tensor], torch.Tensor],
    source: Any,
    output: Path,
    *,
    tile: Sequence[int] = (1008, 1008, 1008),
    shard: tuple[int, int] = (0, 1),
    run_id: str = "",
    device: str = "cuda",
) -> int:
    """Predict unfinished tiles of a sliceable ZYX volume. Return the number written."""
    shape = tuple(int(n) for n in source.shape)
    if len(shape) != 3 or source.dtype != np.uint8:
        raise ValueError("Input must be a uint8 ZYX volume")
    model = _Predictor(cfg, network, shape, device)
    tta = cfg.inference.test_time_augmentation
    attrs = {
        "affinity_convention": "banis",
        "affinity_offsets_zyx": UNIT_ZYX,
        "sigmoid_scale": SIGMOID_SCALE,
    }
    config = {
        "shape": shape,
        "tile": tuple(tile),
        "window": model.window,
        "overlap": float(cfg.inference.window.overlap),
        "blending": cfg.inference.window.blending,
        "pad": model.pad,
        "views": resolve_tta_augmentation_combinations(tta, spatial_dims=3) if tta.enabled else 1,
        "activation_mode": model.activation_mode,
        "run_id": run_id,
        **attrs,
    }
    output.mkdir(parents=True, exist_ok=True)
    markers = DoneMarkers(output.with_name(f"{output.name}.chunks.done"), config)
    grid = build_chunk_grid(shape, tile)
    pending = [c for _, c in select_shard(grid, *shard) if not markers.is_done(c)]
    # Source storage needs the edge from the last voxel into the next tile.
    stops = [tuple(min(b + 1, n) for b, n in zip(c.stop, shape)) for c in pending]
    write: Future | None = None

    def finish(chunk, data):
        _write(output / f"chunk_{chunk.key}.h5", data, attrs)
        markers.mark(chunk)

    # One tile is read ahead and one is written while the GPU works on the current tile.
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(1) as writer:
        ahead = reader.submit(model.read, source, pending[0].start, stops[0]) if pending else None
        for i, chunk in enumerate(pending):
            assert ahead is not None
            block = ahead.result()
            if i + 1 < len(pending):
                ahead = reader.submit(model.read, source, pending[i + 1].start, stops[i + 1])
            p = model(block, chunk.start, stops[i])
            stored = torch.zeros((3, *chunk.shape), device=p.device)
            for c in range(3):
                edge = p[c].narrow(c, 1, p.shape[c + 1] - 1)
                edge = edge[tuple(slice(n) for n in chunk.shape)]
                stored[c][tuple(slice(n) for n in edge.shape)] = edge
            data = compress_probability(stored).half().cpu().numpy()
            if write is not None:
                write.result()
            write = writer.submit(finish, chunk, data)
            print(f"{chunk.key} predicted ({i + 1}/{len(pending)})", flush=True)
        if write is not None:
            write.result()
    return len(pending)
