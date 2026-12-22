"""GPU-first exact connectomics target generation (erosion, affinity, binary).

Bit-exact with PyTC's CPU NumPy/SciPy implementations
(``seg_erosion_instance`` and ``seg_to_affinity``), operating directly on
batched ``(B, 1, D, H, W)`` integer tensors on CUDA or CPU with zero
host-device synchronization.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple, Union

import torch

BatchSample = Dict[str, Any]
Offset3D = Tuple[int, int, int]

# Positive ZYX distances with destination storage compare to the preceding voxel.
ABISS_OFFSETS = ((0, 0, 1), (0, 1, 0), (1, 0, 0))
ABISS_AFFINITY = "X-1,Y-1,Z-1"


def _reflect_pad_scipy_1d(x: torch.Tensor, pad: int, dim: int) -> torch.Tensor:
    """Exact scipy.ndimage ``mode='reflect'`` padding (``d c b a | a b c d | d c b a``).

    Note: PyTorch's ``F.pad(..., mode='reflect')`` omits the boundary pixel
    (scipy ``mirror``), whereas ``scipy.ndimage.maximum_filter(..., mode='reflect')``
    repeats the boundary pixel. For ``pad == 1`` this equals ``replicate``; for
    arbitrary ``pad >= 1`` we reflect indices including the border voxel.
    """
    if pad <= 0:
        return x
    n = int(x.shape[dim])
    if n == 1:
        return x.repeat_interleave(1 + 2 * pad, dim=dim)
    if pad == 1:
        # Fast path for Kisuk 3x3 erosion: replicate boundary voxel once on each side.
        left = x.narrow(dim, 0, 1)
        right = x.narrow(dim, n - 1, 1)
        return torch.cat((left, x, right), dim=dim)
    # General scipy reflect index map for arbitrary pad >= 2
    idx = torch.arange(-pad, n + pad, device=x.device, dtype=torch.long)
    period = 2 * n
    idx = torch.remainder(idx, period)
    idx = torch.where(idx >= n, period - 1 - idx, idx)
    return torch.index_select(x, dim, idx)


def _separable_box_minmax(
    x: torch.Tensor, half_sizes: Tuple[int, int, int], *, is_max: bool
) -> torch.Tensor:
    """Exact separable N-D box max/min filter with scipy ``reflect`` boundary.

    Works natively on ANY integer dtype (``int16``, ``int32``, ``int64``) and
    floating-point dtype with zero precision loss and zero host syncs.
    """
    op = torch.maximum if is_max else torch.minimum
    out = x
    for axis_offset, r in enumerate(half_sizes):
        if r <= 0:
            continue
        dim = -3 + axis_offset
        if r == 1:
            # 3-tap reflect: exact 2 ops without allocating a padded copy.
            n = int(out.shape[dim])
            if n <= 1:
                continue
            prev_s = out.narrow(dim, 0, n - 1)
            next_s = out.narrow(dim, 1, n - 1)
            left = torch.cat((out.narrow(dim, 0, 1), prev_s), dim=dim)
            right = torch.cat((next_s, out.narrow(dim, n - 1, 1)), dim=dim)
            out = op(op(left, out), right)
        else:
            padded = _reflect_pad_scipy_1d(out, r, dim)
            unfolded = padded.unfold(dim, 2 * r + 1, 1)
            out = unfolded.amax(dim=-1) if is_max else unfolded.amin(dim=-1)
    return out


def seg_erosion_instance_gpu(
    seg: torch.Tensor,
    tsz_h: Union[int, Sequence[int]] = 1,
) -> torch.Tensor:
    """Exact GPU/CPU batched Kisuk instance border erosion.

    Marks any positive voxel whose ``(2*tz+1, 2*ty+1, 2*tx+1)`` reflect window
    contains more than one positive segment ID as background ``0``. Negative
    ignore-sentinel voxels (``seg < 0``) survive unchanged.

    Args:
        seg: Integer tensor of shape ``(B, 1, D, H, W)``, ``(B, D, H, W)``,
             or ``(D, H, W)``.
        tsz_h: Scalar int for XY-only erosion ``(0, tsz_h, tsz_h)``, or length-3
               sequence ``(tz, ty, tx)`` for full 3D anisotropic erosion.
    """
    if isinstance(tsz_h, int):
        half = (0, int(tsz_h), int(tsz_h))
    else:
        vals = tuple(int(v) for v in tsz_h)
        if len(vals) != 3:
            raise ValueError(f"Expected 3D tsz_h sequence, got {vals}")
        half = (vals[0], vals[1], vals[2])

    if seg.numel() == 0 or all(h == 0 for h in half):
        return seg.clone()

    orig_ndim = seg.ndim
    if orig_ndim == 3:
        x = seg.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 4:
        x = seg.unsqueeze(1)
    elif orig_ndim == 5:
        x = seg
    else:
        raise ValueError(f"Expected 3D/4D/5D segmentation tensor, got shape {tuple(seg.shape)}")

    if x.is_floating_point():
        big_val: Union[int, float] = float("inf")
    else:
        big_val = torch.iinfo(x.dtype).max

    big_t = x.new_tensor(big_val)
    pos = torch.where(x > 0, x, big_t)

    win_max = _separable_box_minmax(x, half, is_max=True)
    win_min_pos = _separable_box_minmax(pos, half, is_max=False)
    keep = (win_max == win_min_pos) | (x < 0)
    eroded = torch.where(keep, x, x.new_zeros(()))

    if orig_ndim == 3:
        return eroded[0, 0]
    if orig_ndim == 4:
        return eroded[:, 0]
    return eroded


def parse_offsets(offsets: Sequence[Union[str, Sequence[int]]]) -> List[Offset3D]:
    parsed: List[Offset3D] = []
    for off in offsets:
        if isinstance(off, str):
            parts = off.split("-")
            if len(parts) != 3:
                raise ValueError(f"Invalid offset {off!r}; expected 'z-y-x'")
            parsed.append((int(parts[0]), int(parts[1]), int(parts[2])))
        elif len(off) == 3:
            parsed.append((int(off[0]), int(off[1]), int(off[2])))
        else:
            raise ValueError(f"Invalid offset {off!r}; expected 3 ints or 'z-y-x'")
    return parsed


def _offset_slices(offset: Offset3D) -> Tuple[Tuple[slice, ...], Tuple[slice, ...]]:
    src = []
    dst = []
    for delta in offset:
        if delta > 0:
            src.append(slice(0, -delta))
            dst.append(slice(delta, None))
        elif delta < 0:
            src.append(slice(-delta, None))
            dst.append(slice(0, delta))
        else:
            src.append(slice(None))
            dst.append(slice(None))
    return tuple(src), tuple(dst)


def seg_to_affinity_gpu(
    seg: torch.Tensor,
    offsets: Sequence[Union[str, Sequence[int]]] = ABISS_OFFSETS,
    *,
    affinity_mode: str = "deepem",
    semantic: bool = False,
    output_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact GPU/CPU batched affinity + bool validity mask generation.

    Bit-exact with ``connectomics.data.processing.affinity.seg_to_affinity`` for
    both ``deepem`` (destination-stored) and ``banis`` (source-stored) modes,
    including ``-1`` unlabeled/ignore sentinel handling, with zero CUDA syncs.

    Args:
        seg: Segmentation tensor ``(B, 1, D, H, W)`` or ``(B, D, H, W)``.
        offsets: Sequence of ``"dz-dy-dx"`` strings or ``(dz, dy, dx)`` tuples.
        affinity_mode: ``"deepem"`` or ``"banis"``.
        semantic: Collapse all positive IDs to ``1`` (unit offsets only).
        output_dtype: Dtype of returned affinity values tensor (default ``float32``).

    Returns:
        ``(values, mask)`` of shape ``(B, C, D, H, W)`` where ``values`` has
        ``output_dtype`` and ``mask`` is ``torch.bool``.
    """
    mode = str(affinity_mode).strip().lower()
    if mode not in ("deepem", "banis"):
        raise ValueError(
            f"Unsupported affinity_mode {affinity_mode!r}; expected 'deepem' or 'banis'"
        )

    parsed = parse_offsets(offsets)
    if semantic:
        bad = [o for o in parsed if sum(abs(v) for v in o) > 1]
        if bad:
            raise ValueError(f"semantic=True supports unit offsets only; got {bad}")

    if seg.ndim == 5:
        if seg.shape[1] != 1:
            raise ValueError(f"Expected single-channel seg (B, 1, D, H, W), got {tuple(seg.shape)}")
        s = seg[:, 0]
    elif seg.ndim == 4:
        s = seg
    else:
        raise ValueError(f"Expected 4D/5D seg tensor, got shape {tuple(seg.shape)}")

    if semantic:
        s = torch.where(s > 0, s.new_tensor(1), s)

    b, d, h, w = s.shape
    c = len(parsed)
    values = torch.zeros((b, c, d, h, w), device=s.device, dtype=torch.bool)
    mask = torch.zeros((b, c, d, h, w), device=s.device, dtype=torch.bool)

    fg = s > 0
    labeled = s != -1

    for i, off in enumerate(parsed):
        if off == (0, 0, 0):
            values[:, i] = fg
            mask[:, i] = labeled
            continue
        src_s, dst_s = _offset_slices(off)
        src_idx = (slice(None),) + src_s
        dst_idx = (slice(None),) + dst_s
        store_idx = dst_idx if mode == "deepem" else src_idx
        edges = values[:, i][store_idx]
        torch.eq(s[src_idx], s[dst_idx], out=edges)
        edges.logical_and_(fg[store_idx])
        torch.logical_and(labeled[src_idx], labeled[dst_idx], out=mask[:, i][store_idx])

    out_values = values if output_dtype == torch.bool else values.to(dtype=output_dtype)
    return out_values, mask


def seg_to_binary_gpu(
    seg: torch.Tensor,
    *,
    segment_id: Union[int, Sequence[int], None] = None,
    output_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact GPU/CPU batched binary foreground target + ``(seg != -1)`` validity mask.

    Matches ``connectomics.data.processing.target.seg_to_binary``:
    - ``segment_id=None`` or empty sequence ``[]``/``()`` -> ``seg > 0``
    - scalar ``int`` -> ``seg == int(segment_id)``
    - non-empty sequence of ints -> membership in ``segment_id``
    """
    s = seg if seg.ndim == 5 else seg.unsqueeze(1)
    if segment_id is None:
        fg_bool = s > 0
    elif isinstance(segment_id, int) or not isinstance(segment_id, Sequence):
        fg_bool = s == int(segment_id)  # type: ignore[arg-type]
    else:
        ids = [int(v) for v in segment_id]
        if not ids:
            fg_bool = s > 0
        else:
            fg_bool = torch.zeros_like(s, dtype=torch.bool)
            for sid in ids:
                fg_bool = fg_bool | (s == sid)
    fg = fg_bool.to(dtype=output_dtype)
    mask = s >= 0 if not s.dtype == torch.bool else torch.ones_like(s, dtype=torch.bool)
    return fg, mask


class GPUTargetGenerator:
    """Runs optional instance erosion and multi-task target generation on GPU.

    Replaces CPU ``SegErosionInstanced`` + ``MultiTaskLabelTransformd`` so the
    DataLoader transfers only compact 1-channel ``int32`` segmentations over PCIe
    and expands them to 12-channel affinities + bool masks directly on GPU.
    """

    def __init__(
        self,
        *,
        erosion: Union[int, Sequence[int]] = 0,
        targets: Sequence[Dict[str, Any]],
        emit_gt_seg: bool = False,
        output_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.erosion = erosion
        self.targets = [dict(t) for t in targets]
        self.emit_gt_seg = bool(emit_gt_seg)
        self.output_dtype = output_dtype

    def __call__(self, batch: BatchSample) -> BatchSample:
        if "label" not in batch or batch["label"] is None:
            return batch
        sample = dict(batch)
        seg = sample["label"]
        if (isinstance(self.erosion, int) and self.erosion > 0) or (
            isinstance(self.erosion, (tuple, list)) and any(int(v) > 0 for v in self.erosion)
        ):
            seg = seg_erosion_instance_gpu(seg, self.erosion)

        if self.emit_gt_seg:
            sample["gt_seg"] = seg[:, 0] if seg.ndim == 5 else seg

        if not self.targets:
            # Preserve geometric validity (-1 ignore voxels from OOB spatial ops)
            # so raw-target CE/losses never receive out-of-bounds negative class IDs.
            if seg.dtype != torch.bool:
                valid_mask = seg >= 0
                sample["label_mask"] = valid_mask
                sample["label"] = torch.where(valid_mask, seg, seg.new_zeros(())).to(
                    dtype=self.output_dtype
                )
            else:
                sample["label"] = seg.to(dtype=self.output_dtype)
            return sample

        val_parts: List[torch.Tensor] = []
        mask_parts: List[torch.Tensor] = []

        for spec in self.targets:
            name = str(spec["name"]).strip().lower()
            kwargs = dict(spec.get("kwargs") or {})
            per_target_erosion = kwargs.pop("erosion", 0) or 0
            seg_for_task = seg
            if (isinstance(per_target_erosion, int) and per_target_erosion > 0) or (
                isinstance(per_target_erosion, (tuple, list))
                and any(int(v) > 0 for v in per_target_erosion)
            ):
                if (isinstance(self.erosion, int) and self.erosion > 0) or (
                    isinstance(self.erosion, (tuple, list))
                    and any(int(v) > 0 for v in self.erosion)
                ):
                    raise ValueError(
                        "Per-target kwargs.erosion cannot be combined with non-zero global "
                        "label_transform.erosion."
                    )
                seg_for_task = seg_erosion_instance_gpu(seg, per_target_erosion)

            if name == "affinity":
                offsets: Sequence[Union[str, Sequence[int]]]
                long_range = kwargs.get("long_range", None)
                if long_range is not None:
                    lr = int(long_range)
                    offsets = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (lr, 0, 0), (0, lr, 0), (0, 0, lr)]
                else:
                    offsets = kwargs.get("offsets") or ABISS_OFFSETS
                vals, msk = seg_to_affinity_gpu(
                    seg_for_task,
                    offsets=offsets,
                    affinity_mode=str(kwargs.get("affinity_mode", "deepem")),
                    semantic=bool(kwargs.get("semantic", False)),
                    output_dtype=self.output_dtype,
                )
                val_parts.append(vals)
                mask_parts.append(msk)
            elif name == "binary":
                vals, msk = seg_to_binary_gpu(
                    seg_for_task,
                    segment_id=kwargs.get("segment_id", None),
                    output_dtype=self.output_dtype,
                )
                val_parts.append(vals)
                mask_parts.append(msk)
            else:
                raise ValueError(
                    f"GPUTargetGenerator does not support target {name!r}; "
                    "supported targets: 'affinity', 'binary'."
                )

        sample["label"] = val_parts[0] if len(val_parts) == 1 else torch.cat(val_parts, dim=1)
        if mask_parts:
            sample["label_mask"] = (
                mask_parts[0] if len(mask_parts) == 1 else torch.cat(mask_parts, dim=1)
            )
        return sample


__all__ = [
    "GPUTargetGenerator",
    "Offset3D",
    "parse_offsets",
    "seg_erosion_instance_gpu",
    "seg_to_affinity_gpu",
    "seg_to_binary_gpu",
]
