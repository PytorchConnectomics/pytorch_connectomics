"""GPU-first batched EM and optical artifact simulation transforms.

All transforms operate on ``(B, C, D, H, W)`` PyTorch tensors (CUDA or CPU)
with independent per-sample randomization across the batch dimension and zero
host-device synchronization.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .spec import BatchSample, BatchTransform, CropMargin, Shape3D


def _parse_int_range(val: Union[int, Sequence[int]]) -> Tuple[int, int]:
    if isinstance(val, int):
        return (0, val) if val > 0 else (0, 0)
    seq = list(val)
    if len(seq) == 1:
        v = int(seq[0])
        return (v, v)
    return (int(seq[0]), int(seq[1]))


def _shift_2d_slice(
    tensor: torch.Tensor, dy: int, dx: int, *, wrap: bool = False, fill_value: float = 0.0
) -> torch.Tensor:
    """Shift a ``(..., H, W)`` tensor by ``(dy, dx)`` with wrap or constant fill."""
    if dy == 0 and dx == 0:
        return tensor
    if wrap:
        return torch.roll(tensor, shifts=(dy, dx), dims=(-2, -1))
    out = torch.full_like(tensor, fill_value)
    h, w = int(tensor.shape[-2]), int(tensor.shape[-1])
    src_y = slice(max(0, -dy), min(h, h - dy))
    dst_y = slice(max(0, dy), min(h, h + dy))
    src_x = slice(max(0, -dx), min(w, w - dx))
    dst_x = slice(max(0, dx), min(w, w + dx))
    if dst_y.start < dst_y.stop and dst_x.start < dst_x.stop:
        out[..., dst_y, dst_x] = tensor[..., src_y, src_x]
    return out


class SliceShiftZ(BatchTransform):
    """DeepEM-style Z-section misalignment (slip on one slice or translation below z).

    Applies the exact same spatial displacement to image and label/mask keys.
    """

    def __init__(
        self,
        *,
        prob: float = 0.5,
        displacement: int = 17,
        slip_prob: float = 0.5,
        keys: Sequence[str] = ("image", "label", "mask", "label_aux"),
    ) -> None:
        self.prob = float(prob)
        self.displacement = int(displacement)
        self.slip_prob = float(slip_prob)
        self.keys = tuple(keys)

    def required_margin(self, patch_size: Shape3D) -> CropMargin:
        if self.prob <= 0.0 or self.displacement <= 0:
            return CropMargin(0, 0, 0)
        d = max(0, self.displacement)
        return CropMargin(0, d, d)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> List[Optional[Tuple[int, int, int, bool]]]:
        d = in_shape[0]
        ops: List[Optional[Tuple[int, int, int, bool]]] = []
        for _ in range(batch_size):
            if d < 2 or self.displacement <= 0 or rng.random() >= self.prob:
                ops.append(None)
                continue
            z_idx = int(rng.integers(1, d))
            dy = int(rng.integers(-self.displacement, self.displacement + 1))
            dx = int(rng.integers(-self.displacement, self.displacement + 1))
            is_slip = bool(rng.random() < self.slip_prob)
            ops.append((z_idx, dy, dx, is_slip))
        return ops

    def apply(
        self, batch: BatchSample, params: List[Optional[Tuple[int, int, int, bool]]]
    ) -> BatchSample:
        if all(p is None for p in params):
            return batch
        sample = dict(batch)
        for k in self.keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k].clone()
            fill_val = -1.0 if k == "label" else 0.0
            uint16_dt = getattr(torch, "uint16", None)
            if fill_val < 0 and (
                x.dtype in (torch.bool, torch.uint8)
                or (uint16_dt is not None and x.dtype == uint16_dt)
            ):
                x = x.to(torch.int32)
            for b, op in enumerate(params):
                if op is None:
                    continue
                z_idx, dy, dx, is_slip = op
                if is_slip:
                    x[b, :, z_idx] = _shift_2d_slice(
                        x[b, :, z_idx], dy, dx, wrap=False, fill_value=fill_val
                    )
                else:
                    x[b, :, z_idx:] = _shift_2d_slice(
                        x[b, :, z_idx:], dy, dx, wrap=False, fill_value=fill_val
                    )
            sample[k] = x
        return sample


class SliceShiftAll(BatchTransform):
    """BANIS-style independent per-slice shifts along configurable spatial axes."""

    def __init__(
        self,
        *,
        prob: float = 0.5,
        slice_prob: float = 0.05,
        shift_magnitude: int = 10,
        spatial_axes: Sequence[int] = (0, 1, 2),
        wrap: bool = True,
        keys: Sequence[str] = ("image", "label", "mask", "label_aux"),
    ) -> None:
        self.prob = float(prob)
        self.slice_prob = float(slice_prob)
        self.shift_magnitude = int(shift_magnitude)
        self.spatial_axes = tuple(int(a) for a in spatial_axes)
        self.wrap = bool(wrap)
        self.keys = tuple(keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> List[List[Tuple[int, int, int, int]]]:
        all_ops: List[List[Tuple[int, int, int, int]]] = []
        for _ in range(batch_size):
            ops: List[Tuple[int, int, int, int]] = []
            if self.shift_magnitude > 0 and rng.random() < self.prob:
                ax = int(self.spatial_axes[int(rng.integers(0, len(self.spatial_axes)))])
                n_slices = in_shape[ax]
                selected = np.flatnonzero(rng.random(n_slices) < self.slice_prob)
                for s in selected:
                    d0 = int(rng.integers(-self.shift_magnitude, self.shift_magnitude + 1))
                    d1 = int(rng.integers(-self.shift_magnitude, self.shift_magnitude + 1))
                    if d0 != 0 or d1 != 0:
                        ops.append((ax, int(s), d0, d1))
            all_ops.append(ops)
        return all_ops

    def apply(
        self, batch: BatchSample, params: List[List[Tuple[int, int, int, int]]]
    ) -> BatchSample:
        if all(not ops for ops in params):
            return batch
        sample = dict(batch)
        for k in self.keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k].clone()
            fill_val = -1.0 if (k == "label" and not self.wrap) else 0.0
            uint16_dt = getattr(torch, "uint16", None)
            if fill_val < 0 and (
                x.dtype in (torch.bool, torch.uint8)
                or (uint16_dt is not None and x.dtype == uint16_dt)
            ):
                x = x.to(torch.int32)
            for b, ops in enumerate(params):
                for ax, s, d0, d1 in ops:
                    if ax == 0:
                        x[b, :, s, :, :] = _shift_2d_slice(
                            x[b, :, s, :, :], d0, d1, wrap=self.wrap, fill_value=fill_val
                        )
                    elif ax == 1:
                        x[b, :, :, s, :] = _shift_2d_slice(
                            x[b, :, :, s, :], d0, d1, wrap=self.wrap, fill_value=fill_val
                        )
                    else:
                        x[b, :, :, :, s] = _shift_2d_slice(
                            x[b, :, :, :, s], d0, d1, wrap=self.wrap, fill_value=fill_val
                        )
            sample[k] = x
        return sample


class SliceDropZ(BatchTransform):
    """DeepEM-style missing section defect: full or partial Z-slice fill (image only)."""

    def __init__(
        self,
        *,
        prob: float = 0.5,
        num_sections: Union[int, Sequence[int]] = (0, 5),
        full_section_prob: float = 0.5,
        partial_ratio_range: Tuple[float, float] = (0.25, 0.75),
        fill_value_range: Tuple[float, float] = (0.0, 1.0),
        image_keys: Sequence[str] = ("image",),
    ) -> None:
        self.prob = float(prob)
        self.num_sections = _parse_int_range(num_sections)
        self.full_section_prob = float(full_section_prob)
        self.partial_ratio_range = (float(partial_ratio_range[0]), float(partial_ratio_range[1]))
        self.fill_value_range = (float(fill_value_range[0]), float(fill_value_range[1]))
        self.image_keys = tuple(image_keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> List[List[Tuple[int, float, Optional[Tuple[int, int, int, int]]]]]:
        d, h, w = in_shape
        lo_n, hi_n = self.num_sections
        batch_ops: List[List[Tuple[int, float, Optional[Tuple[int, int, int, int]]]]] = []
        for _ in range(batch_size):
            ops: List[Tuple[int, float, Optional[Tuple[int, int, int, int]]]] = []
            if d > 0 and hi_n > 0 and rng.random() < self.prob:
                hi_eff = min(hi_n, d)
                lo_eff = min(max(0, lo_n), hi_eff)
                n = int(rng.integers(lo_eff, hi_eff + 1))
                if n > 0:
                    z_indices = rng.choice(d, size=n, replace=False)
                    for z in z_indices:
                        fv = float(rng.uniform(*self.fill_value_range))
                        if rng.random() < self.full_section_prob:
                            ops.append((int(z), fv, None))
                        else:
                            ratio = float(rng.uniform(*self.partial_ratio_range))
                            bh = max(1, int(round(h * ratio)))
                            bw = max(1, int(round(w * ratio)))
                            y0 = int(rng.integers(0, max(1, h - bh + 1)))
                            x0 = int(rng.integers(0, max(1, w - bw + 1)))
                            ops.append((int(z), fv, (y0, y0 + bh, x0, x0 + bw)))
            batch_ops.append(ops)
        return batch_ops

    def apply(self, batch: BatchSample, params: Any) -> BatchSample:
        if all(not ops for ops in params):
            return batch
        sample = dict(batch)
        for k in self.image_keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k].clone()
            for b, ops in enumerate(params):
                for z, fv, box in ops:
                    if box is None:
                        x[b, :, z, :, :] = fv
                    else:
                        y0, y1, x0, x1 = box
                        x[b, :, z, y0:y1, x0:x1] = fv
            sample[k] = x
        return sample


class SliceDropAll(BatchTransform):
    """BANIS-style independent per-slice drops across configurable axes (image only)."""

    def __init__(
        self,
        *,
        prob: float = 0.5,
        slice_prob: float = 0.05,
        spatial_axes: Sequence[int] = (0, 1, 2),
        fill_value: float = 0.0,
        preserve_boundaries: bool = False,
        image_keys: Sequence[str] = ("image",),
    ) -> None:
        self.prob = float(prob)
        self.slice_prob = float(slice_prob)
        self.spatial_axes = tuple(int(a) for a in spatial_axes)
        self.fill_value = float(fill_value)
        self.preserve_boundaries = bool(preserve_boundaries)
        self.image_keys = tuple(image_keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> List[Optional[Tuple[int, List[int]]]]:
        ops: List[Optional[Tuple[int, List[int]]]] = []
        for _ in range(batch_size):
            if rng.random() >= self.prob:
                ops.append(None)
                continue
            ax = int(self.spatial_axes[int(rng.integers(0, len(self.spatial_axes)))])
            depth = in_shape[ax]
            candidates: np.ndarray
            if self.preserve_boundaries:
                if depth <= 2:
                    ops.append(None)
                    continue
                candidates = np.arange(1, depth - 1, dtype=np.int64)
            else:
                candidates = np.arange(depth, dtype=np.int64)
            idx = [
                int(candidates[i])
                for i in np.flatnonzero(rng.random(len(candidates)) < self.slice_prob)
            ]
            ops.append((ax, idx) if idx else None)
        return ops

    def apply(
        self, batch: BatchSample, params: List[Optional[Tuple[int, List[int]]]]
    ) -> BatchSample:
        if all(p is None for p in params):
            return batch
        sample = dict(batch)
        for k in self.image_keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k].clone()
            for b, op in enumerate(params):
                if op is None:
                    continue
                ax, idx = op
                idx_t = torch.tensor(idx, dtype=torch.long, device=x.device)
                if ax == 0:
                    x[b].index_fill_(1, idx_t, self.fill_value)
                elif ax == 1:
                    x[b].index_fill_(2, idx_t, self.fill_value)
                else:
                    x[b].index_fill_(3, idx_t, self.fill_value)
            sample[k] = x
        return sample


class LostSection(BatchTransform):
    """DeepEM lost-section defect: replace k Z-slices with adjacent neighbor (image only)."""

    def __init__(
        self,
        *,
        prob: float = 0.5,
        num_sections: Union[int, Sequence[int]] = 1,
        mode: str = "random_neighbor",
        image_keys: Sequence[str] = ("image",),
    ) -> None:
        self.prob = float(prob)
        if isinstance(num_sections, int):
            self.num_sections: Tuple[int, int] = (int(num_sections), int(num_sections))
        else:
            seq = [int(v) for v in num_sections]
            if len(seq) == 1:
                self.num_sections = (seq[0], seq[0])
            else:
                self.num_sections = (seq[0], seq[1])
        self.mode = str(mode)
        self.image_keys = tuple(image_keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> List[List[Tuple[int, int, Optional[int]]]]:
        d = in_shape[0]
        mode_norm = self.mode.strip().lower()
        lo_n, hi_n = self.num_sections
        batch_ops: List[List[Tuple[int, int, Optional[int]]]] = []
        for _ in range(batch_size):
            ops: List[Tuple[int, int, Optional[int]]] = []
            # Exclude boundary slices (0 and d - 1), matching canonical RandLostSectiond,
            # so previous/next/interpolate always have valid adjacent neighbors.
            if d > 2 and hi_n > 0 and rng.random() < self.prob:
                max_n = d - 2
                hi_eff = min(hi_n, max_n)
                lo_eff = min(max(0, lo_n), hi_eff)
                n = int(rng.integers(lo_eff, hi_eff + 1))
                if n > 0:
                    z_indices = rng.choice(np.arange(1, d - 1), size=n, replace=False)
                    for z in z_indices:
                        zi = int(z)
                        if mode_norm == "interpolate":
                            ops.append((zi, zi - 1, zi + 1))
                        elif mode_norm in ("prev", "previous"):
                            ops.append((zi, zi - 1, None))
                        elif mode_norm == "next":
                            ops.append((zi, zi + 1, None))
                        else:
                            src = zi - 1 if rng.random() < 0.5 else zi + 1
                            ops.append((zi, src, None))
            batch_ops.append(ops)
        return batch_ops

    def apply(
        self, batch: BatchSample, params: List[List[Tuple[int, int, Optional[int]]]]
    ) -> BatchSample:
        if all(not ops for ops in params):
            return batch
        sample = dict(batch)
        for k in self.image_keys:
            if k not in sample or sample[k] is None:
                continue
            orig = sample[k]
            x = orig.clone()
            for b, ops in enumerate(params):
                for dst, src_a, src_b in ops:
                    if src_b is None:
                        x[b, :, dst] = orig[b, :, src_a]
                    else:
                        avg = 0.5 * (orig[b, :, src_a].float() + orig[b, :, src_b].float())
                        x[b, :, dst] = (
                            avg.to(orig.dtype)
                            if orig.is_floating_point()
                            else avg.round().to(orig.dtype)
                        )
            sample[k] = x
        return sample


class SectionGap(BatchTransform):
    """ZettaAI 2024 section-gap defect: blank a contiguous slab of Z-slices."""

    def __init__(
        self,
        *,
        prob: float = 0.3,
        num_sections: int = 2,
        fill_value: float = 0.0,
        image_keys: Sequence[str] = ("image",),
    ) -> None:
        self.prob = float(prob)
        self.num_sections = int(num_sections)
        self.fill_value = float(fill_value)
        self.image_keys = tuple(image_keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> List[Optional[Tuple[int, int]]]:
        d = in_shape[0]
        ops: List[Optional[Tuple[int, int]]] = []
        for _ in range(batch_size):
            if d <= 1 or self.num_sections <= 0 or rng.random() >= self.prob:
                ops.append(None)
                continue
            k = int(rng.integers(1, min(self.num_sections, d) + 1))
            z0 = int(rng.integers(0, max(1, d - k + 1)))
            ops.append((z0, z0 + k))
        return ops

    def apply(self, batch: BatchSample, params: List[Optional[Tuple[int, int]]]) -> BatchSample:
        if all(p is None for p in params):
            return batch
        sample = dict(batch)
        for k in self.image_keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k].clone()
            for b, op in enumerate(params):
                if op is not None:
                    z0, z1 = op
                    x[b, :, z0:z1] = self.fill_value
            sample[k] = x
        return sample


class OutOfFocusBlur(BatchTransform):
    """DeepEM out-of-focus blur: separable GPU 2D Gaussian blur on selected Z slices."""

    def __init__(
        self,
        *,
        prob: float = 0.5,
        sections: Union[int, Sequence[int]] = (0, 5),
        kernel_size: int = 11,
        sigma_range: Tuple[float, float] = (1.0, 3.0),
        full_section_prob: float = 0.5,
        partial_ratio_range: Tuple[float, float] = (0.25, 0.75),
        image_keys: Sequence[str] = ("image",),
    ) -> None:
        self.prob = float(prob)
        self.sections = _parse_int_range(sections)
        ks = int(kernel_size)
        self.kernel_size = ks if ks % 2 == 1 else ks + 1
        self.sigma_range = (float(sigma_range[0]), float(sigma_range[1]))
        self.full_section_prob = float(full_section_prob)
        self.partial_ratio_range = (float(partial_ratio_range[0]), float(partial_ratio_range[1]))
        self.image_keys = tuple(image_keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> List[List[Tuple[int, float, Optional[Tuple[int, int, int, int]]]]]:
        d, h, w = in_shape
        lo_n, hi_n = self.sections
        batch_ops: List[List[Tuple[int, float, Optional[Tuple[int, int, int, int]]]]] = []
        for _ in range(batch_size):
            ops: List[Tuple[int, float, Optional[Tuple[int, int, int, int]]]] = []
            if d > 0 and hi_n > 0 and rng.random() < self.prob:
                hi_eff = min(hi_n, d)
                lo_eff = min(max(0, lo_n), hi_eff)
                n = int(rng.integers(lo_eff, hi_eff + 1))
                if n > 0:
                    z_indices = rng.choice(d, size=n, replace=False)
                    sigma = float(rng.uniform(*self.sigma_range))
                    for z in z_indices:
                        if rng.random() < self.full_section_prob:
                            ops.append((int(z), sigma, None))
                        else:
                            ratio = float(rng.uniform(*self.partial_ratio_range))
                            bh = max(1, int(round(h * ratio)))
                            bw = max(1, int(round(w * ratio)))
                            y0 = int(rng.integers(0, max(1, h - bh + 1)))
                            x0 = int(rng.integers(0, max(1, w - bw + 1)))
                            ops.append((int(z), sigma, (y0, y0 + bh, x0, x0 + bw)))
            batch_ops.append(ops)
        return batch_ops

    def _blur_2d_batch(self, slices: torch.Tensor, sigmas: List[float]) -> torch.Tensor:
        """Separable 2D Gaussian blur on ``(N, C, H, W)`` with per-slice sigmas."""
        n, c, h, w = slices.shape
        device, dtype = slices.device, slices.dtype
        pad = self.kernel_size // 2
        coords = torch.arange(self.kernel_size, device=device, dtype=torch.float32) - pad
        sig_t = torch.tensor(sigmas, device=device, dtype=torch.float32).clamp_min(1e-3)
        # (N, K) 1D Gaussian kernels
        k1d = torch.exp(-0.5 * (coords.unsqueeze(0) / sig_t.unsqueeze(1)) ** 2)
        k1d = k1d / k1d.sum(dim=1, keepdim=True)
        # Expand to per-(N*C) grouped conv2d weights
        k1d_rep = k1d.repeat_interleave(c, dim=0).to(dtype)  # (N*C, K)
        ky = k1d_rep.view(n * c, 1, self.kernel_size, 1)
        kx = k1d_rep.view(n * c, 1, 1, self.kernel_size)

        x_flat = slices.reshape(1, n * c, h, w)
        y_mode = "reflect" if pad < h else "replicate"
        x_mode = "reflect" if pad < w else "replicate"
        x_flat = F.pad(x_flat, (0, 0, pad, pad), mode=y_mode)
        x_flat = F.conv2d(x_flat, ky, groups=n * c)
        x_flat = F.pad(x_flat, (pad, pad, 0, 0), mode=x_mode)
        x_flat = F.conv2d(x_flat, kx, groups=n * c)
        return x_flat.reshape(n, c, h, w)

    def apply(self, batch: BatchSample, params: Any) -> BatchSample:
        flat_items: List[Tuple[int, int, float, Optional[Tuple[int, int, int, int]]]] = []
        for b, ops in enumerate(params):
            for z, sigma, box in ops:
                flat_items.append((b, z, sigma, box))
        if not flat_items:
            return batch

        sample = dict(batch)
        for k in self.image_keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k].clone()
            slices = torch.stack([x[b, :, z] for b, z, _, _ in flat_items], dim=0)
            blurred = self._blur_2d_batch(slices, [s for _, _, s, _ in flat_items])
            for i, (b, z, _, box) in enumerate(flat_items):
                if box is None:
                    x[b, :, z] = blurred[i]
                else:
                    y0, y1, x0, x1 = box
                    x[b, :, z, y0:y1, x0:x1] = blurred[i, :, y0:y1, x0:x1]
            sample[k] = x
        return sample


class BoxOcclusion(BatchTransform):
    """3D box occlusion / missing-parts defect (fill, constant, or Gaussian noise)."""

    def __init__(
        self,
        *,
        prob: float = 0.2,
        hole_ratio_range: Tuple[float, float] = (0.1, 0.25),
        num_boxes_range: Tuple[int, int] = (1, 1),
        single_section: bool = False,
        mode: str = "fill",
        fill_value: float = 0.0,
        noise_std: float = 0.2,
        image_keys: Sequence[str] = ("image",),
    ) -> None:
        self.prob = float(prob)
        self.hole_ratio_range = (float(hole_ratio_range[0]), float(hole_ratio_range[1]))
        self.num_boxes_range = (int(num_boxes_range[0]), int(num_boxes_range[1]))
        self.single_section = bool(single_section)
        self.mode = str(mode)
        self.fill_value = float(fill_value)
        self.noise_std = float(noise_std)
        self.image_keys = tuple(image_keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        d, h, w = in_shape
        batch_boxes: List[List[Tuple[int, int, int, int, int, int]]] = []
        for _ in range(batch_size):
            boxes = []
            if rng.random() < self.prob:
                n_boxes = int(rng.integers(self.num_boxes_range[0], self.num_boxes_range[1] + 1))
                for _ in range(n_boxes):
                    if self.single_section:
                        # Canonical RandMissingPartsd geometry: single Z-section, square pixel or fractional hole.
                        bd = 1
                        hole_val = float(rng.uniform(*self.hole_ratio_range))
                        if self.hole_ratio_range[1] <= 1.0:
                            bh = max(1, min(h, int(h * hole_val)))
                            bw = max(1, min(w, int(w * hole_val)))
                        else:
                            hole_px = max(1, int(round(hole_val)))
                            bh = min(h, hole_px)
                            bw = min(w, hole_px)
                    else:
                        rz = float(rng.uniform(*self.hole_ratio_range))
                        ry = float(rng.uniform(*self.hole_ratio_range))
                        rx = float(rng.uniform(*self.hole_ratio_range))
                        bd = max(1, min(d, int(math.ceil(d * rz))))
                        bh = max(1, min(h, int(math.ceil(h * ry))))
                        bw = max(1, min(w, int(math.ceil(w * rx))))
                    z0 = int(rng.integers(0, max(1, d - bd + 1)))
                    y0 = int(rng.integers(0, max(1, h - bh + 1)))
                    x0 = int(rng.integers(0, max(1, w - bw + 1)))
                    boxes.append((z0, z0 + bd, y0, y0 + bh, x0, x0 + bw))
            batch_boxes.append(boxes)
        return {"boxes": batch_boxes, "seed": int(rng.integers(0, 2**31 - 1))}

    def apply(self, batch: BatchSample, params: Dict[str, Any]) -> BatchSample:
        batch_boxes = params["boxes"]
        if all(not bs for bs in batch_boxes):
            return batch
        sample = dict(batch)
        device = sample["image"].device
        gen = None
        if self.mode == "noise":
            gen = torch.Generator(device=device)
            gen.manual_seed(params["seed"])
        for k in self.image_keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k].clone()
            for b, boxes in enumerate(batch_boxes):
                for z0, z1, y0, y1, x0, x1 in boxes:
                    if self.mode == "noise":
                        region = x[b, :, z0:z1, y0:y1, x0:x1]
                        noise = torch.randn(
                            region.shape, generator=gen, device=device, dtype=region.dtype
                        )
                        x[b, :, z0:z1, y0:y1, x0:x1] = (region + noise * self.noise_std).clamp(
                            0.0, 1.0
                        )
                    else:
                        x[b, :, z0:z1, y0:y1, x0:x1] = self.fill_value
            sample[k] = x
        return sample


__all__ = [
    "BoxOcclusion",
    "LostSection",
    "OutOfFocusBlur",
    "SectionGap",
    "SliceDropAll",
    "SliceDropZ",
    "SliceShiftAll",
    "SliceShiftZ",
]
