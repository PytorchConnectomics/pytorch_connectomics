"""Fast float32 drop-in subclasses of hot MONAI augmentation transforms.

These subclasses keep full compatibility with MONAI's public types, ``set_random_state``,
and fallback behavior while avoiding MONAI's float64 intermediate grids/noise and redundant
per-axis/per-key memory copies on CPU DataLoader workers.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from monai.config import KeysCollection, NdarrayOrTensor
from monai.data import MetaTensor
from monai.transforms import (
    RandAdjustContrastd as _MonaiRandAdjustContrastd,
)
from monai.transforms import (
    RandAffined as _MonaiRandAffined,
)
from monai.transforms import (
    RandFlipd as _MonaiRandFlipd,
)
from monai.transforms import (
    RandGaussianNoised as _MonaiRandGaussianNoised,
)
from monai.transforms import (
    Resample,
)
from monai.utils import convert_to_dst_type, ensure_tuple, fall_back_tuple


def _reflect_norm_grid_oob_(grid: torch.Tensor) -> torch.Tensor:
    """Reflect only out-of-bounds ``[-1, 1]`` coordinates in-place (align_corners=False).

    After reflection, every coordinate lies inside ``[-1, 1]`` and calling
    ``F.grid_sample(..., padding_mode="border", align_corners=False)`` matches
    ``padding_mode="reflection"`` while avoiding PyTorch's slow scalar per-voxel
    ``std::fmod`` reflection loop on CPU.
    """
    if float(grid.min()) < -1.0 or float(grid.max()) > 1.0:
        oob = (grid < -1.0) | (grid > 1.0)
        vals = grid[oob]
        u = (vals + 1.0).abs_()
        flips = torch.floor(u * 0.5)
        rem = u - 2.0 * flips
        odd = (flips.to(torch.int32) & 1).bool()
        grid[oob] = torch.where(odd, 1.0 - rem, rem - 1.0)
    return grid


def _reflect_voxel_coords(v: torch.Tensor, size: int) -> torch.Tensor:
    """Reflect voxel coordinates across ``[-0.5, size - 0.5]`` (align_corners=False)."""
    if size <= 1:
        return torch.zeros_like(v)
    hi = float(size) - 0.5
    oob = (v < -0.5) | (v > hi)
    if bool(oob.any()):
        v = v.clone()
        vals = v[oob]
        u = (vals + 0.5).abs()
        span = float(size)
        flips = torch.floor(u / span)
        rem = u - span * flips
        odd = (flips.to(torch.int64) & 1).bool()
        v[oob] = torch.where(odd, hi - rem, rem - 0.5)
    return v


def _sample_nearest_int_3d(
    src: torch.Tensor,
    grid: torch.Tensor,
    padding_mode: str,
) -> torch.Tensor:
    """Lossless integer nearest-neighbor 3D sampling matching ``F.grid_sample`` (align_corners=False).

    Avoids casting ``int64`` / large integer IDs (> 2^24) through ``float32``.
    """
    C, D_in, H_in, W_in = src.shape
    D_out, H_out, W_out = int(grid.shape[1]), int(grid.shape[2]), int(grid.shape[3])
    g = grid[0]
    fx = ((g[..., 0] + 1.0) * float(W_in) - 1.0) * 0.5
    fy = ((g[..., 1] + 1.0) * float(H_in) - 1.0) * 0.5
    fz = ((g[..., 2] + 1.0) * float(D_in) - 1.0) * 0.5
    if padding_mode == "reflection":
        fx = _reflect_voxel_coords(fx, W_in)
        fy = _reflect_voxel_coords(fy, H_in)
        fz = _reflect_voxel_coords(fz, D_in)
    ix = torch.round(fx).to(torch.int64)
    iy = torch.round(fy).to(torch.int64)
    iz = torch.round(fz).to(torch.int64)

    oob: torch.Tensor | None = None
    if padding_mode == "zeros":
        oob = (ix < 0) | (ix >= W_in) | (iy < 0) | (iy >= H_in) | (iz < 0) | (iz >= D_in)

    ix = ix.clamp(0, W_in - 1)
    iy = iy.clamp(0, H_in - 1)
    iz = iz.clamp(0, D_in - 1)
    flat_idx = (iz * (H_in * W_in) + iy * W_in + ix).reshape(-1)
    src_flat = src.contiguous().reshape(C, D_in * H_in * W_in)
    out = src_flat[:, flat_idx].reshape(C, D_out, H_out, W_out)
    if oob is not None:
        uint16_dt = getattr(torch, "uint16", None)
        if uint16_dt is not None and out.dtype == uint16_dt:
            out = out.to(torch.int32).masked_fill(oob.unsqueeze(0), 0).to(uint16_dt)
        else:
            out = out.masked_fill(oob.unsqueeze(0), 0)
    return out


class RandAffined(_MonaiRandAffined):
    """Drop-in ``monai.transforms.RandAffined`` with a zero-numba float32 3D fast path.

    When ``self.rand_affine.resampler`` is the default ``monai.transforms.Resample`` (not
    swapped for ``NumbaAffineResample``), builds the 3D affine sampling grid in float32 via
    separable 1D broadcasts instead of ``create_grid`` + ``4x4`` matmul, pre-reflects only
    out-of-bounds coordinates once across all keys, and resamples in float32 using
    ``F.grid_sample(..., padding_mode="border")``. Any ineligible case delegates verbatim to
    ``super().__call__``.
    """

    _do_transform: bool

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._axis_cache: dict[tuple[int, str], torch.Tensor] = {}

    def _centered_axis(self, size: int, device: torch.device) -> torch.Tensor:
        key = (size, str(device))
        cached = self._axis_cache.get(key)
        if cached is None:
            cached = torch.linspace(
                -(size - 1) / 2.0,
                (size - 1) / 2.0,
                size,
                device=device,
                dtype=torch.float32,
            )
            if len(self._axis_cache) < 32:
                self._axis_cache[key] = cached
        return cached

    def _can_use_fast_path(
        self,
        d: dict[Hashable, Any],
        first_item: Any,
        sp_size: tuple[int, ...],
        lazy_: bool,
    ) -> bool:
        # Delegate whenever a custom resampler (e.g. NumbaAffineResample) is installed.
        if type(self.rand_affine.resampler) is not Resample:
            return False
        if lazy_ or len(sp_size) != 3:
            return False
        if not self.rand_affine.resampler.norm_coords or self.rand_affine.resampler.align_corners:
            return False
        for key, mode, padding_mode in self.key_iterator(d, self.mode, self.padding_mode):
            item = d[key]
            if isinstance(item, torch.Tensor) and item.requires_grad:
                return False
            if isinstance(item, MetaTensor) and item.pending_operations:
                return False
            if item.ndim != 4 or tuple(int(v) for v in item.shape[1:]) != sp_size:
                return False
            if str(mode) not in ("bilinear", "nearest"):
                return False
            if str(padding_mode) not in ("reflection", "border", "zeros"):
                return False
        return True

    def __call__(
        self,
        data: Mapping[Hashable, NdarrayOrTensor],
        lazy: bool | None = None,
    ) -> dict[Hashable, NdarrayOrTensor]:
        d = dict(data)
        first_key: Hashable = self.first_key(d)
        if first_key == ():
            return d

        first_item = d[first_key]
        spatial_size = (
            first_item.peek_pending_shape()
            if isinstance(first_item, MetaTensor)
            else first_item.shape[1:]
        )
        sp_size = tuple(
            int(v) for v in fall_back_tuple(self.rand_affine.spatial_size, spatial_size)
        )
        lazy_ = bool(self.lazy if lazy is None else lazy)

        if not self._can_use_fast_path(d, first_item, sp_size, lazy_):
            return super().__call__(data, lazy=lazy)

        self.randomize(None)
        self.rand_affine.randomize()
        do_resampling = bool(
            self._do_transform or (sp_size != tuple(int(v) for v in ensure_tuple(spatial_size)))
        )

        if not do_resampling:
            for key, mode in self.key_iterator(d, self.mode):
                item = d[key]
                is_nearest = str(mode) == "nearest"
                if isinstance(item, torch.Tensor):
                    src = item.as_tensor() if isinstance(item, MetaTensor) else item
                    keep_int = is_nearest and (
                        src.dtype == torch.int64
                        or (
                            src.dtype == torch.int32
                            and src.numel() > 0
                            and int(src.abs().max()) > (1 << 24)
                        )
                    )
                    if keep_int:
                        d[key] = item
                    else:
                        d[key] = item.to(torch.float32) if item.dtype != torch.float32 else item
                elif isinstance(item, np.ndarray):
                    arr = np.ascontiguousarray(item)
                    keep_int = is_nearest and (
                        arr.dtype == np.int64
                        or (
                            arr.dtype == np.int32
                            and arr.size > 0
                            and int(np.max(np.abs(arr))) > (1 << 24)
                        )
                    )
                    if keep_int:
                        d[key] = torch.from_numpy(arr)
                    else:
                        d[key] = torch.from_numpy(arr.astype(np.float32, copy=False))
            self._do_transform = False
            return d

        # Sample the 4x4 affine matrix lazily (no voxel grid materialized).
        self.rand_affine.rand_affine_grid(spatial_size=sp_size, randomize=True, lazy=True)
        aff = self.rand_affine.rand_affine_grid.get_transformation_matrix()

        device = first_item.device if isinstance(first_item, torch.Tensor) else torch.device("cpu")
        D, H, W = sp_size
        A = aff[:3, :3].to(device=device, dtype=torch.float32)
        b = aff[:3, 3].to(device=device, dtype=torch.float32)
        scales = torch.tensor(
            [2.0 / max(2, D), 2.0 / max(2, H), 2.0 / max(2, W)],
            device=device,
            dtype=torch.float32,
        )
        # Reverse spatial order (z, y, x) -> (x, y, z) for PyTorch grid_sample.
        Ar = (A * scales[:, None]).flip(0)
        br = (b * scales).flip(0)

        cz = self._centered_axis(D, device)
        cy = self._centered_axis(H, device)
        cx = self._centered_axis(W, device)
        uz = cz[:, None] * Ar[:, 0] + br
        uy = cy[:, None] * Ar[:, 1]
        ux = cx[:, None] * Ar[:, 2]
        grid_raw = (
            (uz[:, None, :] + uy[None, :, :])[:, :, None, :] + ux[None, None, :, :]
        ).unsqueeze(0)

        grid_reflected: torch.Tensor | None = None
        for key, mode, padding_mode in self.key_iterator(d, self.mode, self.padding_mode):
            item = d[key]
            pad_str = str(padding_mode)
            mode_str = str(mode)
            if isinstance(item, torch.Tensor):
                src = item.as_tensor() if isinstance(item, MetaTensor) else item
            else:
                src = torch.from_numpy(np.ascontiguousarray(item))
            if src.device != device:
                src = src.to(device=device)

            if mode_str == "nearest" and not src.is_floating_point():
                out = _sample_nearest_int_3d(src, grid_raw, pad_str)
                keep_int = src.dtype == torch.int64 or (
                    src.dtype == torch.int32
                    and src.numel() > 0
                    and int(src.abs().max()) > (1 << 24)
                )
                if not keep_int:
                    out = out.to(dtype=torch.float32)
            else:
                if pad_str == "reflection":
                    if grid_reflected is None:
                        grid_reflected = _reflect_norm_grid_oob_(grid_raw.clone())
                    grid_use = grid_reflected
                    grid_pad = "border"
                else:
                    grid_use = grid_raw
                    grid_pad = pad_str
                out = F.grid_sample(
                    src.to(dtype=torch.float32).unsqueeze(0),
                    grid_use,
                    mode=mode_str,
                    padding_mode=grid_pad,
                    align_corners=False,
                )[0]
            if isinstance(item, MetaTensor):
                dst_dtype = out.dtype if not out.is_floating_point() else np.float32
                d[key], *_ = convert_to_dst_type(out, dst=item, dtype=dst_dtype)
            else:
                # Match MONAI RandAffined output type (float32 Tensor, or exact int for large IDs).
                d[key] = out

        self._do_transform = True
        return d


class RandGaussianNoised(_MonaiRandGaussianNoised):
    """Drop-in ``monai.transforms.RandGaussianNoised`` generating float32 noise directly."""

    _do_transform: bool

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fast_rng = np.random.Generator(np.random.SFC64(int(self.R.randint(0, 2**31 - 1))))

    def set_random_state(self, seed=None, state=None):
        super().set_random_state(seed=seed, state=state)
        self._fast_rng = np.random.Generator(np.random.SFC64(int(self.R.randint(0, 2**31 - 1))))
        return self

    def __call__(self, data: Mapping[Hashable, NdarrayOrTensor]) -> dict[Hashable, NdarrayOrTensor]:
        # Validate fast-path eligibility BEFORE randomizing so fallback never double-randomizes.
        for key in self.key_iterator(data):
            if key not in data:
                continue
            item = data[key]
            if isinstance(item, torch.Tensor):
                if item.requires_grad or item.device.type != "cpu" or not item.is_floating_point():
                    return super().__call__(data)
            elif isinstance(item, np.ndarray):
                if not np.issubdtype(item.dtype, np.floating):
                    return super().__call__(data)

        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        rgn = self.rand_gaussian_noise
        std = float(self.R.uniform(0.0, rgn.std)) if rgn.sample_std else float(rgn.std)
        mean = float(rgn.mean)

        for key in self.key_iterator(d):
            if key not in d:
                continue
            item = d[key]
            if isinstance(item, torch.Tensor):
                noise_np = self._fast_rng.standard_normal(size=tuple(item.shape), dtype=np.float32)
                if std != 1.0:
                    noise_np *= np.float32(std)
                if mean != 0.0:
                    noise_np += np.float32(mean)
                noise_t = torch.from_numpy(noise_np)
                if item.dtype != torch.float32:
                    noise_t = noise_t.to(item.dtype)
                if isinstance(item, MetaTensor):
                    base = item.as_tensor()
                    out_t = base.add(noise_t)
                    d[key] = MetaTensor(
                        out_t,
                        meta=item.meta,
                        applied_operations=item.applied_operations,
                    )
                else:
                    d[key] = item.add(noise_t)
            else:
                arr = np.ascontiguousarray(item, dtype=np.float32)
                noise_np = self._fast_rng.standard_normal(size=arr.shape, dtype=np.float32)
                if std != 1.0:
                    noise_np *= np.float32(std)
                if mean != 0.0:
                    noise_np += np.float32(mean)
                noise_np += arr
                d[key] = noise_np
        return d


class RandAdjustContrastd(_MonaiRandAdjustContrastd):
    """Drop-in ``monai.transforms.RandAdjustContrastd`` using fast float32 gamma."""

    def __call__(self, data: Mapping[Hashable, NdarrayOrTensor]) -> dict[Hashable, NdarrayOrTensor]:
        adj = self.adjuster
        if self.invert_image or adj.retain_stats:
            return super().__call__(data)

        # Check all keys for fast-path eligibility BEFORE calling randomize() so
        # fallback to super().__call__ never double-randomizes.
        for key in self.key_iterator(data):
            if key not in data:
                continue
            item = data[key]
            if isinstance(item, torch.Tensor):
                src = item.as_tensor() if isinstance(item, MetaTensor) else item
                if not src.is_floating_point() or src.requires_grad:
                    return super().__call__(data)

        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        adj.randomize(None)
        gamma = float(adj.gamma_value)
        eps = 1e-7
        for key in self.key_iterator(d):
            if key not in d:
                continue
            item = d[key]
            if isinstance(item, torch.Tensor):
                src = item.as_tensor() if isinstance(item, MetaTensor) else item
                x = src.to(torch.float32)
                mn_t, mx_t = torch.aminmax(x)
                mn = float(mn_t)
                span = float(mx_t) - mn
                if span >= eps:
                    u = x.sub(mn).div_(span).clamp_min_(0.0)
                    # Vectorized log/exp is ~5x faster than scalar powf on CPU (<= 1 ULP).
                    if gamma > 0.0:
                        is_zero = u == 0.0
                        out = u.clamp_min_(1e-38).log_().mul_(gamma).exp_()
                        if bool(is_zero.any()):
                            out.masked_fill_(is_zero, 0.0)
                    else:
                        out = u.pow_(gamma)
                    out.mul_(span).add_(mn)
                else:
                    out = x.clone()
                if src.dtype != torch.float32:
                    out = out.to(src.dtype)
                d[key] = (
                    MetaTensor(out, meta=item.meta, applied_operations=item.applied_operations)
                    if isinstance(item, MetaTensor)
                    else out
                )
            else:
                arr = np.ascontiguousarray(item, dtype=np.float32)
                mn = float(arr.min())
                mx = float(arr.max())
                span = mx - mn
                if span >= eps:
                    u_t = torch.from_numpy(arr).sub(mn).div_(span).clamp_min_(0.0)
                    if gamma > 0.0:
                        is_zero = u_t == 0.0
                        out_t = u_t.clamp_min_(1e-38).log_().mul_(gamma).exp_()
                        if bool(is_zero.any()):
                            out_t.masked_fill_(is_zero, 0.0)
                    else:
                        out_t = u_t.pow_(gamma)
                    out_t.mul_(span).add_(mn)
                    out_np = out_t.numpy()
                else:
                    out_np = arr.copy()
                d[key] = out_np
        return d


class RandFlipd(_MonaiRandFlipd):
    """Drop-in ``monai.transforms.RandFlipd`` fusing independent multi-axis flips into one pass."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.1,
        spatial_axis: Sequence[int] | int | None = None,
        allow_missing_keys: bool = False,
        *,
        independent_axes: Sequence[int] | None = None,
    ) -> None:
        super().__init__(
            keys=keys,
            prob=prob,
            spatial_axis=spatial_axis,
            allow_missing_keys=allow_missing_keys,
        )
        self.independent_axes = (
            tuple(int(a) for a in independent_axes) if independent_axes is not None else None
        )

    def __call__(
        self,
        data: Mapping[Hashable, NdarrayOrTensor],
        lazy: bool | None = None,
    ) -> dict[Hashable, NdarrayOrTensor]:
        if self.independent_axes is None or lazy:
            return super().__call__(data, lazy=lazy)

        d = dict(data)
        chosen = [ax for ax in self.independent_axes if self.R.rand() < self.prob]
        self._do_transform = bool(chosen)
        if not chosen:
            return d

        for key in self.key_iterator(d):
            if key not in d:
                continue
            item = d[key]
            spatial_ndim = int(item.ndim) - 1
            if spatial_ndim <= 0:
                raise ValueError(
                    f"Expected channel-first array with >= 1 spatial dim, got {item.ndim}D"
                )
            norm_dims: list[int] = []
            seen_dims: set[int] = set()
            for ax in chosen:
                norm_ax = ax + spatial_ndim if ax < 0 else ax
                if norm_ax < 0 or norm_ax >= spatial_ndim:
                    raise ValueError(
                        f"Flip spatial axis {ax} is out of bounds for {spatial_ndim}D spatial input"
                    )
                dim = norm_ax + 1
                if dim not in seen_dims:
                    seen_dims.add(dim)
                    norm_dims.append(dim)
            if isinstance(item, torch.Tensor):
                if isinstance(item, MetaTensor):
                    flipped = torch.flip(item.as_tensor(), dims=norm_dims)
                    d[key] = MetaTensor(
                        flipped,
                        meta=item.meta,
                        applied_operations=item.applied_operations,
                    )
                else:
                    d[key] = torch.flip(item, dims=norm_dims)
            else:
                d[key] = np.ascontiguousarray(np.flip(np.asarray(item), axis=tuple(norm_dims)))
        return d
