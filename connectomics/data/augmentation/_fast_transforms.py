"""Paired spatial and intensity transforms on channel-first arrays."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from connectomics.augment.geometry import _build_affine_matrix_3d
from connectomics.utils.transforms import (
    Compose,
    MapTransform,
    RandomizableTransform,
    _tensor,
    ensure_tuple,
    ensure_tuple_rep,
)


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


def sample_grid(value, grid, mode, padding):
    """Interpolate images and gather integer labels without rounding instance IDs."""
    src = _tensor(value)
    grid = grid.to(src.device)
    if mode == "nearest" and not src.is_floating_point():
        index = torch.zeros(grid.shape[1:-1], dtype=torch.long, device=grid.device)
        invalid = None
        for axis, size in enumerate(src.shape[1:]):
            # Reflect in voxel space before rounding. Normalized coordinates
            # can land on the other side of half-integers at odd widths.
            voxel = ((grid[0, ..., -1 - axis] + 1) * size - 1).mul_(0.5)
            if padding == "reflection":
                dist = (voxel + 0.5).abs_().remainder_(2 * size)
                voxel = torch.minimum(dist, 2 * size - dist).sub_(0.5)
            coord = voxel.round_().long()
            if padding == "zeros":
                outside = (coord < 0) | (coord >= size)
                invalid = outside if invalid is None else invalid | outside
            index.mul_(size).add_(coord.clamp_(0, size - 1))
        # Unsigned PyTorch kernels have limited indexing support. Reinterpret the bits.
        signed = getattr(torch, f"int{src.element_size() * 8}")
        out = src.contiguous().view(signed).flatten(1).index_select(1, index.flatten())
        out = out.reshape(src.shape[0], *index.shape)
        if invalid is not None:
            out.masked_fill_(invalid, 0)
        out = out.view(src.dtype)
    else:
        out = F.grid_sample(
            src[None].float(), grid, mode=mode, padding_mode=padding, align_corners=False
        )[0]
        if src.is_floating_point():
            out = out.to(src.dtype)
    return out.numpy() if isinstance(value, np.ndarray) else out


class OneOf(Compose):
    def __call__(self, data):
        return self.transforms[self.R.randint(len(self.transforms))](data)


class _RandomMap(MapTransform, RandomizableTransform):
    def __init__(self, keys, prob, allow_missing_keys=False):
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)

    def __call__(self, data):
        self.randomize()
        if not self._do_transform:
            return data
        result = dict(data)
        for key in self.key_iterator(data):
            out = self._apply(_tensor(data[key]))
            result[key] = out.numpy() if isinstance(data[key], np.ndarray) else out
        return result


class RandAffined(_RandomMap):
    def __init__(
        self,
        keys,
        prob=0.1,
        rotate_range=(),
        scale_range=(),
        shear_range=(),
        mode="bilinear",
        padding_mode="reflection",
        allow_missing_keys=False,
    ):
        super().__init__(keys, prob, allow_missing_keys)
        self.rotate_range, self.scale_range, self.shear_range = (
            rotate_range,
            scale_range,
            shear_range,
        )
        self.mode = ensure_tuple_rep(mode, len(self.keys))
        self.padding_mode = ensure_tuple_rep(padding_mode, len(self.keys))

    def _grid(self, shape):
        def draw(bounds):
            return [self.R.uniform(-v, v) for v in bounds]

        rot = draw(self.rotate_range)
        scale = [1 + v for v in draw(self.scale_range)]
        shear = draw(self.shear_range)
        if len(shape) == 2:
            rot = rot[:1]
            scale = [1, *scale]
            yx, xy = (shear + [0, 0])[:2]
            shear = [0, 0, 0, yx, 0, xy]
        elif len(shape) != 3:
            raise ValueError(f"Expected channel-first 2D or 3D patches, got {shape}")
        matrix = _build_affine_matrix_3d(
            tuple((rot + [0] * 3)[:3]), tuple((scale + [1] * 3)[:3]), shear
        )
        n = len(shape)
        # Convert the centered voxel transform (ZYX) to normalized grid coordinates (XYZ).
        size = torch.tensor(shape)
        linear = torch.from_numpy(matrix[-n:, -n:]) * size[None, :] / size[:, None]
        theta = F.pad(linear.flip((0, 1)), (0, 1))
        return F.affine_grid(theta[None], (1, 1, *shape), align_corners=False)

    def __call__(self, data):
        self.randomize()
        if not self._do_transform:
            return data
        result = dict(data)
        grid = None
        for key, mode, padding in self.key_iterator(data, self.mode, self.padding_mode):
            shape = data[key].shape[1:]
            if grid is None:
                grid = self._grid(shape)
            elif tuple(shape) != grid.shape[1:-1]:
                raise ValueError("Affine transform requires matching spatial shapes")
            result[key] = sample_grid(data[key], grid, mode, padding)
        return result


class RandFlipd(_RandomMap):
    def __init__(self, keys, prob=0.5, spatial_axis=None, independent_axes=None):
        super().__init__(keys, prob)
        self.spatial_axis, self.independent_axes = spatial_axis, independent_axes

    def randomize(self, data=None):
        if self.independent_axes is None:
            super().randomize()
            self.axes = self.spatial_axis
        else:
            self.axes = tuple(i for i in self.independent_axes if self.R.rand() < self.prob)
            self._do_transform = bool(self.axes)

    def _apply(self, x):
        axes = range(x.ndim - 1) if self.axes is None else ensure_tuple(self.axes)
        return torch.flip(x, [i + 1 if i >= 0 else i for i in axes])


class RandRotate90d(_RandomMap):
    def __init__(self, keys, prob=0.5, spatial_axes=(0, 1)):
        super().__init__(keys, prob)
        self.spatial_axes = spatial_axes

    def randomize(self, data=None):
        super().randomize()
        self.k = self.R.randint(1, 4)

    def _apply(self, x):
        return torch.rot90(x, self.k, [i + 1 if i >= 0 else i for i in self.spatial_axes])


class RandShiftIntensityd(_RandomMap):
    def __init__(self, keys, offsets, prob=0.1):
        super().__init__(keys, prob)
        self.offsets = (-offsets, offsets) if np.isscalar(offsets) else offsets

    def _apply(self, x):
        return x + self.R.uniform(*self.offsets)


class RandGaussianNoised(_RandomMap):
    def __init__(self, keys, prob=0.1, mean=0.0, std=0.1, sample_std=True):
        super().__init__(keys, prob)
        self.mean, self.std, self.sample_std = mean, std, sample_std

    def _apply(self, x):
        std = self.R.uniform(0, self.std) if self.sample_std else self.std
        gen = torch.Generator(device=x.device).manual_seed(int(self.R.randint(2**31)))
        return x + torch.randn(x.shape, generator=gen, device=x.device).mul_(std).add_(self.mean)


class RandAdjustContrastd(_RandomMap):
    def __init__(self, keys, prob=0.1, gamma=(0.5, 4.5)):
        super().__init__(keys, prob)
        self.gamma = gamma

    def _apply(self, x):
        x = x.float()
        lo, hi = torch.aminmax(x)
        span = hi - lo
        return ((x - lo) / (span + 1e-7)).pow_(self.R.uniform(*self.gamma)).mul_(span).add_(lo)
