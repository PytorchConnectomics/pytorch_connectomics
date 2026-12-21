"""
MONAI-native EM artifact simulation transforms for connectomics augmentation.

Each transform is a thin MONAI wrapper that delegates business logic
to pure functions in augment_ops.py.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from monai.config import KeysCollection
from monai.transforms import MapTransform, RandomizableTransform

from . import augment_ops
from .transform_utils import from_numpy as _from_numpy
from .transform_utils import infer_depth_axis as _infer_depth_axis
from .transform_utils import infer_spatial_rank as _infer_spatial_rank
from .transform_utils import sample_count as _sample_count
from .transform_utils import sample_spatial_axis as _sample_spatial_axis
from .transform_utils import spatial_axis_to_array_axis as _spatial_axis_to_array_axis
from .transform_utils import to_numpy as _to_numpy


def _as_range(value: Union[float, Tuple[float, float], List[float]]) -> Tuple[float, float]:
    """Normalize a scalar or 2-tuple/list into a ``(low, high)`` pair for uniform sampling."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"Expected a (low, high) pair, got {value!r}")
        low, high = float(value[0]), float(value[1])
    else:
        low = high = float(value)
    if low > high:
        low, high = high, low
    return low, high


class RandSliceDropd(RandomizableTransform, MapTransform):
    """BANIS-style per-slice dropping along one sampled spatial axis."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.5,
        slice_prob: float = 0.05,
        spatial_axis: Union[int, str, Tuple[int, ...], List[int]] = (0, 1, 2),
        fill_value: float = 0.0,
        preserve_boundaries: bool = False,
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.slice_prob = slice_prob
        self.spatial_axis = spatial_axis
        self.fill_value = fill_value
        self.preserve_boundaries = preserve_boundaries

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.prob <= 0 or self.slice_prob <= 0:
            self._do_transform = False
            return data

        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        chosen_spatial_axis: Optional[int] = None
        selected_indices: Optional[np.ndarray] = None
        for key in self.key_iterator(d):
            if key not in d:
                continue
            arr, was_tensor, device = _to_numpy(d[key])
            spatial_rank = _infer_spatial_rank(arr)
            if spatial_rank != 3:
                continue

            if chosen_spatial_axis is None:
                chosen_spatial_axis = _sample_spatial_axis(self.R, self.spatial_axis, spatial_rank)

            array_axis = _spatial_axis_to_array_axis(arr, chosen_spatial_axis)
            if selected_indices is None:
                depth = arr.shape[array_axis]
                candidates: np.ndarray = np.arange(depth, dtype=np.int64)
                if self.preserve_boundaries and depth > 2:
                    candidates = candidates[1:-1]
                if candidates.size == 0:
                    continue
                selected = self.R.rand(candidates.size) < self.slice_prob
                selected_indices = candidates[selected]

            if selected_indices is None or selected_indices.size == 0:
                continue

            result = augment_ops.fill_sections(
                arr,
                selected_indices,
                fill_value=float(self.fill_value),
                depth_axis=array_axis,
            )
            d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandSliceShiftd(RandomizableTransform, MapTransform):
    """BANIS-style independent per-slice in-plane shifts along one sampled axis."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.5,
        slice_prob: float = 0.05,
        shift_magnitude: int = 10,
        spatial_axis: Union[int, str, Tuple[int, ...], List[int]] = (0, 1, 2),
        wrap: bool = True,
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.slice_prob = slice_prob
        self.shift_magnitude = shift_magnitude
        self.spatial_axis = spatial_axis
        self.wrap = wrap

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.prob <= 0 or self.slice_prob <= 0 or self.shift_magnitude <= 0:
            self._do_transform = False
            return data

        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        chosen_spatial_axis: Optional[int] = None
        selected_indices: Optional[np.ndarray] = None
        selected_shifts: Optional[List[Tuple[int, int]]] = None
        for key in self.key_iterator(d):
            if key not in d:
                continue
            arr, was_tensor, device = _to_numpy(d[key])
            spatial_rank = _infer_spatial_rank(arr)
            if spatial_rank != 3:
                continue

            if chosen_spatial_axis is None:
                chosen_spatial_axis = _sample_spatial_axis(self.R, self.spatial_axis, spatial_rank)

            array_axis = _spatial_axis_to_array_axis(arr, chosen_spatial_axis)
            if selected_indices is None:
                depth = arr.shape[array_axis]
                candidates: np.ndarray = np.arange(depth, dtype=np.int64)
                if candidates.size == 0:
                    continue
                selected = self.R.rand(candidates.size) < self.slice_prob
                selected_indices = candidates[selected]
                selected_shifts = [
                    (
                        int(self.R.randint(-self.shift_magnitude, self.shift_magnitude + 1)),
                        int(self.R.randint(-self.shift_magnitude, self.shift_magnitude + 1)),
                    )
                    for _ in range(selected_indices.size)
                ]

            if selected_indices is None or selected_indices.size == 0 or selected_shifts is None:
                continue

            result = augment_ops.apply_slice_roll_shifts(
                arr,
                slice_axis=array_axis,
                indices=selected_indices,
                shifts=selected_shifts,
                wrap=self.wrap,
            )
            d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandMisAlignmentd(RandomizableTransform, MapTransform):
    """Random misalignment augmentation simulating EM section alignment artifacts."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.1,
        displacement: int = 16,
        rotate_ratio: float = 0.0,
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.displacement = displacement
        self.rotate_ratio = rotate_ratio

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.prob <= 0:
            self._do_transform = False
            return data
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        use_rotation = self.R.rand() < self.rotate_ratio

        for key in self.key_iterator(d):
            if key in d:
                arr, was_tensor, device = _to_numpy(d[key])
                if arr.ndim < 3:
                    continue

                depth_axis = _infer_depth_axis(arr)
                depth = arr.shape[depth_axis]
                if depth <= 2:
                    continue

                split_idx = int(self.R.choice(np.arange(1, depth - 1)))
                mode = "slip" if self.R.rand() < 0.5 else "translation"

                if use_rotation:
                    height = arr.shape[-2]
                    angle_range = augment_ops.compute_misalignment_angle_range(
                        self.displacement, height
                    )
                    rand_angle = (self.R.rand() - 0.5) * 2.0 * angle_range
                    result = augment_ops.apply_misalignment_rotation(
                        arr,
                        self.displacement,
                        rand_angle,
                        split_idx,
                        mode,
                        depth_axis=depth_axis,
                    )
                else:
                    dy0 = int(self.R.randint(-self.displacement, self.displacement + 1))
                    dx0 = int(self.R.randint(-self.displacement, self.displacement + 1))
                    dy1 = int(self.R.randint(-self.displacement, self.displacement + 1))
                    dx1 = int(self.R.randint(-self.displacement, self.displacement + 1))
                    result = augment_ops.apply_misalignment_translation(
                        arr,
                        self.displacement,
                        dy0,
                        dx0,
                        dy1,
                        dx1,
                        split_idx,
                        mode,
                        depth_axis=depth_axis,
                    )
                d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandMissingSectiond(RandomizableTransform, MapTransform):
    """Random missing section augmentation with paper-style fill values."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.1,
        num_sections: Union[int, Tuple[int, int]] = 2,
        full_section_prob: float = 0.5,
        partial_ratio_range: Tuple[float, float] = (0.25, 0.75),
        fill_value_range: Tuple[float, float] = (0.0, 1.0),
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.num_sections = num_sections
        self.full_section_prob = full_section_prob
        self.partial_ratio_range = partial_ratio_range
        self.fill_value_range = fill_value_range

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.prob <= 0:
            self._do_transform = False
            return data
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            if key in d:
                arr, was_tensor, device = _to_numpy(d[key])
                if arr.ndim < 3:
                    continue

                depth_axis = _infer_depth_axis(arr)
                depth = arr.shape[depth_axis]
                if depth <= 3:
                    continue

                num_to_fill = _sample_count(self.R, self.num_sections, depth - 2)
                if num_to_fill == 0:
                    continue

                indices = self.R.choice(np.arange(1, depth - 1), size=num_to_fill, replace=False)
                result = arr
                for idx in indices:
                    fill_value = float(self.R.uniform(*self.fill_value_range))
                    if self.R.rand() < self.full_section_prob:
                        result = augment_ops.fill_sections(
                            result,
                            np.asarray([idx]),
                            fill_value=fill_value,
                            depth_axis=depth_axis,
                        )
                        continue

                    hole_h = max(
                        1,
                        int(arr.shape[-2] * self.R.uniform(*self.partial_ratio_range)),
                    )
                    hole_w = max(
                        1,
                        int(arr.shape[-1] * self.R.uniform(*self.partial_ratio_range)),
                    )
                    y_start = int(self.R.randint(0, max(1, arr.shape[-2] - hole_h + 1)))
                    x_start = int(self.R.randint(0, max(1, arr.shape[-1] - hole_w + 1)))
                    result = augment_ops.fill_region(
                        result,
                        y_start,
                        x_start,
                        hole_h,
                        hole_w,
                        section_axis=depth_axis,
                        section_idx=int(idx),
                        fill_value=fill_value,
                    )
                d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandSliceShiftZd(RandMisAlignmentd):
    """Clearer alias for the legacy z-only misalignment augmentation."""


class RandSliceDropZd(RandMissingSectiond):
    """Clearer alias for the legacy z-only missing-section augmentation."""


class RandLostSectiond(RandomizableTransform, MapTransform):
    """Random lost-section artifact that replaces sections from neighbors."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.1,
        num_sections: Union[int, Tuple[int, int]] = 1,
        mode: str = "random_neighbor",
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        if mode not in {"previous", "next", "random_neighbor", "interpolate"}:
            raise ValueError(
                "Lost-section mode must be one of "
                "'previous', 'next', 'random_neighbor', or 'interpolate'. "
                f"Got {mode!r}."
            )
        self.num_sections = num_sections
        self.mode = mode

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.prob <= 0:
            self._do_transform = False
            return data
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            if key in d:
                arr, was_tensor, device = _to_numpy(d[key])
                if arr.ndim < 3:
                    continue

                depth_axis = _infer_depth_axis(arr)
                depth = arr.shape[depth_axis]
                if depth <= 2:
                    continue

                num_to_replace = _sample_count(self.R, self.num_sections, depth - 2)
                if num_to_replace == 0:
                    continue

                indices = self.R.choice(
                    np.arange(1, depth - 1),
                    size=num_to_replace,
                    replace=False,
                )
                directions = self.R.choice(np.asarray([-1, 1], dtype=np.int64), size=num_to_replace)
                result = augment_ops.replace_lost_sections(
                    arr,
                    indices,
                    mode=self.mode,
                    neighbor_directions=directions,
                    depth_axis=depth_axis,
                )
                d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandMissingPartsd(RandomizableTransform, MapTransform):
    """Random missing parts — creates rectangular holes in sections."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.1,
        hole_range: Tuple[float, float] = (0.1, 0.3),
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.hole_range = hole_range

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.prob <= 0:
            self._do_transform = False
            return data
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            if key in d:
                arr, was_tensor, device = _to_numpy(d[key])
                if arr.ndim < 2:
                    continue

                # Determine section axis
                section_axis: Optional[int] = None
                section_idx: Optional[int] = None
                if arr.ndim == 2:
                    pass
                elif arr.ndim == 3 and arr.shape[0] <= 4:
                    pass  # 2D channel-first
                elif arr.ndim >= 4 and arr.shape[0] <= 4:
                    section_axis = 1
                else:
                    section_axis = 0

                hole_val = float(self.R.uniform(*self.hole_range))
                if self.hole_range[1] <= 1.0:
                    hole_h = max(1, min(arr.shape[-2], int(arr.shape[-2] * hole_val)))
                    hole_w = max(1, min(arr.shape[-1], int(arr.shape[-1] * hole_val)))
                else:
                    hole_px = max(1, int(round(hole_val)))
                    hole_h = min(arr.shape[-2], hole_px)
                    hole_w = min(arr.shape[-1], hole_px)
                y_start = int(self.R.randint(0, max(1, arr.shape[-2] - hole_h + 1)))
                x_start = int(self.R.randint(0, max(1, arr.shape[-1] - hole_w + 1)))

                if section_axis is not None:
                    section_idx = int(self.R.randint(0, arr.shape[section_axis]))

                result = augment_ops.create_missing_hole(
                    arr, y_start, x_start, hole_h, hole_w, section_axis, section_idx
                )
                d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandMotionBlurd(RandomizableTransform, MapTransform):
    """Legacy name for paper-style out-of-focus Gaussian blur augmentation."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.1,
        sections: Union[int, Tuple[int, int]] = 2,
        kernel_size: int = 11,
        sigma_range: Tuple[float, float] = (1.0, 3.0),
        full_section_prob: float = 0.5,
        partial_ratio_range: Tuple[float, float] = (0.25, 0.75),
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.sections = sections
        self.kernel_size = kernel_size
        self.sigma_range = sigma_range
        self.full_section_prob = full_section_prob
        self.partial_ratio_range = partial_ratio_range

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            if key in d:
                arr, was_tensor, device = _to_numpy(d[key])
                if arr.ndim < 3:
                    continue

                depth_axis = _infer_depth_axis(arr)
                depth = arr.shape[depth_axis]
                num_sections = _sample_count(self.R, self.sections, depth)
                if num_sections == 0:
                    continue

                section_indices = self.R.choice(depth, size=num_sections, replace=False)
                result = arr
                for idx in section_indices:
                    sigma = float(self.R.uniform(*self.sigma_range))
                    if self.R.rand() < self.full_section_prob:
                        result = augment_ops.blur_sections(
                            result,
                            np.asarray([idx]),
                            kernel_size=self.kernel_size,
                            sigma=sigma,
                            depth_axis=depth_axis,
                        )
                        continue

                    hole_h = max(
                        1,
                        int(arr.shape[-2] * self.R.uniform(*self.partial_ratio_range)),
                    )
                    hole_w = max(
                        1,
                        int(arr.shape[-1] * self.R.uniform(*self.partial_ratio_range)),
                    )
                    y_start = int(self.R.randint(0, max(1, arr.shape[-2] - hole_h + 1)))
                    x_start = int(self.R.randint(0, max(1, arr.shape[-1] - hole_w + 1)))
                    result = augment_ops.blur_region(
                        result,
                        section_idx=int(idx),
                        y_start=y_start,
                        x_start=x_start,
                        hole_h=hole_h,
                        hole_w=hole_w,
                        kernel_size=self.kernel_size,
                        sigma=sigma,
                        depth_axis=depth_axis,
                    )
                d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandCutNoised(RandomizableTransform, MapTransform):
    """Random cut noise — adds noise to random cuboid regions."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.1,
        length_ratio: Union[float, Tuple[float, float]] = (0.1, 0.4),
        noise_scale: Union[float, Tuple[float, float]] = (0.05, 0.15),
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.length_ratio = _as_range(length_ratio)
        self.noise_scale = _as_range(noise_scale)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        length_ratio = float(self.R.uniform(*self.length_ratio))
        noise_scale = float(self.R.uniform(*self.noise_scale))

        for key in self.key_iterator(d):
            if key in d:
                arr, was_tensor, device = _to_numpy(d[key])
                if arr.ndim < 2 or any(s == 0 for s in arr.shape):
                    continue

                # Build cuboid slices (channel dim + spatial dims)
                spatial_shape = arr.shape[1:]
                slices = [slice(None)]
                noise_shape = [arr.shape[0]]
                for s in spatial_shape:
                    length = max(1, int(length_ratio * s))
                    start = int(self.R.randint(0, max(1, s - length + 1)))
                    slices.append(slice(start, start + length))
                    noise_shape.append(length)

                noise = self.R.uniform(-noise_scale, noise_scale, noise_shape)
                result = augment_ops.apply_cut_noise(arr, slices, noise)
                d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandCutBlurd(RandomizableTransform, MapTransform):
    """Random CutBlur — downsample+upsample cuboid regions for super-resolution learning."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.5,
        length_ratio: Union[float, Tuple[float, float]] = (0.1, 0.4),
        down_ratio_range: Tuple[float, float] = (2.0, 8.0),
        downsample_z: bool = False,
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.length_ratio = _as_range(length_ratio)
        self.down_ratio_range = down_ratio_range
        self.downsample_z = downsample_z

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        # Get random params once from first available key
        random_params = None
        for key in self.key_iterator(d):
            if key in d:
                random_params = self._get_random_params(d[key])
                break

        if random_params is None:
            return d

        for key in self.key_iterator(d):
            if key in d:
                arr, was_tensor, device = _to_numpy(d[key])
                zl, zh, yl, yh, xl, xh, down_ratio = random_params
                result = augment_ops.apply_cutblur(
                    arr, zl, zh, yl, yh, xl, xh, down_ratio, self.downsample_z
                )
                d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob

    def _get_random_params(self, img: Union[np.ndarray, torch.Tensor]) -> Tuple:
        shape = img.shape
        length_ratio = float(self.R.uniform(*self.length_ratio))

        if len(shape) == 4:
            # Channel-first 3D volume: (C, D, H, W)
            z_len, y_len, x_len = shape[1], shape[2], shape[3]
            zl, zh = self._random_region(z_len, length_ratio) if z_len > 1 else (0, z_len)
        elif len(shape) == 3:
            # 3D volume without channel dim: (D, H, W)
            z_len, y_len, x_len = shape[0], shape[1], shape[2]
            zl, zh = self._random_region(z_len, length_ratio) if z_len > 1 else (0, z_len)
        elif len(shape) == 2:
            # 2D image: (H, W)
            zl, zh = None, None
            y_len, x_len = shape[0], shape[1]
        else:
            raise ValueError(f"RandCutBlurd expects 2D, 3D, or 4D array, got shape {shape}")

        yl, yh = self._random_region(y_len, length_ratio)
        xl, xh = self._random_region(x_len, length_ratio)
        down_ratio = self.R.uniform(*self.down_ratio_range)
        return zl, zh, yl, yh, xl, xh, down_ratio

    def _random_region(self, vol_len: int, length_ratio: float) -> Tuple[int, int]:
        cuboid_len = max(1, int(length_ratio * vol_len))
        low = int(self.R.randint(0, max(1, vol_len - cuboid_len + 1)))
        return low, low + cuboid_len


class RandStriped(RandomizableTransform, MapTransform):
    """Random stripe augmentation simulating EM curtaining/scan line artifacts."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.3,
        num_stripes_range: Tuple[int, int] = (2, 10),
        thickness_range: Tuple[int, int] = (1, 5),
        intensity_range: Tuple[float, float] = (-0.2, 0.2),
        angle_range: Optional[Tuple[float, float]] = None,
        orientation: str = "random",
        mode: str = "add",
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.num_stripes_range = num_stripes_range
        self.thickness_range = thickness_range
        self.intensity_range = intensity_range
        self.angle_range = angle_range

        if orientation not in ["horizontal", "vertical", "random"]:
            raise ValueError(
                f"Invalid orientation '{orientation}'. Must be 'horizontal', "
                f"'vertical', or 'random'"
            )
        self.orientation = orientation

        if mode not in ["add", "replace", "multiply"]:
            raise ValueError(f"Invalid mode '{mode}'. Must be 'add', 'replace', or 'multiply'")
        self.mode = mode

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            if key in d:
                arr, was_tensor, device = _to_numpy(d[key])
                if arr.ndim < 2:
                    continue

                # Determine angle
                if self.angle_range is not None:
                    angle = float(self.R.uniform(*self.angle_range))
                elif self.orientation == "random":
                    angle = 0.0 if self.R.rand() > 0.5 else 90.0
                elif self.orientation == "horizontal":
                    angle = 0.0
                else:
                    angle = 90.0

                # Number of stripes
                if self.num_stripes_range[0] == self.num_stripes_range[1]:
                    num_stripes = self.num_stripes_range[0]
                else:
                    num_stripes = int(
                        self.R.randint(self.num_stripes_range[0], self.num_stripes_range[1] + 1)
                    )

                # Generate stripe parameters
                # We need coord range for positioning — compute from a representative slice
                h, w = arr.shape[-2:]
                angle_rad = np.deg2rad(angle)
                y_coords, x_coords = np.ogrid[:h, :w]
                rotated_coords = x_coords * np.sin(angle_rad) - y_coords * np.cos(angle_rad)
                coord_min = float(rotated_coords.min())
                coord_max = float(rotated_coords.max())

                stripe_params = []
                for _ in range(num_stripes):
                    center = float(self.R.uniform(coord_min, coord_max))
                    if self.thickness_range[0] == self.thickness_range[1]:
                        thickness = self.thickness_range[0]
                    else:
                        thickness = int(
                            self.R.randint(self.thickness_range[0], self.thickness_range[1] + 1)
                        )
                    intensity = float(self.R.uniform(*self.intensity_range))
                    stripe_params.append((center, thickness, intensity))

                result = augment_ops.apply_stripes(arr, stripe_params, angle, self.mode)
                d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


__all__ = [
    "RandSliceDropd",
    "RandSliceShiftd",
    "RandMisAlignmentd",
    "RandMissingSectiond",
    "RandSliceShiftZd",
    "RandSliceDropZd",
    "RandLostSectiond",
    "RandMissingPartsd",
    "RandMotionBlurd",
    "RandCutNoised",
    "RandCutBlurd",
    "RandStriped",
]
