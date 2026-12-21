"""MONAI primitives used by native loaders and whole-volume inference."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np


def is_package_available(package_name: str) -> bool:
    """Only an absent spec signals absence. Let broken finders propagate."""
    return importlib.util.find_spec(package_name) is not None


HAS_MONAI = is_package_available("monai")


def require_monai(feature: str) -> None:
    if not HAS_MONAI:
        raise ImportError(f"{feature} requires MONAI. Install with: pip install monai")


def require_optional_packages(feature: str, packages: Sequence[tuple[str, str]]) -> None:
    missing = [pip for module, pip in packages if not is_package_available(module)]
    if missing:
        raise ImportError(
            f"{feature} requires {', '.join(missing)}. Install with: pip install {' '.join(missing)}"
        )


if HAS_MONAI or TYPE_CHECKING:
    from monai.config import KeysCollection
    from monai.data import CacheDataset, Dataset, MetaTensor
    from monai.data.utils import set_rnd, worker_init_fn
    from monai.transforms import (
        BorderPadd,
        CenterSpatialCropd,
        Compose,
        CopyItemsd,
        Lambdad,
        MapTransform,
        RandomizableTransform,
        RandSpatialCropd,
        Resized,
        SpatialPadd,
        ToTensord,
    )
    from monai.utils import ensure_tuple, ensure_tuple_rep
else:
    if is_package_available("torch"):
        from torch.utils.data import Dataset as _Dataset
    else:
        _Dataset = object

    KeysCollection = str | Sequence[str]

    class _MissingMetaTensor:
        pass

    MetaTensor = _MissingMetaTensor

    def ensure_tuple(vals):
        if (
            isinstance(vals, Iterable)
            and not isinstance(vals, (str, bytes))
            and getattr(vals, "ndim", 1)
        ):
            return tuple(vals)
        return (vals,)

    def ensure_tuple_rep(tup, dim):
        values = ensure_tuple(tup)
        if len(values) == 1 and values[0] is tup:
            return values * dim
        if len(values) != dim:
            raise ValueError(f"Sequence must have length {dim}, got {len(values)}.")
        return values

    def set_rnd(obj, seed, _seen=None):
        if _seen is None:
            _seen = set()
        if id(obj) in _seen:
            return seed
        _seen.add(id(obj))
        if hasattr(obj, "set_random_state"):
            obj.set_random_state(seed=seed % 2**32)
            return seed + 1
        if isinstance(obj, (list, tuple)):
            for child in obj:
                seed = set_rnd(child, seed, _seen)
        else:
            for attr in ("transforms", "transform", "_inner_transform", "dataset"):
                child = getattr(obj, attr, None)
                if child is not None and child is not obj:
                    seed = set_rnd(child, seed, _seen)
        return seed

    def worker_init_fn(worker_id):
        from torch.utils.data import get_worker_info

        info = get_worker_info()
        if info is not None:
            set_rnd(info.dataset, int(info.seed) % 2**32)

    class RandomizableTransform:
        def __init__(self, prob=1.0, do_transform=True):
            self.R = np.random.RandomState()
            self.prob = min(max(prob, 0), 1)
            self._do_transform = do_transform

        def set_random_state(self, seed=None, state=None):
            self.R = state if state is not None else np.random.RandomState(seed)
            return self

        def randomize(self, data=None):
            self._do_transform = self.R.rand() < self.prob

    class Compose(RandomizableTransform):
        def __init__(self, transforms=None):
            super().__init__()
            self.transforms = () if transforms is None else ensure_tuple(transforms)

        def __len__(self):
            return len(self.transforms)

        def __call__(self, data):
            for transform in self.transforms:
                data = transform(data)
            return data

        def set_random_state(self, seed=None, state=None):
            super().set_random_state(seed, state)
            for transform in self.transforms:
                if hasattr(transform, "set_random_state"):
                    transform.set_random_state(seed=self.R.randint(2**32, dtype=np.uint32))
            return self

    class Dataset(_Dataset):
        def __init__(self, data, transform=None):
            self.data = data
            self.transform = transform if isinstance(transform, Compose) else Compose(transform)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            return self.transform(self.data[index])

    class CacheDataset(Dataset):
        def __init__(self, data, transform=None, cache_rate=1.0, num_workers=None):
            super().__init__(data, transform)
            steps = self.transform.transforms
            self._split = next(
                (
                    i
                    for i, step in enumerate(steps)
                    if not isinstance(step, MapTransform) or isinstance(step, RandomizableTransform)
                ),
                len(steps),
            )
            prefix = Compose(steps[: self._split])
            self._cache = [
                prefix(data[i]) for i in range(min(len(data), int(len(data) * cache_rate)))
            ]

        def __getitem__(self, index):
            if index < 0:
                index += len(self)
            if index >= len(self._cache):
                return super().__getitem__(index)
            result = deepcopy(self._cache[index])
            for step in self.transform.transforms[self._split :]:
                result = step(result)
            return result

    class MapTransform:
        def __init__(self, keys, allow_missing_keys=False):
            self.keys = ensure_tuple(keys)
            self.allow_missing_keys = allow_missing_keys

        def key_iterator(self, data, *extra_iterables):
            for index, key in enumerate(self.keys):
                if key in data:
                    yield (
                        (key, *(values[index] for values in extra_iterables))
                        if extra_iterables
                        else key
                    )
                elif not self.allow_missing_keys:
                    raise KeyError(key)

        def __call__(self, data):
            result = dict(data)
            for key in self.key_iterator(data):
                result[key] = self._apply(data[key])
            return result

    def _tensor(value):
        import torch

        if isinstance(value, np.ndarray) and any(s < 0 for s in value.strides):
            value = np.ascontiguousarray(value)
        return torch.as_tensor(value)

    class ToTensord(MapTransform):
        def __init__(self, keys, dtype=None, device=None, allow_missing_keys=False):
            super().__init__(keys, allow_missing_keys)
            self.dtype, self.device = dtype, device

        def _apply(self, value):
            return _tensor(value).to(dtype=self.dtype, device=self.device)

    class Lambdad(MapTransform):
        def __init__(self, keys, func, allow_missing_keys=False):
            super().__init__(keys, allow_missing_keys)
            self._apply = func

    class CopyItemsd(MapTransform):
        def __init__(self, keys, names, allow_missing_keys=False):
            super().__init__(keys, allow_missing_keys)
            self.names = ensure_tuple(names)
            if len(self.names) != len(self.keys):
                raise ValueError("Expected one name per key")

        def __call__(self, data):
            result = dict(data)
            for key, name in zip(self.keys, self.names):
                if key not in data and self.allow_missing_keys:
                    continue
                value = data[key]
                result[name] = value.clone() if hasattr(value, "clone") else deepcopy(value)
            return result

    class SpatialPadd(MapTransform):
        def __init__(
            self, keys, spatial_size, mode="constant", constant_values=0, allow_missing_keys=False
        ):
            super().__init__(keys, allow_missing_keys)
            self.size, self.mode, self.constant = spatial_size, mode, constant_values

        def _widths(self, shape):
            diffs = [
                max(0, n - cur) for n, cur in zip(ensure_tuple_rep(self.size, len(shape)), shape)
            ]
            return [(d // 2, d - d // 2) for d in diffs]

        def __call__(self, data):
            modes = ensure_tuple_rep(self.mode, len(self.keys))
            result = dict(data)
            for key, key_mode in self.key_iterator(data, modes):
                result[key] = self._apply(data[key], key_mode)
            return result

        def _apply(self, value, mode=None):
            pad_mode = self.mode if mode is None else mode
            widths = self._widths(value.shape[1:])
            if not any(left or right for left, right in widths):
                return value
            if isinstance(value, np.ndarray):
                kwargs = {"constant_values": self.constant} if pad_mode == "constant" else {}
                np_mode = {"replicate": "edge", "circular": "wrap"}.get(pad_mode, pad_mode)
                return np.pad(value, [(0, 0), *widths], mode=np_mode, **kwargs)
            from torch.nn.functional import pad

            torch_mode = {"edge": "replicate", "wrap": "circular"}.get(pad_mode, pad_mode)
            return pad(
                value,
                [v for pair in reversed(widths) for v in pair],
                torch_mode,
                self.constant if torch_mode == "constant" else None,
            )

    class BorderPadd(SpatialPadd):
        def __init__(self, keys, spatial_border, **kwargs):
            super().__init__(keys, spatial_border, **kwargs)

        def _widths(self, shape):
            border = ensure_tuple(self.size)
            if len(border) == 2 * len(shape):
                return list(zip(border[::2], border[1::2]))
            return [(b, b) for b in ensure_tuple_rep(self.size, len(shape))]

    class CenterSpatialCropd(MapTransform):
        def __init__(self, keys, roi_size, allow_missing_keys=False):
            super().__init__(keys, allow_missing_keys)
            self.roi_size = roi_size

        def _start(self, cur, roi):
            return max(cur // 2 - roi // 2, 0)

        def __call__(self, data):
            result = dict(data)
            keys = list(self.key_iterator(data))
            if keys:
                shape = data[keys[0]].shape[1:]
                slices = []
                for cur, roi in zip(shape, ensure_tuple_rep(self.roi_size, len(shape))):
                    roi = cur if roi <= 0 else min(roi, cur)
                    start = self._start(cur, roi)
                    slices.append(slice(start, start + roi))
                for key in keys:
                    result[key] = data[key][(slice(None), *slices)]
            return result

    class RandSpatialCropd(RandomizableTransform, CenterSpatialCropd):
        def __init__(
            self, keys, roi_size, random_center=True, random_size=False, allow_missing_keys=False
        ):
            RandomizableTransform.__init__(self)
            CenterSpatialCropd.__init__(self, keys, roi_size, allow_missing_keys)
            if random_size:
                require_monai("random_size=True")
            self.random_center = random_center

        def _start(self, cur, roi):
            if self.random_center:
                return self.R.randint(0, cur - roi + 1)
            return super()._start(cur, roi)

    class Resized(MapTransform):
        def __init__(
            self, keys, spatial_size, mode="area", align_corners=None, allow_missing_keys=False
        ):
            super().__init__(keys, allow_missing_keys)
            self.size, self.mode, self.align_corners = spatial_size, mode, align_corners

        def _apply(self, value):
            from torch.nn.functional import interpolate

            tensor = _tensor(value)
            mode = "trilinear" if tensor.ndim == 4 and self.mode == "bilinear" else self.mode
            out = interpolate(
                tensor[None].float(), size=self.size, mode=mode, align_corners=self.align_corners
            )[0].to(tensor.dtype)
            return out.numpy() if isinstance(value, np.ndarray) else out


__all__ = [
    "HAS_MONAI",
    "is_package_available",
    "require_monai",
    "require_optional_packages",
    "KeysCollection",
    "CacheDataset",
    "Dataset",
    "MetaTensor",
    "set_rnd",
    "worker_init_fn",
    "BorderPadd",
    "CenterSpatialCropd",
    "Compose",
    "CopyItemsd",
    "Lambdad",
    "MapTransform",
    "RandSpatialCropd",
    "RandomizableTransform",
    "Resized",
    "SpatialPadd",
    "ToTensord",
    "ensure_tuple",
    "ensure_tuple_rep",
]
