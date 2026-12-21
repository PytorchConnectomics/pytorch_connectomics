"""
Lazy zarr-backed volume dataset for random patch sampling.

Keeps zarr array handles open and reads only requested crops per sample,
avoiding full-volume preload into RAM.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np

from connectomics.utils.monai_compat import Compose

from .base import PatchDataset
from .split import pad_volume_to_size, parse_volume_crop, slices_to_bounds

logger = logging.getLogger(__name__)


def _require_zarr():
    try:
        import zarr  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "Lazy zarr dataset requires `zarr`. Install with: pip install zarr"
        ) from exc
    return zarr


def _is_channel_last_4d(shape: Tuple[int, ...]) -> bool:
    """Heuristic for 4D arrays: treat trailing small dim as channel."""
    return shape[-1] <= 8 and shape[0] > 8 and shape[1] > 8 and shape[2] > 8


class LazyZarrVolumeDataset(PatchDataset):
    """
    Lazy zarr dataset that samples random crops directly from zarr stores.

    Notes:
    - Input image arrays may be 3D or 4D (channel-last or channel-first).
    - Label/mask arrays are expected to be 3D (or 4D with singleton channel).
    - Output is channel-first: image/label/mask shapes are [C, D, H, W].
    """

    def __init__(
        self,
        image_paths: List[str],
        label_paths: Optional[Sequence[Optional[str]]] = None,
        label_aux_paths: Optional[Sequence[Optional[str]]] = None,
        mask_paths: Optional[Sequence[Optional[str]]] = None,
        patch_size: Tuple[int, int, int] = (112, 112, 112),
        iter_num: int = 500,
        transforms: Optional[Compose] = None,
        mode: str = "train",
        max_attempts: int = 10,
        foreground_threshold: float = 0.0,
        transpose_axes: Optional[Sequence[int]] = None,
        read_stride: Union[int, Sequence[int]] = 1,
        split_slices: Optional[Sequence[slice]] = None,
        split_pad: bool = False,
        split_pad_mode: str = "reflect",
        label_pad_value: Optional[int] = None,
        volume_crop: Optional[Sequence[int]] = None,
    ):
        super().__init__(
            patch_size=patch_size,
            iter_num=iter_num if iter_num > 0 else len(image_paths),
            transforms=transforms,
            mode=mode,
            max_attempts=max_attempts,
            foreground_threshold=foreground_threshold,
        )

        self.image_paths = image_paths
        self.label_paths: List[Optional[str]] = (
            list(label_paths) if label_paths else [None] * len(image_paths)
        )
        self.label_aux_paths: List[Optional[str]] = (
            list(label_aux_paths) if label_aux_paths else [None] * len(image_paths)
        )
        self.mask_paths: List[Optional[str]] = (
            list(mask_paths) if mask_paths else [None] * len(image_paths)
        )
        self.transpose_axes = self._normalize_transpose_axes(transpose_axes)
        self.inverse_transpose_axes = self._invert_transpose_axes(self.transpose_axes)
        self.read_stride = self._normalize_read_stride(read_stride, len(self.patch_size))
        self.split_slices = tuple(split_slices) if split_slices is not None else None
        raw_crop = parse_volume_crop(volume_crop)
        self.has_volume_crop = raw_crop is not None
        if raw_crop is not None and self.split_slices is not None:
            raise ValueError("Cannot combine volume_crop with split_slices")
        self.split_pad = bool(split_pad)
        self.split_pad_mode = str(split_pad_mode)
        self.label_pad_value = label_pad_value
        if self.transpose_axes and any(s != 1 for s in self.read_stride):
            raise ValueError("read_stride cannot be combined with transpose_axes")
        # Stored-voxel extent of one patch: (patch - 1) * stride + 1.
        self.read_extent = tuple(
            (int(p) - 1) * s + 1 for p, s in zip(self.patch_size, self.read_stride)
        )

        self.images = []
        self.labels = []
        self.label_auxs = []
        self.masks = []
        self.image_channel_last = []
        self.volume_bounds: List[Tuple[Tuple[int, int], ...]] = []

        logger.info("Opening %d zarr volumes (lazy, no preload)...", len(image_paths))
        for i, (img_path, lbl_path, aux_path, mask_path) in enumerate(
            zip(self.image_paths, self.label_paths, self.label_aux_paths, self.mask_paths)
        ):
            img_arr = self._open_array(img_path)
            lbl_arr = self._open_array(lbl_path) if lbl_path else None
            aux_arr = self._open_array(aux_path) if aux_path else None
            mask_arr = self._open_array(mask_path) if mask_path else None

            img_channel_last = False
            if img_arr.ndim == 4:
                img_channel_last = _is_channel_last_4d(tuple(img_arr.shape))
                spatial_raw = tuple(img_arr.shape[:3] if img_channel_last else img_arr.shape[1:])
            elif img_arr.ndim == 3:
                spatial_raw = tuple(img_arr.shape)
            else:
                raise ValueError(f"Unsupported image ndim={img_arr.ndim} for {img_path}")

            spatial = self._transpose_shape(spatial_raw)

            if lbl_arr is not None:
                lbl_raw = self._get_label_spatial_shape(lbl_arr)
                if lbl_raw != spatial_raw:
                    raise ValueError(f"Image/label spatial mismatch: {spatial_raw} vs {lbl_raw}")
            if aux_arr is not None:
                aux_raw = self._get_label_spatial_shape(aux_arr)
                if aux_raw != spatial_raw:
                    raise ValueError(
                        f"Image/label_aux spatial mismatch: {spatial_raw} vs {aux_raw}"
                    )
            if mask_arr is not None:
                mask_raw = self._get_label_spatial_shape(mask_arr)
                if mask_raw != spatial_raw:
                    raise ValueError(f"Image/mask spatial mismatch: {spatial_raw} vs {mask_raw}")

            if raw_crop is not None:
                # Crop uses the on-disk axes, whereas sampling and splits use logical axes.
                raw_slices = tuple(slice(start, stop) for start, stop in raw_crop)
                raw_bounds = slices_to_bounds(raw_slices, spatial_raw)
                bounds = tuple(raw_bounds[ax] for ax in (self.transpose_axes or range(3)))
            elif self.split_slices is not None:
                bounds = slices_to_bounds(self.split_slices, spatial)
            else:
                bounds = tuple((0, int(dim)) for dim in spatial)
            eff_spatial = tuple(stop - start for start, stop in bounds)

            if raw_crop is not None and any(
                size < need for size, need in zip(eff_spatial, self.read_extent)
            ):
                raise ValueError(
                    f"volume_crop on {img_path} gives {eff_spatial} after transpose, "
                    f"too small for the full read extent {self.read_extent}"
                )

            self.images.append(img_arr)
            self.labels.append(lbl_arr)
            self.label_auxs.append(aux_arr)
            self.masks.append(mask_arr)
            self.image_channel_last.append(img_channel_last)
            self.volume_bounds.append(bounds)
            self.volume_sizes.append(eff_spatial)

            logger.info(
                "    Volume %s/%s: image=%s, spatial=%s->%s (active=%s)",
                i + 1,
                len(image_paths),
                img_arr.shape,
                spatial_raw,
                spatial,
                eff_spatial,
            )

    # -- Strided reads --

    @staticmethod
    def _normalize_read_stride(read_stride, ndim: int) -> Tuple[int, ...]:
        if isinstance(read_stride, (list, tuple)):
            stride = tuple(int(s) for s in read_stride)
        else:
            stride = (int(read_stride),) * ndim
        if len(stride) != ndim or any(s < 1 for s in stride):
            raise ValueError(f"read_stride must be {ndim} positive ints, got {read_stride}")
        return stride

    def _get_random_crop_position(self, vol_idx: int, rng: Any = random) -> Tuple[int, ...]:
        if all(s == 1 for s in self.read_stride):
            return super()._get_random_crop_position(vol_idx, rng=rng)
        from .crop_sampling import random_crop_position

        return random_crop_position(self.volume_sizes[vol_idx], self.read_extent, rng=rng)

    def _get_center_crop_position(self, vol_idx: int) -> Tuple[int, ...]:
        if all(s == 1 for s in self.read_stride):
            return super()._get_center_crop_position(vol_idx)
        from .crop_sampling import center_crop_position

        return center_crop_position(self.volume_sizes[vol_idx], self.read_extent)

    # -- PatchDataset abstract methods --

    def _stride(self, crop: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Keep every read_stride-th voxel of a channel-first [C, D, H, W] crop."""
        if crop is None or all(s == 1 for s in self.read_stride):
            return crop
        slices = (slice(None), *(slice(None, None, s) for s in self.read_stride))
        return np.ascontiguousarray(crop[slices])

    def _crop_volumes(self, vol_idx: int, pos: Tuple[int, ...]) -> Dict[str, Any]:
        out = self._crop_volumes_unstrided(vol_idx, pos)
        return {key: self._stride(value) for key, value in out.items()}

    def _crop_volumes_unstrided(self, vol_idx: int, pos: Tuple[int, ...]) -> Dict[str, Any]:
        image_crop = self._crop_image(vol_idx, pos)
        label_crop = (
            self._crop_label_like(
                vol_idx, self.labels[vol_idx], pos, pad_value=self.label_pad_value
            )
            if self.labels[vol_idx] is not None
            else None
        )
        label_aux_crop = (
            self._crop_label_like(vol_idx, self.label_auxs[vol_idx], pos)
            if self.label_auxs[vol_idx] is not None
            else None
        )
        mask_crop = (
            self._crop_label_like(vol_idx, self.masks[vol_idx], pos)
            if self.masks[vol_idx] is not None
            else None
        )
        return {
            "image": image_crop,
            "label": label_crop,
            "label_aux": label_aux_crop,
            "mask": mask_crop,
        }

    def _has_labels(self, vol_idx: int) -> bool:
        return self.labels[vol_idx] is not None

    # -- Zarr I/O helpers --

    def _open_array(self, path: Optional[str]):
        if path is None:
            return None
        if ".zarr" not in str(path):
            # Non-zarr files (e.g. precomputed skeleton .h5): load eagerly.
            from ..io.io import read_volume

            return read_volume(str(path))
        zarr = _require_zarr()
        return zarr.open(str(path), mode="r")

    @staticmethod
    def _get_label_spatial_shape(arr) -> Tuple[int, int, int]:
        if arr.ndim == 3:
            return tuple(arr.shape)
        if arr.ndim == 4 and arr.shape[-1] == 1:
            return tuple(arr.shape[:3])
        if arr.ndim == 4 and arr.shape[0] == 1:
            return tuple(arr.shape[1:])
        raise ValueError(f"Unsupported label/mask shape: {arr.shape}")

    # -- Transpose helpers --

    @staticmethod
    def _normalize_transpose_axes(transpose_axes: Optional[Sequence[int]]) -> List[int]:
        if transpose_axes is None:
            return []
        axes = [int(a) for a in transpose_axes]
        if not axes:
            return []
        if len(axes) != 3 or sorted(axes) != [0, 1, 2]:
            raise ValueError(
                f"transpose_axes must be a permutation of [0,1,2], got {transpose_axes}"
            )
        return axes

    @staticmethod
    def _invert_transpose_axes(transpose_axes: List[int]) -> List[int]:
        if not transpose_axes:
            return []
        inverse = [0, 0, 0]
        for out_axis, in_axis in enumerate(transpose_axes):
            inverse[in_axis] = out_axis
        return inverse

    def _transpose_shape(self, shape: Tuple[int, ...]) -> Tuple[int, ...]:
        if not self.transpose_axes:
            return shape
        return tuple(shape[i] for i in self.transpose_axes)

    def _transpose_spatial_array(self, arr: np.ndarray) -> np.ndarray:
        if not self.transpose_axes:
            return arr
        return np.transpose(arr, self.transpose_axes)

    def _logical_to_raw_slices(
        self, vol_idx: int, pos: Tuple[int, ...]
    ) -> Tuple[slice, slice, slice]:
        bounds = self.volume_bounds[vol_idx]
        logical_slices: List[slice] = []
        for ax in range(3):
            b_start, b_end = bounds[ax]
            if self.has_volume_crop and not 0 <= pos[ax] <= b_end - b_start - self.read_extent[ax]:
                raise ValueError(f"Patch at {pos} exceeds volume_crop on axis {ax}")
            req_start = b_start + pos[ax]
            req_end = min(b_end, req_start + self.read_extent[ax])
            logical_slices.append(slice(req_start, req_end))

        if not self.transpose_axes:
            # Contiguous read of read_extent (clamped to volume_bounds); _stride() subsamples it.
            return logical_slices[0], logical_slices[1], logical_slices[2]
        raw_slices = [
            logical_slices[self.inverse_transpose_axes[raw_axis]] for raw_axis in range(3)
        ]
        return raw_slices[0], raw_slices[1], raw_slices[2]

    def _pad_crop_if_needed(
        self, crop: np.ndarray, *, pad_value: Optional[int] = None
    ) -> np.ndarray:
        if tuple(crop.shape[1:]) == self.read_extent:
            return crop
        if pad_value is not None:
            arr = crop
            if pad_value < 0:
                if arr.dtype == np.bool_:
                    arr = arr.astype(np.int32, copy=False)
                elif np.issubdtype(arr.dtype, np.unsignedinteger):
                    if arr.dtype.itemsize >= 4:
                        if (
                            arr.dtype == np.uint64
                            and arr.size > 0
                            and int(arr.max()) > np.iinfo(np.int64).max
                        ):
                            raise OverflowError(
                                "uint64 label exceeds int64 range for signed -1 padding."
                            )
                        arr = arr.astype(np.int64, copy=False)
                    else:
                        arr = arr.astype(np.int32, copy=False)
            return cast(
                np.ndarray,
                pad_volume_to_size(
                    arr,
                    target_size=self.read_extent,
                    mode="constant",
                    constant_value=pad_value,
                ),
            )
        pad_mode = self.split_pad_mode if self.split_pad else "constant"
        return cast(
            np.ndarray, pad_volume_to_size(crop, target_size=self.read_extent, mode=pad_mode)
        )

    # -- Crop methods --

    def _crop_image(self, vol_idx: int, pos: Tuple[int, ...]) -> np.ndarray:
        s0, s1, s2 = self._logical_to_raw_slices(vol_idx, pos)
        img_arr = self.images[vol_idx]

        if img_arr.ndim == 3:
            crop = np.asarray(img_arr[s0, s1, s2])
            crop = self._transpose_spatial_array(crop)
            return self._pad_crop_if_needed(crop[None, ...])

        if self.image_channel_last[vol_idx]:
            crop = np.asarray(img_arr[s0, s1, s2, :])
            if self.transpose_axes:
                crop = np.transpose(crop, [*self.transpose_axes, 3])
            return self._pad_crop_if_needed(np.moveaxis(crop, -1, 0))

        crop = np.asarray(img_arr[:, s0, s1, s2])
        if self.transpose_axes:
            spatial_transpose = [a + 1 for a in self.transpose_axes]
            crop = np.transpose(crop, [0, *spatial_transpose])
        return self._pad_crop_if_needed(crop)

    def _crop_label_like(
        self,
        vol_idx: int,
        arr,
        pos: Tuple[int, ...],
        *,
        pad_value: Optional[int] = None,
    ) -> np.ndarray:
        s0, s1, s2 = self._logical_to_raw_slices(vol_idx, pos)

        if arr.ndim == 3:
            crop = np.asarray(arr[s0, s1, s2])
            crop = self._transpose_spatial_array(crop)
            return self._pad_crop_if_needed(crop[None, ...], pad_value=pad_value)

        if arr.ndim == 4 and arr.shape[-1] == 1:
            crop = np.asarray(arr[s0, s1, s2, 0])
            crop = self._transpose_spatial_array(crop)
            return self._pad_crop_if_needed(crop[None, ...], pad_value=pad_value)

        if arr.ndim == 4 and arr.shape[0] == 1:
            crop = np.asarray(arr[:, s0, s1, s2])
            if self.transpose_axes:
                spatial_transpose = [a + 1 for a in self.transpose_axes]
                crop = np.transpose(crop, [0, *spatial_transpose])
            return self._pad_crop_if_needed(crop, pad_value=pad_value)

        raise ValueError(f"Unsupported label/mask shape: {arr.shape}")


__all__ = ["LazyZarrVolumeDataset"]
