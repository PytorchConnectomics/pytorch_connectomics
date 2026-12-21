"""Lazy volume readers: random-access crops with test-time transforms applied on read."""

from __future__ import annotations

import itertools
import json
import logging
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, cast

import numpy as np
import torch
import torch.nn.functional as F

from ..data.augmentation.augment_ops import check_normalize_clipping, smart_normalize
from ..data.io.io import _detect_format, _get_tiff_volume_shape, _tiff_series_are_stackable
from ..data.normalization.codec import ALIGNED_NORMALIZE_LEVELS, decode_model_input
from ..data.processing.misc import get_padsize

logger = logging.getLogger(__name__)

# Decompressed storage chunks kept per open h5/zarr volume, so overlapping
# sliding windows decompress each chunk once instead of once per window.
_CHUNK_CACHE_BYTES = 1 << 30


class _ChunkCache:
    """Byte-bounded LRU of whole storage chunks of one h5/zarr array."""

    def __init__(self, dataset, max_bytes: int):
        self._dataset = dataset
        self._shape = tuple(int(v) for v in dataset.shape)
        self._chunks = tuple(int(v) for v in dataset.chunks)
        self._max_bytes = int(max_bytes)
        self._blocks: OrderedDict[tuple[int, ...], np.ndarray] = OrderedDict()
        self.nbytes = 0

    def _block(self, index: tuple[int, ...]) -> np.ndarray:
        block = self._blocks.get(index)
        if block is not None:
            self._blocks.move_to_end(index)
            return block
        block = np.asarray(
            self._dataset[
                tuple(
                    slice(i * chunk, min((i + 1) * chunk, size))
                    for i, chunk, size in zip(index, self._chunks, self._shape)
                )
            ]
        )
        self._blocks[index] = block
        self.nbytes += block.nbytes
        while self.nbytes > self._max_bytes and len(self._blocks) > 1:
            _evicted_index, evicted = self._blocks.popitem(last=False)
            self.nbytes -= evicted.nbytes
        return block

    def read(self, index: tuple[slice, ...]) -> Optional[np.ndarray]:
        """Return ``dataset[index]`` assembled from cached chunks.

        Returns None for a read too large to profit from the cache (a whole
        volume), which the caller reads directly.
        """
        bounds = [s.indices(size)[:2] for s, size in zip(index, self._shape)]
        shape = tuple(max(0, stop - start) for start, stop in bounds)
        dtype = self._dataset.dtype
        if int(np.prod(shape)) * dtype.itemsize > self._max_bytes // 4:
            return None
        out = np.empty(shape, dtype=dtype)
        if out.size == 0:
            return out
        block_ranges = [
            range(start // chunk, (stop - 1) // chunk + 1)
            for (start, stop), chunk in zip(bounds, self._chunks)
        ]
        for block_index in itertools.product(*block_ranges):
            block = self._block(block_index)
            source = []
            target = []
            for (start, stop), chunk, i in zip(bounds, self._chunks, block_index):
                lo = max(start, i * chunk)
                hi = min(stop, (i + 1) * chunk)
                source.append(slice(lo - i * chunk, hi - i * chunk))
                target.append(slice(lo - start, hi - start))
            out[tuple(target)] = block[tuple(source)]
        return out


def _take_axis(array: np.ndarray, indices: np.ndarray, axis: int) -> np.ndarray:
    """``np.take`` along one axis, without the copy when it selects the whole axis in order."""
    if np.array_equal(indices, np.arange(array.shape[axis])):
        return array
    return np.take(array, indices, axis=axis)


def _coerce_tile_size(value) -> tuple[int, int]:
    if isinstance(value, int):
        return int(value), int(value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"Tile metadata requires tile_size as int or [height, width], got {value!r}.")


def _normalize_tile_patterns(patterns: Sequence[str], base_dir: Path) -> list[str]:
    normalized = []
    for pattern in patterns:
        path = Path(str(pattern))
        if not path.is_absolute():
            path = base_dir / path
        normalized.append(str(path))
    return normalized


def _load_tile_metadata_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"Tile metadata must be a JSON object, got {type(metadata).__name__}.")

    image_patterns = metadata.get("image", metadata.get("images"))
    if not image_patterns:
        raise ValueError(f"Tile metadata {path} must contain an 'image' or 'images' list.")
    if not isinstance(image_patterns, list):
        raise ValueError(f"Tile metadata {path} image patterns must be a list.")

    metadata = dict(metadata)
    metadata["image"] = _normalize_tile_patterns(image_patterns, path.parent)
    if "depth" not in metadata:
        metadata["depth"] = len(metadata["image"])
    for key in ("height", "width", "tile_size"):
        if key not in metadata:
            raise ValueError(f"Tile metadata {path} is missing required key '{key}'.")
    metadata.setdefault("dtype", "uint8")
    metadata.setdefault("tile_st", [0, 0])
    metadata.setdefault("tile_ratio", 1.0)
    return metadata


def _infer_tile_metadata_from_directory(path: Path) -> dict:
    section_dirs = sorted(
        (p for p in path.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda item: int(item.name),
    )
    if not section_dirs:
        raise ValueError(
            f"Cannot infer tile metadata from {path}: expected numeric section directories."
        )

    first_section = section_dirs[0]
    tile_files = sorted(first_section.glob("*_*.png"))
    if not tile_files:
        raise ValueError(
            f"Cannot infer tile metadata from {path}: no '<row>_<column>.png' tiles found "
            f"in {first_section}."
        )

    rows: list[int] = []
    cols: list[int] = []
    for tile_file in tile_files:
        stem = tile_file.stem
        try:
            row_text, col_text = stem.split("_", 1)
            rows.append(int(row_text))
            cols.append(int(col_text))
        except ValueError:
            continue
    if not rows or not cols:
        raise ValueError(f"Cannot infer tile grid from {first_section}.")

    from imageio.v2 import imread

    sample = np.asarray(imread(tile_files[0]))
    if sample.ndim < 2:
        raise ValueError(f"Tile image {tile_files[0]} must be at least 2D, got {sample.shape}.")
    tile_h, tile_w = int(sample.shape[0]), int(sample.shape[1])
    row_min, row_max = min(rows), max(rows)
    col_min, col_max = min(cols), max(cols)

    return {
        "image": [str(section_dir / "{row}_{column}.png") for section_dir in section_dirs],
        "depth": len(section_dirs),
        "height": (row_max - row_min + 1) * tile_h,
        "width": (col_max - col_min + 1) * tile_w,
        "tile_size": [tile_h, tile_w],
        "dtype": str(sample.dtype),
        "tile_st": [row_min, col_min],
        "tile_ratio": 1.0,
    }


def _load_tile_metadata(source: str) -> dict:
    path = Path(source)
    if path.is_dir():
        return _infer_tile_metadata_from_directory(path)
    if path.suffix.lower() == ".json":
        if path.exists():
            return _load_tile_metadata_json(path)
        sibling_dir = path.with_suffix("")
        if sibling_dir.is_dir():
            return _infer_tile_metadata_from_directory(sibling_dir)
    raise ValueError(
        f"Tile source {source} is neither an existing metadata JSON nor a tiled directory."
    )


def _is_tile_source(path: str) -> bool:
    source = Path(path)
    if ".zarr" in str(source):
        return False
    return source.suffix.lower() == ".json" or source.is_dir()


def _normalize_transpose_axes(transpose_axes: Optional[Sequence[int]]) -> tuple[int, ...]:
    if transpose_axes is None:
        return ()
    axes = tuple(int(a) for a in transpose_axes)
    if not axes:
        return ()
    if len(axes) != 3 or sorted(axes) != [0, 1, 2]:
        raise ValueError(f"transpose_axes must be a permutation of [0,1,2], got {transpose_axes}")
    return axes


def _invert_transpose_axes(transpose_axes: Sequence[int]) -> tuple[int, ...]:
    if not transpose_axes:
        return ()
    inverse = [0, 0, 0]
    for out_axis, in_axis in enumerate(transpose_axes):
        inverse[in_axis] = out_axis
    return tuple(inverse)


def _scaled_length(length: int, factor: float) -> int:
    if factor <= 0:
        raise ValueError(f"scale factor must be positive, got {factor}.")
    return max(1, int(math.floor(float(length) * float(factor) + 1e-6)))


_PadMode = Literal[
    "constant",
    "edge",
    "linear_ramp",
    "maximum",
    "mean",
    "median",
    "minimum",
    "reflect",
    "symmetric",
    "wrap",
    "empty",
]


def _normalize_pad_mode(mode: str) -> str:
    pad_mode = str(mode).lower()
    if pad_mode == "replicate":
        return "edge"
    return pad_mode


def _output_indices_to_input_coords(
    start: int,
    end: int,
    *,
    input_size: int,
    output_size: int,
    mode: str,
    align_corners: Optional[bool],
) -> np.ndarray:
    indices: np.ndarray = np.arange(int(start), int(end), dtype=np.float32)
    if indices.size == 0:
        return indices

    if input_size <= 1 or output_size <= 1:
        return np.zeros_like(indices, dtype=np.float32)

    if mode == "nearest":
        coords = np.floor(indices * float(input_size) / float(output_size))
        return np.clip(coords, 0, input_size - 1).astype(np.float32, copy=False)

    if align_corners:
        coords = indices * float(input_size - 1) / float(output_size - 1)
    else:
        coords = ((indices + 0.5) * float(input_size) / float(output_size)) - 0.5
        coords = np.clip(coords, 0.0, float(input_size - 1))
    return coords.astype(np.float32, copy=False)


def _normalize_grid_axis(coords: np.ndarray, axis_length: int) -> np.ndarray:
    if coords.size == 0:
        return coords.astype(np.float32, copy=False)
    if axis_length <= 1:
        return np.zeros_like(coords, dtype=np.float32)
    return ((2.0 * coords) / float(axis_length - 1) - 1.0).astype(np.float32, copy=False)


def _reflect_indices(indices: np.ndarray, length: int) -> np.ndarray:
    if length <= 1:
        return np.zeros_like(indices, dtype=np.int64)
    period = 2 * length - 2
    mod = np.abs(indices).astype(np.int64) % period
    return np.where(mod < length, mod, period - mod)


def _pad_channel_first(
    array: np.ndarray,
    pads: Sequence[tuple[int, int]],
    *,
    mode: str,
    constant_value: float = 0.0,
) -> np.ndarray:
    if not any(before > 0 or after > 0 for before, after in pads):
        return array

    np_mode = _normalize_pad_mode(mode)
    pad_width = [(0, 0)] + [(int(before), int(after)) for before, after in pads]
    if np_mode == "constant":
        return np.pad(array, pad_width, mode="constant", constant_values=constant_value)

    spatial_shape = array.shape[1:]
    if np_mode == "reflect" and any(size <= 1 for size in spatial_shape):
        np_mode = "edge"

    return np.pad(array, pad_width, mode=cast(_PadMode, np_mode))


def _resolve_scale_factors(cfg, *, kind: str, mode: str) -> Optional[tuple[float, ...]]:
    data_cfg = cfg.data
    resize_cfg = getattr(data_cfg.data_transform, "resize", None)
    patch_size_cfg = getattr(data_cfg.dataloader, "patch_size", None)

    if mode in {"test", "tune"} and resize_cfg:
        if (
            patch_size_cfg
            and len(patch_size_cfg) == len(resize_cfg)
            and all(float(v) > 0 for v in patch_size_cfg)
        ):
            return tuple(
                float(out_size) / float(in_size)
                for out_size, in_size in zip(resize_cfg, patch_size_cfg)
            )
        raise ValueError(
            "Lazy sliding-window inference requires data.dataloader.patch_size when "
            "data_transform.resize is configured."
        )

    if kind in {"image", "label"}:
        image_resize_factors = getattr(data_cfg.image_transform, "resize", None)
        if image_resize_factors:
            return tuple(float(v) for v in image_resize_factors)

    if kind == "mask":
        mask_cfg = getattr(data_cfg, "mask_transform", None) or data_cfg.data_transform
        mask_resize_factors = getattr(mask_cfg, "resize", None)
        if mask_resize_factors:
            return tuple(float(v) for v in mask_resize_factors)

    return None


class LazyVolumeAccessor:
    """Random-access reader that reproduces the relevant test-time transforms lazily."""

    def __init__(
        self,
        path: str,
        *,
        kind: str,
        transpose_axes: Sequence[int] = (),
        scale_factors: Optional[Sequence[float]] = None,
        context_pad: Optional[Sequence[tuple[int, int]]] = None,
        context_pad_mode: str = "constant",
        normalize_mode: str = "none",
        clip_percentile_low: float = 0.0,
        clip_percentile_high: float = 1.0,
        normalize_channelwise: bool = False,
        binarize: bool = False,
        threshold: float = 0.0,
        tile_read_workers: int = 1,
    ):
        self.path = str(path)
        self.kind = kind
        self.tile_read_workers = max(1, int(tile_read_workers))
        self.fmt = "tile" if _is_tile_source(self.path) else _detect_format(self.path)
        self.transpose_axes = _normalize_transpose_axes(transpose_axes)
        self.inverse_transpose_axes = _invert_transpose_axes(self.transpose_axes)
        self.scale_factors = (
            tuple(float(v) for v in scale_factors) if scale_factors is not None else None
        )
        self.context_pad = tuple(context_pad or ((0, 0), (0, 0), (0, 0)))
        self.context_pad_mode = context_pad_mode
        self.normalize_mode = normalize_mode
        self.clip_percentile_low = float(clip_percentile_low)
        self.clip_percentile_high = float(clip_percentile_high)
        self.normalize_channelwise = bool(normalize_channelwise)
        check_normalize_clipping(
            self.normalize_mode, self.clip_percentile_low, self.clip_percentile_high
        )
        # Aligned uint8 codes are decoded to the fixed float32 [0, 1] model range
        # as they are read, before resampling or padding, matching training.
        self.decode_on_read = kind == "image" and self.normalize_mode in ALIGNED_NORMALIZE_LEVELS
        self.binarize = bool(binarize)
        self.threshold = float(threshold)

        self._handle: Any = None
        self._dataset: Any = None
        self._chunk_cache: Optional[_ChunkCache] = None
        self._tiff: Any = None
        self._tile_metadata: Optional[dict[str, Any]] = None
        self._open_handle()

        self.raw_shape = tuple(int(v) for v in self._get_raw_shape())
        self.layout = self._infer_layout(self.raw_shape)
        self.channel_count, self.raw_spatial_shape = self._resolve_channel_and_spatial_shape(
            self.raw_shape, self.layout
        )
        self.logical_spatial_shape = self._transpose_shape(self.raw_spatial_shape)
        self.transformed_spatial_shape = tuple(
            _scaled_length(size, factor)
            for size, factor in zip(
                self.logical_spatial_shape,
                self.scale_factors or (1.0,) * len(self.logical_spatial_shape),
            )
        )
        self.padded_spatial_shape = tuple(
            self.transformed_spatial_shape[axis]
            + int(self.context_pad[axis][0])
            + int(self.context_pad[axis][1])
            for axis in range(len(self.transformed_spatial_shape))
        )
        self._warned_per_patch_norm = False

    def close(self) -> None:
        if self._tiff is not None:
            self._tiff.close()
            self._tiff = None
        if self._handle is not None and hasattr(self._handle, "close"):
            self._handle.close()
            self._handle = None
        self._dataset = None
        self._chunk_cache = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _open_handle(self) -> None:
        if self.fmt == "h5":
            import h5py

            self._handle = h5py.File(self.path, "r")
            dataset_name = list(self._handle.keys())[0]
            self._dataset = self._handle[dataset_name]
        elif self.fmt == "zarr" and self.path.startswith(("gs://", "file://")):
            import tensorstore as ts

            self._dataset = ts.open(
                {"driver": "zarr", "kvstore": self.path.rstrip("/") + "/"},
                open=True,
                read=True,
            ).result()
        elif self.fmt == "zarr":
            import zarr

            self._dataset = zarr.open(self.path, mode="r")
        elif self.fmt == "tiff":
            import tifffile

            self._tiff = tifffile.TiffFile(self.path)
        elif self.fmt == "tile":
            self._tile_metadata = _load_tile_metadata(self.path)
        else:
            raise ValueError(
                "Lazy sliding-window inference does not support format "
                f"'{self.fmt}' for {self.path}."
            )
        chunks = getattr(self._dataset, "chunks", None)
        if chunks:
            # Contiguous h5 (no chunks) has nothing to decompress; a cache that
            # cannot hold a handful of chunks would only add copies.
            chunk_bytes = int(np.prod(chunks)) * self._dataset.dtype.itemsize
            if 8 * chunk_bytes <= _CHUNK_CACHE_BYTES:
                self._chunk_cache = _ChunkCache(self._dataset, _CHUNK_CACHE_BYTES)

    def _get_raw_shape(self) -> tuple[int, ...]:
        if self.fmt in {"h5", "zarr"}:
            return tuple(int(v) for v in self._dataset.shape)
        if self.fmt == "tiff":
            return tuple(int(v) for v in _get_tiff_volume_shape(self.path))
        if self.fmt == "tile":
            metadata = self._tile_metadata
            if metadata is None:
                raise RuntimeError("Tile metadata was not initialized.")
            return (
                int(metadata["depth"]),
                int(metadata["height"]),
                int(metadata["width"]),
            )
        raise AssertionError("unreachable")

    @staticmethod
    def _infer_layout(shape: Sequence[int]) -> str:
        if len(shape) == 3:
            return "no_channel"
        if len(shape) != 4:
            raise ValueError(f"Unsupported lazy volume rank {len(shape)} for shape {shape}.")

        min_axis = int(np.argmin(shape))
        if min_axis == 0:
            return "channel_first"
        if min_axis == 3:
            return "channel_last"
        if min_axis == 1:
            return "channel_second"
        return "channel_first"

    @staticmethod
    def _resolve_channel_and_spatial_shape(
        shape: Sequence[int], layout: str
    ) -> tuple[int, tuple[int, int, int]]:
        if layout == "no_channel":
            return 1, (int(shape[0]), int(shape[1]), int(shape[2]))
        if layout == "channel_first":
            return int(shape[0]), (int(shape[1]), int(shape[2]), int(shape[3]))
        if layout == "channel_last":
            return int(shape[-1]), (int(shape[0]), int(shape[1]), int(shape[2]))
        if layout == "channel_second":
            return int(shape[1]), (int(shape[0]), int(shape[2]), int(shape[3]))
        raise ValueError(f"Unknown layout: {layout}")

    def _transpose_shape(self, shape: Sequence[int]) -> tuple[int, int, int]:
        if not self.transpose_axes:
            return (int(shape[0]), int(shape[1]), int(shape[2]))
        a0, a1, a2 = self.transpose_axes
        return (int(shape[a0]), int(shape[a1]), int(shape[a2]))

    def _transpose_spatial_array(self, array: np.ndarray) -> np.ndarray:
        if not self.transpose_axes:
            return array
        return np.transpose(array, self.transpose_axes)

    def _logical_to_raw_slices(
        self, logical_start: Sequence[int], logical_end: Sequence[int]
    ) -> tuple[slice, slice, slice]:
        if not self.transpose_axes:
            return (
                slice(int(logical_start[0]), int(logical_end[0])),
                slice(int(logical_start[1]), int(logical_end[1])),
                slice(int(logical_start[2]), int(logical_end[2])),
            )

        a0, a1, a2 = self.inverse_transpose_axes
        return (
            slice(int(logical_start[a0]), int(logical_end[a0])),
            slice(int(logical_start[a1]), int(logical_end[a1])),
            slice(int(logical_start[a2]), int(logical_end[a2])),
        )

    def _read_h5_or_zarr(self, raw_slices: tuple[slice, slice, slice]) -> np.ndarray:
        index: tuple[slice, ...]
        if self.layout == "no_channel":
            index = raw_slices
        elif self.layout == "channel_first":
            index = (slice(None),) + raw_slices
        elif self.layout == "channel_last":
            index = raw_slices + (slice(None),)
        elif self.layout == "channel_second":
            z_slice, y_slice, x_slice = raw_slices
            index = (z_slice, slice(None), y_slice, x_slice)
        else:
            raise AssertionError("unreachable")
        if self._chunk_cache is not None:
            data = self._chunk_cache.read(index)
            if data is not None:
                return data
        return np.asarray(self._dataset[index])

    def _read_tiff(self, raw_slices: tuple[slice, slice, slice]) -> np.ndarray:
        z_slice, y_slice, x_slice = raw_slices
        start = int(z_slice.start or 0)
        stop = int(z_slice.stop if z_slice.stop is not None else self.raw_spatial_shape[0])
        key = range(start, stop)

        if len(self.raw_shape) == 2:
            data = self._tiff.pages[0].asarray()[y_slice, x_slice]
            return data[np.newaxis, ...]

        channels = self.channel_count
        depth = int(self.raw_spatial_shape[0])
        stacked = len(self._tiff.series) == 0 or _tiff_series_are_stackable(self._tiff)
        source = self._tiff if stacked else self._tiff.series[0]
        if (
            self.layout in {"channel_first", "channel_second"}
            and len(source.pages) == channels * depth
        ):
            # One (Y, X) page per (axis0, axis1) index, stored in C order: page
            # c * Z + z for (C, Z, Y, X) and z * C + c for (Z, C, Y, X). Read only
            # the pages of the requested Z range.
            if self.layout == "channel_first":
                lead = (channels, stop - start)
                pages = [c * depth + z for c in range(channels) for z in range(start, stop)]
            else:
                lead = (stop - start, channels)
                pages = [z * channels + c for z in range(start, stop) for c in range(channels)]
            data = np.asarray(source.asarray(key=pages))
            data = data.reshape(*lead, *data.shape[-2:])
            return data[:, :, y_slice, x_slice]

        if self.layout == "channel_first":
            # Axis 0 is channel (not Z), so page-index `key=range(z0, z1)` would index
            # into channels instead of Z. Read the full 4D array and slice Z/Y/X once.
            if len(self._tiff.series) == 0 or _tiff_series_are_stackable(self._tiff):
                data = np.asarray(self._tiff.asarray())
            else:
                data = np.asarray(self._tiff.series[0].asarray())
            return data[:, z_slice, y_slice, x_slice]

        if len(self._tiff.series) == 0:
            data = self._tiff.asarray(key=key)
        elif _tiff_series_are_stackable(self._tiff):
            data = self._tiff.asarray(key=key)
        else:
            data = self._tiff.series[0].asarray(key=key)

        data = np.asarray(data)
        if data.ndim == 2:
            data = data[np.newaxis, ...]
        if self.layout == "no_channel":
            return data[:, y_slice, x_slice]
        if self.layout == "channel_last":
            return data[:, y_slice, x_slice, :]
        if self.layout == "channel_second":
            return data[:, :, y_slice, x_slice]
        raise AssertionError("unreachable")

    def _read_tile(self, raw_slices: tuple[slice, slice, slice]) -> np.ndarray:
        from ..data.io.tiles import reconstruct_volume_from_tiles

        metadata = self._tile_metadata
        if metadata is None:
            raise RuntimeError("Tile metadata was not initialized.")

        z_slice, y_slice, x_slice = raw_slices
        z0 = int(z_slice.start or 0)
        y0 = int(y_slice.start or 0)
        x0 = int(x_slice.start or 0)
        z1 = int(z_slice.stop if z_slice.stop is not None else metadata["depth"])
        y1 = int(y_slice.stop if y_slice.stop is not None else metadata["height"])
        x1 = int(x_slice.stop if x_slice.stop is not None else metadata["width"])
        tile_h, tile_w = _coerce_tile_size(metadata["tile_size"])

        return reconstruct_volume_from_tiles(
            tile_paths=metadata["image"],
            volume_coords=[z0, z1, y0, y1, x0, x1],
            tile_coords=[
                0,
                int(metadata["depth"]),
                0,
                int(metadata["height"]),
                0,
                int(metadata["width"]),
            ],
            tile_size=[tile_h, tile_w],
            data_type=np.dtype(metadata.get("dtype", "uint8")),
            tile_start=metadata.get("tile_st"),
            tile_ratio=float(metadata.get("tile_ratio", 1.0)),
            is_image=self.kind != "label",
            num_workers=self.tile_read_workers,
        )

    def _read_raw_crop(
        self, logical_start: Sequence[int], logical_end: Sequence[int]
    ) -> np.ndarray:
        raw_slices = self._logical_to_raw_slices(logical_start, logical_end)
        if self.fmt in {"h5", "zarr"}:
            data = self._read_h5_or_zarr(raw_slices)
        else:
            data = (
                self._read_tile(raw_slices) if self.fmt == "tile" else self._read_tiff(raw_slices)
            )

        if self.layout == "no_channel":
            data = self._transpose_spatial_array(data)
            return data[np.newaxis, ...]
        if self.layout == "channel_last":
            if self.transpose_axes:
                data = np.transpose(data, [*self.transpose_axes, 3])
            return np.moveaxis(data, -1, 0)
        if self.layout == "channel_second":
            # Move channel axis to front -> (C, Z, Y, X), then apply spatial transpose if any.
            data = np.transpose(data, (1, 0, 2, 3))
            if self.transpose_axes:
                data = np.transpose(data, [0, *[axis + 1 for axis in self.transpose_axes]])
            return data
        if self.transpose_axes:
            data = np.transpose(data, [0, *[axis + 1 for axis in self.transpose_axes]])
        return data

    def _read_decoded_crop(self, start: Sequence[int], end: Sequence[int]) -> np.ndarray:
        crop = self._read_raw_crop(start, end)
        if self.decode_on_read:
            return decode_model_input(crop, ALIGNED_NORMALIZE_LEVELS[self.normalize_mode])
        if self._keeps_integer_dtype(crop):
            if crop.dtype == np.uint64:
                # torch has no uint64; int64 holds every ID a segmentation can use.
                if crop.size and int(crop.max()) > np.iinfo(np.int64).max:
                    raise ValueError(
                        f"Label volume {self.path} has an ID above the int64 range "
                        f"({int(crop.max())}); relabel it before evaluation."
                    )
                return crop.astype(np.int64)
            return crop
        return crop.astype(np.float32, copy=False)

    def _keeps_integer_dtype(self, array: np.ndarray) -> bool:
        # float32 merges instance IDs above 2**24, so integer labels stay integer.
        return self.kind == "label" and not self.binarize and array.dtype.kind in "iu"

    def _to_output_dtype(self, array: np.ndarray) -> np.ndarray:
        if self._keeps_integer_dtype(array):
            return array
        return array.astype(np.float32, copy=False)

    def _read_transformed_bbox(
        self, start: Sequence[int], end: Sequence[int], *, mode: str, align_corners: Optional[bool]
    ) -> np.ndarray:
        bbox_shape = tuple(int(end[idx]) - int(start[idx]) for idx in range(3))
        if any(size <= 0 for size in bbox_shape):
            return np.zeros((self.channel_count, *bbox_shape), dtype=np.float32)

        if not self.scale_factors:
            return self._read_decoded_crop(start, end)

        output_coords = [
            _output_indices_to_input_coords(
                int(start[idx]),
                int(end[idx]),
                input_size=int(self.logical_spatial_shape[idx]),
                output_size=int(self.transformed_spatial_shape[idx]),
                mode=mode,
                align_corners=align_corners,
            )
            for idx in range(3)
        ]
        raw_start = tuple(int(math.floor(float(coords.min()))) for coords in output_coords)
        raw_end = tuple(
            min(
                int(self.logical_spatial_shape[idx]),
                int(math.ceil(float(output_coords[idx].max()))) + 1,
            )
            for idx in range(3)
        )
        raw_crop = self._read_decoded_crop(raw_start, raw_end)
        local_coords = [output_coords[idx] - float(raw_start[idx]) for idx in range(3)]

        if mode == "nearest":
            local_indices = [coords.astype(np.int64, copy=False) for coords in local_coords]
            gathered = np.take(raw_crop, local_indices[0], axis=1)
            gathered = np.take(gathered, local_indices[1], axis=2)
            gathered = np.take(gathered, local_indices[2], axis=3)
            return self._to_output_dtype(gathered)

        if raw_crop.dtype.kind in "iu":
            raise ValueError(
                f"Integer label volume {self.path} can only be resized with nearest-neighbour "
                f"sampling, got mode={mode!r}: interpolation would corrupt instance IDs."
            )
        grid_axes = [
            _normalize_grid_axis(local_coords[idx], int(raw_crop.shape[idx + 1]))
            for idx in range(3)
        ]
        zz: np.ndarray
        yy: np.ndarray
        xx: np.ndarray
        zz, yy, xx = np.meshgrid(grid_axes[0], grid_axes[1], grid_axes[2], indexing="ij")
        grid = np.stack([xx, yy, zz], axis=-1)
        grid_tensor = torch.from_numpy(grid).unsqueeze(0)
        raw_tensor = torch.from_numpy(raw_crop).unsqueeze(0)
        sampled = F.grid_sample(
            raw_tensor,
            grid_tensor,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        return sampled.squeeze(0).cpu().numpy().astype(np.float32, copy=False)

    def _read_padded_inner_region(
        self,
        inner_start: Sequence[int],
        inner_end: Sequence[int],
        *,
        mode: str,
        align_corners: Optional[bool],
    ) -> np.ndarray:
        mapped_indices = []
        valid_axes = []
        bbox_start = []
        bbox_end = []

        for axis in range(3):
            coords: np.ndarray = np.arange(
                int(inner_start[axis]), int(inner_end[axis]), dtype=np.int64
            )
            unpadded: np.ndarray = coords - int(self.context_pad[axis][0])
            size = int(self.transformed_spatial_shape[axis])
            pad_mode = _normalize_pad_mode(self.context_pad_mode)

            if pad_mode == "constant":
                valid = (unpadded >= 0) & (unpadded < size)
                mapped = np.clip(unpadded, 0, max(size - 1, 0))
            elif pad_mode == "reflect":
                valid = np.ones_like(unpadded, dtype=bool)
                mapped = _reflect_indices(unpadded, size)
            elif pad_mode == "edge":
                valid = np.ones_like(unpadded, dtype=bool)
                mapped = np.clip(unpadded, 0, max(size - 1, 0))
            else:
                raise ValueError(f"Unsupported context pad mode '{self.context_pad_mode}'.")

            mapped_indices.append(mapped)
            valid_axes.append(valid)
            bbox_start.append(int(mapped.min()) if mapped.size else 0)
            bbox_end.append(int(mapped.max()) + 1 if mapped.size else 0)

        region = self._read_transformed_bbox(
            bbox_start,
            bbox_end,
            mode=mode,
            align_corners=align_corners,
        )

        local_indices = [mapped_indices[axis] - bbox_start[axis] for axis in range(3)]
        # An interior window maps to its bounding box unchanged: no gather copies.
        # np.take returned a C-contiguous array; keep that for the readers of the patch.
        gathered = _take_axis(region, local_indices[0], axis=1)
        gathered = _take_axis(gathered, local_indices[1], axis=2)
        gathered = np.ascontiguousarray(_take_axis(gathered, local_indices[2], axis=3))

        if _normalize_pad_mode(self.context_pad_mode) == "constant":
            valid_mask = (
                valid_axes[0][:, None, None]
                & valid_axes[1][None, :, None]
                & valid_axes[2][None, None, :]
            )
            gathered = gathered * valid_mask[None].astype(gathered.dtype, copy=False)

        return gathered

    def read_patch(
        self,
        location: Sequence[int],
        patch_size: Sequence[int],
        *,
        outer_pad_mode: str,
        outer_pad_value: float,
    ) -> np.ndarray:
        start = tuple(int(v) for v in location)
        size = tuple(int(v) for v in patch_size)
        end = tuple(start[idx] + size[idx] for idx in range(3))

        inner_start = tuple(max(0, start[idx]) for idx in range(3))
        inner_end = tuple(min(int(self.padded_spatial_shape[idx]), end[idx]) for idx in range(3))

        inner: np.ndarray
        if any(inner_end[idx] <= inner_start[idx] for idx in range(3)):
            inner = np.zeros((self.channel_count, 0, 0, 0), dtype=np.float32)
        else:
            interp_mode = "nearest" if self.kind in {"label", "mask"} else "bilinear"
            align_corners = None if interp_mode == "nearest" else True
            inner = self._read_padded_inner_region(
                inner_start,
                inner_end,
                mode=interp_mode,
                align_corners=align_corners,
            )

        outer_pads = []
        for axis in range(3):
            before = max(0, -start[axis])
            after = max(0, end[axis] - int(self.padded_spatial_shape[axis]))
            outer_pads.append((before, after))

        patch = _pad_channel_first(
            inner,
            outer_pads,
            mode=outer_pad_mode,
            constant_value=outer_pad_value,
        )

        if self.binarize:
            patch = (patch > self.threshold).astype(np.float32, copy=False)

        if self.kind == "image" and self.normalize_mode != "none" and not self.decode_on_read:
            # smart_normalize modes computed from patch-local statistics.
            adaptive_modes = {"0-1", "normal"}
            has_adaptive_clip = self.clip_percentile_low > 0.0 or self.clip_percentile_high < 1.0
            if not self._warned_per_patch_norm and (
                str(self.normalize_mode).lower() in adaptive_modes or has_adaptive_clip
            ):
                self._warned_per_patch_norm = True
                logger.warning(
                    "Lazy sliding-window inference is applying per-patch normalization "
                    "(mode=%r, clip=[%s, %s]); patch-local statistics can create seam "
                    "artifacts across window boundaries. Prefer fixed-scale normalization "
                    "(e.g. 'divide-K' or 'aligned-u8'/'aligned-u10').",
                    self.normalize_mode,
                    self.clip_percentile_low,
                    self.clip_percentile_high,
                )
            patch = smart_normalize(
                patch,
                self.normalize_mode,
                divide_value=None,
                clip_percentile_low=self.clip_percentile_low,
                clip_percentile_high=self.clip_percentile_high,
                channelwise=self.normalize_channelwise,
            ).astype(np.float32, copy=False)

        return self._to_output_dtype(patch)

    def load_full(self) -> np.ndarray:
        interp_mode = "nearest" if self.kind in {"label", "mask"} else "bilinear"
        align_corners = None if interp_mode == "nearest" else True
        full = self._read_transformed_bbox(
            (0, 0, 0),
            self.transformed_spatial_shape,
            mode=interp_mode,
            align_corners=align_corners,
        )
        if self.binarize:
            full = (full > self.threshold).astype(np.float32, copy=False)
        return self._to_output_dtype(full)


def _build_accessor(cfg, path: str, *, kind: str, mode: str) -> LazyVolumeAccessor:
    data_cfg = cfg.data
    transpose_axes = getattr(data_cfg.data_transform, "val_transpose", None) or ()
    scale_factors = _resolve_scale_factors(cfg, kind=kind, mode=mode)
    pad_size = get_padsize(getattr(data_cfg.data_transform, "pad_size", [0, 0, 0]), ndim=3)

    context_pad = pad_size if kind in {"image", "mask"} else ((0, 0), (0, 0), (0, 0))
    context_pad_mode = (
        getattr(data_cfg.data_transform, "pad_mode", "reflect") if kind == "image" else "constant"
    )

    normalize_mode = "none"
    clip_low = 0.0
    clip_high = 1.0
    normalize_channelwise = False
    if kind == "image":
        normalize_mode = getattr(data_cfg.image_transform, "normalize", "none")
        clip_low = float(getattr(data_cfg.image_transform, "clip_percentile_low", 0.0))
        clip_high = float(getattr(data_cfg.image_transform, "clip_percentile_high", 1.0))
        normalize_channelwise = bool(getattr(data_cfg.image_transform, "channelwise", False))

    binarize = False
    threshold = 0.0
    if kind == "mask":
        mask_cfg = getattr(data_cfg, "mask_transform", None) or data_cfg.data_transform
        binarize = bool(getattr(mask_cfg, "binarize", False))
        threshold = float(getattr(mask_cfg, "threshold", 0.0))

    return LazyVolumeAccessor(
        path,
        kind=kind,
        transpose_axes=transpose_axes,
        scale_factors=scale_factors,
        context_pad=context_pad,
        context_pad_mode=context_pad_mode,
        normalize_mode=normalize_mode,
        clip_percentile_low=clip_low,
        clip_percentile_high=clip_high,
        normalize_channelwise=normalize_channelwise,
        binarize=binarize,
        threshold=threshold,
        tile_read_workers=max(1, int(cfg.system.num_workers)),
    )


def get_lazy_image_reference_shape(cfg, image_path: str, *, mode: str = "test") -> tuple[int, ...]:
    with _build_accessor(cfg, image_path, kind="image", mode=mode) as accessor:
        patch_size_cfg = getattr(cfg.data.dataloader, "patch_size", None)
        if patch_size_cfg and any(
            accessor.transformed_spatial_shape[idx] < int(patch_size_cfg[idx]) for idx in range(3)
        ):
            raise ValueError(
                "Lazy sliding-window inference currently requires the transformed test volume "
                "to be at least as large as data.dataloader.patch_size in every axis. "
                f"Got transformed_shape={accessor.transformed_spatial_shape}, "
                f"patch_size={tuple(int(v) for v in patch_size_cfg)}."
            )
        return (
            1,
            int(accessor.channel_count),
            *tuple(int(v) for v in accessor.padded_spatial_shape),
        )


def load_lazy_volume(cfg, path: str, *, kind: str, mode: str = "test") -> np.ndarray:
    with _build_accessor(cfg, path, kind=kind, mode=mode) as accessor:
        return accessor.load_full()
