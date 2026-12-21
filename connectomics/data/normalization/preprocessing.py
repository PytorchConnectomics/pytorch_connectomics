"""Shared microscopy intensity preprocessing for array and streaming file adapters.

This module owns the pixel recipe. Callers select a structural ZYX channel,
construct one :class:`AlignedPreprocessor` for that volume, and stream its planes
into their own storage format. Only NumPy, SciPy and scikit-image are needed;
there are no IO, torch, MONAI, or tutorial dependencies.
"""

from __future__ import annotations

from collections.abc import Iterator
from operator import index

import numpy as np

from .alignment import alignment_attrs, fit_alignment, flat_field_image, to_aligned
from .codec import decode_aligned, encode_aligned

__all__ = [
    "DEFAULT_CLIP_INTENSITY_RANGE",
    "DEFAULT_STATS_PLANES",
    "AlignedPreprocessor",
    "aligned_block_average",
    "preprocess_xy_plane",
    "validate_downsample_factor",
    "volume_average_uint8",
]

DEFAULT_CLIP_INTENSITY_RANGE = (120.0, 350.0)
DEFAULT_STATS_PLANES = 16


def preprocess_xy_plane(
    plane: np.ndarray,
    *,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    clip_intensity_range: tuple[float, float] | None = DEFAULT_CLIP_INTENSITY_RANGE,
    clip_limit: float | None = None,
) -> np.ndarray:
    """Clip one XY plane, optionally CLAHE-enhance it, and return uint8."""
    if plane.ndim != 2:
        raise ValueError(f"Expected a 2D XY plane, got shape {plane.shape}.")
    if clip_intensity_range is None and not (0.0 <= lower_percentile < upper_percentile <= 100.0):
        raise ValueError(
            "Percentiles must satisfy 0 <= lower < upper <= 100; "
            f"got {lower_percentile} and {upper_percentile}."
        )
    if clip_limit is not None and clip_limit <= 0.0:
        raise ValueError(f"CLAHE clip_limit must be positive, got {clip_limit}.")

    plane_float = np.asarray(plane, dtype=np.float32)
    if clip_intensity_range is None:
        low, high = np.percentile(plane_float, (lower_percentile, upper_percentile))
    else:
        low, high = (float(value) for value in clip_intensity_range)
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Clipping bounds must be finite.")
    if high <= low:
        if clip_intensity_range is not None:
            raise ValueError(
                f"Fixed intensity range must satisfy low < high, got {low} and {high}."
            )
        return np.zeros(plane.shape, dtype=np.uint8)

    normalized = np.clip((plane_float - low) / (high - low), 0.0, 1.0)
    if clip_limit is not None:
        from skimage import exposure

        normalized = exposure.equalize_adapthist(normalized, clip_limit=clip_limit)
    return np.clip(np.rint(normalized * 255.0), 0.0, 255.0).astype(np.uint8)


def validate_downsample_factor(
    factor: tuple[int, int, int], source_shape: tuple[int, int, int]
) -> tuple[int, int, int]:
    """Validate an aligned ZYX integer factor without implicit crop or padding."""
    if len(factor) != 3:
        raise ValueError(f"Downsampling factor must contain Z, Y, and X; got {factor}.")
    try:
        factor = (index(factor[0]), index(factor[1]), index(factor[2]))
    except TypeError as exc:
        raise ValueError(f"Downsampling factors must be positive integers; got {factor}.") from exc
    if any(value < 1 for value in factor):
        raise ValueError(f"Downsampling factors must be positive integers; got {factor}.")
    remainder = tuple(size % value for size, value in zip(source_shape, factor))
    if any(remainder):
        raise ValueError(
            "Source shape must be divisible by the aligned downsampling factor; "
            f"got shape {source_shape}, factor {factor}, and remainder {remainder}. "
            "Crop or pad explicitly before preprocessing."
        )
    return factor


def volume_average_uint8(volume: np.ndarray, factor: tuple[int, int, int]) -> np.ndarray:
    """Downsample a ZYX uint8 volume by aligned arithmetic block averaging.

    Block means are rounded to the nearest integer using NumPy's nearest-even
    rule. The input shape must be exactly divisible by the ZYX factor so that
    preprocessing never hides an implicit crop or padding policy.
    """
    if volume.ndim != 3 or volume.dtype != np.uint8:
        raise ValueError(f"Expected a ZYX uint8 volume, got shape {volume.shape}, {volume.dtype}.")
    factor = validate_downsample_factor(factor, volume.shape)
    z_factor, y_factor, x_factor = factor
    z_size, y_size, x_size = volume.shape
    blocks: np.ndarray = volume.astype(np.uint32).reshape(
        z_size // z_factor,
        z_factor,
        y_size // y_factor,
        y_factor,
        x_size // x_factor,
        x_factor,
    )
    averaged = blocks.mean(axis=(1, 3, 5), dtype=np.float64)
    return np.rint(averaged).astype(np.uint8)


def aligned_block_average(
    volume: np.ndarray, factor: tuple[int, int, int] = (2, 2, 2)
) -> np.ndarray:
    """Reduce stored aligned codes by decoding, averaging, then re-encoding.

    This preserves the ingest pyramid's float32 accumulation convention and
    works one output Z plane at a time. For raw inputs, use ``iter_planes``:
    it averages unquantized aligned intensities before their first encoding.
    """
    if volume.ndim != 3 or volume.dtype != np.uint8:
        raise ValueError(f"Expected a ZYX uint8 volume, got shape {volume.shape}, {volume.dtype}.")
    fz, fy, fx = validate_downsample_factor(factor, volume.shape)
    z, y, x = volume.shape
    output = np.empty((z // fz, y // fy, x // fx), dtype=np.uint8)
    for output_z in range(z // fz):
        aligned = decode_aligned(volume[output_z * fz : (output_z + 1) * fz])
        mean = aligned.reshape(fz, y // fy, fy, x // fx, fx).mean(axis=(0, 2, 4))
        output[output_z] = encode_aligned(mean)
    return output


class AlignedPreprocessor:
    """One fitted intensity recipe for a selected structural ZYX volume.

    ``structural`` can be a NumPy, HDF5, Zarr, or dask array indexable by Z.
    Aligned mode samples it once to fit the volume-level calibration and
    caches the full XY flat field. It does not retain the source array or an
    open file. Pass the same volume/channel to ``iter_planes`` while its reader
    is open; matching shape alone cannot establish that source identity.
    """

    def __init__(
        self,
        structural,
        *,
        intensity_mode: str = "aligned",
        stats_planes: int = DEFAULT_STATS_PLANES,
        noise_model: tuple[float, float] | None = None,
        flat_field: bool = True,
        lower_percentile: float = 1.0,
        upper_percentile: float = 99.0,
        clip_intensity_range: tuple[float, float] | None = DEFAULT_CLIP_INTENSITY_RANGE,
        clip_limit: float | None = None,
    ) -> None:
        if intensity_mode not in {"aligned", "linear"}:
            raise ValueError(
                f"Unknown intensity_mode {intensity_mode!r}; use 'aligned' or 'linear'."
            )
        shape = tuple(int(size) for size in structural.shape)
        if len(shape) != 3 or any(size < 1 for size in shape):
            raise ValueError(f"Expected a nonempty ZYX structural volume, got {shape}.")
        self.shape = (shape[0], shape[1], shape[2])
        if intensity_mode == "aligned" and clip_limit is not None:
            raise ValueError("CLAHE does not apply to intensity_mode 'aligned'; unset clip_limit.")
        self.intensity_mode = intensity_mode
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.clip_intensity_range = clip_intensity_range
        self.clip_limit = clip_limit
        self.alignment: dict | None = None
        self.flat: np.ndarray | None = None
        if intensity_mode == "aligned":
            self.alignment = fit_alignment(
                structural,
                stats_planes=stats_planes,
                noise_model=noise_model,
                flat_field=flat_field,
            )
            self.flat = flat_field_image(self.alignment, self.shape[1:])

    def intensity_attrs(self) -> dict:
        """Return storage-independent intensity metadata for this recipe."""
        if self.alignment is not None:
            return alignment_attrs(self.alignment)
        attrs: dict = {"clahe_clip_limit": "none" if self.clip_limit is None else self.clip_limit}
        if self.clip_intensity_range is None:
            attrs["clip_mode"] = "percentile"
            attrs["clip_percentiles"] = (self.lower_percentile, self.upper_percentile)
        else:
            attrs["clip_mode"] = "fixed_intensity"
            attrs["clip_intensity_range"] = self.clip_intensity_range
        return attrs

    def iter_planes(
        self, structural, downsample_factor: tuple[int, int, int] = (1, 1, 1)
    ) -> Iterator[np.ndarray]:
        """Yield uint8 XY planes from this recipe's structural volume, in Z order.

        Aligned mode averages float32 aligned values with float64 accumulation
        before clipping/quantizing once. Linear mode preserves the legacy
        per-plane clip/CLAHE/uint8 conversion followed by uint64 block sums and
        nearest-even rounding. Raw planes are read one at a time; processing
        memory scales with XY plane size rather than volume depth.
        """
        if tuple(structural.shape) != self.shape:
            raise ValueError(
                f"Source shape {tuple(structural.shape)} does not match fitted shape {self.shape}."
            )
        z_factor, y_factor, x_factor = validate_downsample_factor(downsample_factor, self.shape)
        z_size, y_size, x_size = self.shape
        output_y_size, output_x_size = y_size // y_factor, x_size // x_factor
        accumulate_dtype = np.float64 if self.alignment is not None else np.uint64
        block_voxels = z_factor * y_factor * x_factor
        for output_z in range(z_size // z_factor):
            block_sum: np.ndarray = np.zeros((output_y_size, output_x_size), dtype=accumulate_dtype)
            for source_z in range(output_z * z_factor, (output_z + 1) * z_factor):
                plane = np.asarray(structural[source_z])
                if self.alignment is not None:
                    values = to_aligned(plane, self.alignment, self.flat)
                else:
                    values = preprocess_xy_plane(
                        plane,
                        lower_percentile=self.lower_percentile,
                        upper_percentile=self.upper_percentile,
                        clip_intensity_range=self.clip_intensity_range,
                        clip_limit=self.clip_limit,
                    )
                plane_blocks: np.ndarray = values.astype(accumulate_dtype).reshape(
                    output_y_size, y_factor, output_x_size, x_factor
                )
                block_sum += plane_blocks.sum(axis=(1, 3), dtype=accumulate_dtype)
            mean_values = block_sum / block_voxels
            if self.alignment is not None:
                yield encode_aligned(mean_values)
            else:
                yield np.rint(mean_values).astype(np.uint8)
