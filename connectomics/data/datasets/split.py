"""
Volume splitting utilities for train/val splits.

Inspired by DeepEM's approach of using spatial splits along the Z-axis
for training and validation, with automatic padding to model input size.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union, cast

import numpy as np
import torch

from connectomics.utils.monai_compat import KeysCollection, MapTransform

logger = logging.getLogger(__name__)

VALID_SPLIT_PAD_MODES = ("reflect", "replicate", "constant", "circular")


def normalize_numpy_pad_mode(mode: str) -> str:
    """Map PyTC/PyTorch pad mode names to valid ``np.pad`` mode names."""
    mode_norm = str(mode).lower()
    if mode_norm == "reflect":
        return "reflect"
    if mode_norm in ("replicate", "edge"):
        return "edge"
    if mode_norm in ("circular", "wrap"):
        return "wrap"
    if mode_norm == "constant":
        return "constant"
    if mode_norm == "symmetric":
        return "symmetric"
    raise ValueError(
        f"Unknown padding mode: {mode!r}. Expected one of {VALID_SPLIT_PAD_MODES} "
        "(or numpy aliases 'edge', 'wrap', 'symmetric')."
    )


def split_volume_by_ranges(
    volume_shape: Sequence[int],
    train_range: Sequence[float] = (0.0, 0.8),
    val_range: Sequence[float] = (0.8, 1.0),
    axis: int = 0,
) -> Tuple[Tuple[slice, ...], Tuple[slice, ...]]:
    """Split a volume into explicit non-overlapping train and val slice intervals.

    Honors non-zero starts and arbitrary gaps between ``train_range`` and ``val_range``.

    Args:
        volume_shape: Spatial shape of the volume, e.g. ``(D, H, W)`` or ``(H, W)``.
        train_range: Fractional ``[start, end]`` interval along ``axis`` in ``[0.0, 1.0]``.
        val_range: Fractional ``[start, end]`` interval along ``axis`` in ``[0.0, 1.0]``.
        axis: Spatial axis along which to split (default: ``0``).

    Returns:
        ``(train_slices, val_slices)`` tuples of ``slice`` objects of length
        ``len(volume_shape)``.
    """
    shape = tuple(int(v) for v in volume_shape)
    ndim = len(shape)
    if ndim < 1:
        raise ValueError(f"volume_shape must be non-empty, got {volume_shape}")
    if axis < 0 or axis >= ndim:
        raise ValueError(f"axis must be between 0 and {ndim - 1}, got {axis}")

    def _validate_range(name: str, rng: Sequence[float]) -> Tuple[float, float]:
        values = [float(v) for v in rng]
        if len(values) != 2:
            raise ValueError(f"{name} must contain exactly 2 floats [start, end], got {rng}")
        start_f, end_f = values
        if not (0.0 <= start_f < end_f <= 1.0):
            raise ValueError(f"{name} must satisfy 0.0 <= start < end <= 1.0, got {values}")
        return start_f, end_f

    t_start_f, t_end_f = _validate_range("split_train_range", train_range)
    v_start_f, v_end_f = _validate_range("split_val_range", val_range)

    split_dim = shape[axis]
    if split_dim <= 0:
        raise ValueError(f"volume_shape[{axis}] must be positive, got {split_dim}")

    train_start = int(split_dim * t_start_f)
    train_end = int(split_dim * t_end_f)
    val_start = int(split_dim * v_start_f)
    val_end = int(split_dim * v_end_f)

    if train_end <= train_start:
        raise ValueError(
            f"Empty training split along axis {axis}: range={list(train_range)} on size "
            f"{split_dim} resolved to [{train_start}:{train_end}]."
        )
    if val_end <= val_start:
        raise ValueError(
            f"Empty validation split along axis {axis}: range={list(val_range)} on size "
            f"{split_dim} resolved to [{val_start}:{val_end}]."
        )
    if max(train_start, val_start) < min(train_end, val_end):
        raise ValueError(
            f"Overlapping train/val split intervals along axis {axis}: "
            f"train=[{train_start}:{train_end}] overlaps val=[{val_start}:{val_end}] "
            f"(train_range={list(train_range)}, val_range={list(val_range)})."
        )

    train_slices = [slice(None)] * ndim
    val_slices = [slice(None)] * ndim
    train_slices[axis] = slice(train_start, train_end)
    val_slices[axis] = slice(val_start, val_end)
    return tuple(train_slices), tuple(val_slices)


def parse_volume_crop(
    crop: Optional[Sequence[int]],
) -> Optional[Tuple[Tuple[int, int], ...]]:
    """Parse half-open (start, stop) pairs in stored spatial order.

    Raises rather than silently reinterpreting: a mis-ordered or odd-length crop
    would otherwise produce an empty or transposed volume and only show up as a
    loss that never falls.
    """
    if crop is None:
        return None
    values = [int(v) for v in crop]
    if len(values) % 2 != 0:
        raise ValueError(f"crop must hold (start, stop) per axis, got {len(values)} values: {crop}")
    bounds = tuple((values[i], values[i + 1]) for i in range(0, len(values), 2))
    for axis, (start, stop) in enumerate(bounds):
        if start < 0 or stop <= start:
            raise ValueError(
                f"crop axis {axis} must satisfy 0 <= start < stop, got ({start}, {stop})"
            )
    return bounds


def slices_to_bounds(
    split_slices: Sequence[slice],
    spatial_shape: Sequence[int],
) -> Tuple[Tuple[int, int], ...]:
    """Resolve a tuple of spatial ``slice`` objects into validated ``(start, stop)`` bounds."""
    if len(split_slices) != len(spatial_shape):
        raise ValueError(
            f"split_slices has {len(split_slices)} axes, expected {len(spatial_shape)} "
            f"for volume shape {tuple(spatial_shape)}."
        )
    bounds = []
    for axis, (slc, dim) in enumerate(zip(split_slices, spatial_shape)):
        if not isinstance(slc, slice):
            raise TypeError(f"split_slices[{axis}] must be a slice, got {type(slc)}")
        # slice.indices() clamps, which would silently shrink a split computed for a
        # different (e.g. transposed) shape; reject it instead.
        if slc.stop is not None and slc.stop > int(dim):
            raise ValueError(
                f"split_slices[{axis}] stop {slc.stop} exceeds volume extent {int(dim)}; "
                "the split was computed for a different volume shape."
            )
        start, stop, step = slc.indices(int(dim))
        if step != 1:
            raise ValueError(f"split_slices[{axis}] must have step=1, got {step}")
        if start < 0 or stop <= start or stop > int(dim):
            raise ValueError(
                f"split_slices[{axis}] resolved to invalid bounds [{start}:{stop}] "
                f"for axis size {dim}."
            )
        bounds.append((start, stop))
    return tuple(bounds)


def split_volume_train_val(
    volume_shape: Tuple[int, int, int],
    train_ratio: float = 0.8,
    axis: int = 0,
    min_val_size: Optional[int] = None,
) -> Tuple[Tuple[slice, ...], Tuple[slice, ...]]:
    """
    Split a volume into training and validation regions along a specified axis.

    This follows DeepEM's approach of spatial splitting where:
    - First 80% (or specified ratio) of volume is used for training
    - Last 20% is used for validation
    - Split is along Z-axis by default (axis=0 for [D,H,W] volumes)

    Args:
        volume_shape: Shape of the volume (D, H, W)
        train_ratio: Ratio of volume to use for training (default: 0.8)
        axis: Axis along which to split (0=D, 1=H, 2=W). Default: 0 (Z-axis)
        min_val_size: Minimum size for validation split (default: None)

    Returns:
        train_slices: Tuple of slices for training region
        val_slices: Tuple of slices for validation region

    Example:
        >>> volume_shape = (100, 256, 256)  # [D, H, W]
        >>> train_slices, val_slices = split_volume_train_val(volume_shape, train_ratio=0.8)
        >>> # train_slices = (slice(0, 80), slice(None), slice(None))
        >>> # val_slices = (slice(80, 100), slice(None), slice(None))
    """
    # Validate inputs
    if not 0 < train_ratio < 1:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")

    if axis < 0 or axis >= len(volume_shape):
        raise ValueError(f"axis must be between 0 and {len(volume_shape) - 1}, got {axis}")

    # Calculate split point
    split_dim = volume_shape[axis]
    train_size = int(split_dim * train_ratio)
    val_size = split_dim - train_size

    # Ensure minimum validation size
    if min_val_size is not None and val_size < min_val_size:
        train_size = split_dim - min_val_size
        val_size = min_val_size
        actual_ratio = train_size / split_dim
        logger.warning(
            "Adjusted train_ratio from %.2f to %.2f to satisfy min_val_size=%d",
            train_ratio,
            actual_ratio,
            min_val_size,
        )

    # Create slices
    train_slices = [slice(None)] * len(volume_shape)
    val_slices = [slice(None)] * len(volume_shape)

    train_slices[axis] = slice(0, train_size)
    val_slices[axis] = slice(train_size, split_dim)

    return tuple(train_slices), tuple(val_slices)


def create_split_masks(
    volume_shape: Tuple[int, int, int],
    train_ratio: float = 0.8,
    axis: int = 0,
    min_val_size: Optional[int] = None,
    dtype: Any = np.uint8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create binary masks for train/val splits.

    Similar to DeepEM's msk_train.h5 and msk_val.h5 approach, but computed
    automatically based on train_ratio.

    Args:
        volume_shape: Shape of the volume (D, H, W)
        train_ratio: Ratio of volume to use for training (default: 0.8)
        axis: Axis along which to split (0=D, 1=H, 2=W). Default: 0
        min_val_size: Minimum size for validation split (default: None)
        dtype: Data type for masks (default: np.uint8)

    Returns:
        train_mask: Binary mask for training region (1=valid, 0=invalid)
        val_mask: Binary mask for validation region (1=valid, 0=invalid)

    Example:
        >>> volume_shape = (100, 256, 256)
        >>> train_mask, val_mask = create_split_masks(volume_shape, train_ratio=0.8)
        >>> print(train_mask.shape, train_mask.sum())  # (100, 256, 256), first 80 slices = 1
        >>> print(val_mask.shape, val_mask.sum())      # (100, 256, 256), last 20 slices = 1
    """
    train_slices, val_slices = split_volume_train_val(volume_shape, train_ratio, axis, min_val_size)

    # Create masks
    train_mask: np.ndarray = np.zeros(volume_shape, dtype=dtype)
    val_mask: np.ndarray = np.zeros(volume_shape, dtype=dtype)

    train_mask[train_slices] = 1
    val_mask[val_slices] = 1

    return train_mask, val_mask


def pad_volume_to_size(
    volume: Union[np.ndarray, torch.Tensor],
    target_size: Tuple[int, ...],
    mode: str = "reflect",
    constant_value: float = 0.0,
) -> Union[np.ndarray, torch.Tensor]:
    """
    Pad a volume to match a target size.

    This is useful when validation data is smaller than the model's input size
    and needs to be padded for inference.

    Args:
        volume: Input volume of shape (D, H, W), (C, D, H, W), (H, W), or (C, H, W)
        target_size: Target spatial size matching the spatial dimensions of ``volume``
        mode: Padding mode. Options:
            - 'constant': Pad with constant value
            - 'reflect': Reflect values at boundaries
            - 'replicate': Replicate edge values
            - 'circular': Circular padding
        constant_value: Value to use for constant padding (default: 0.0)

    Returns:
        Padded volume of shape matching target_size (+ channel dim if input had it)

    Example:
        >>> volume = np.random.randn(18, 160, 160)  # Small validation volume
        >>> target_size = (32, 256, 256)  # Model input size
        >>> padded = pad_volume_to_size(volume, target_size, mode='reflect')
        >>> print(padded.shape)  # (32, 256, 256)
    """
    ndim = len(target_size)
    if volume.ndim == ndim + 1:
        has_channel = True
        spatial_shape = tuple(int(v) for v in volume.shape[1:])
    elif volume.ndim == ndim:
        has_channel = False
        spatial_shape = tuple(int(v) for v in volume.shape)
    else:
        raise ValueError(
            f"Volume ndim={volume.ndim} does not match target_size={target_size} "
            f"(expected {ndim} or {ndim + 1} dims)."
        )

    pad_totals = [max(0, int(target_size[i]) - spatial_shape[i]) for i in range(ndim)]
    if all(p == 0 for p in pad_totals):
        return volume

    pad_pairs = [(p // 2, p - p // 2) for p in pad_totals]

    if isinstance(volume, torch.Tensor):
        mode_norm = str(mode).lower()
        if mode_norm == "edge":
            mode_norm = "replicate"
        elif mode_norm == "wrap":
            mode_norm = "circular"
        if mode_norm not in VALID_SPLIT_PAD_MODES:
            raise ValueError(f"Unknown padding mode: {mode}")

        # F.pad expects (last_before, last_after, ..., first_before, first_after)
        # and requires an explicit leading batch/channel dim for non-constant 3D padding.
        work: torch.Tensor = volume if has_channel else volume.unsqueeze(0)
        if mode_norm == "constant":
            padding = tuple(v for pair in reversed(pad_pairs) for v in pair)
            padded = torch.nn.functional.pad(work, padding, mode="constant", value=constant_value)
        elif mode_norm == "replicate":
            padding = tuple(v for pair in reversed(pad_pairs) for v in pair)
            padded = torch.nn.functional.pad(work, padding, mode="replicate")
        else:
            # PyTorch reflect/circular require pad < dim on each axis (and dim > 1 for reflect).
            # Apply iterative steps so arbitrarily small val splits match np.pad semantics.
            padded = work
            rem = [list(pair) for pair in pad_pairs]
            while any(b > 0 or a > 0 for b, a in rem):
                step_pairs = []
                step_mode = mode_norm
                for ax in range(ndim):
                    dim_len = int(padded.shape[1 + ax])
                    if rem[ax][0] == 0 and rem[ax][1] == 0:
                        step_pairs.append((0, 0))
                        continue
                    if mode_norm == "reflect" and dim_len == 1:
                        step_mode = "replicate"
                        step_pairs.append((rem[ax][0], rem[ax][1]))
                        rem[ax] = [0, 0]
                    else:
                        max_step = max(1, dim_len - 1) if mode_norm == "reflect" else dim_len
                        b_step = min(rem[ax][0], max_step)
                        a_step = min(rem[ax][1], max_step)
                        step_pairs.append((b_step, a_step))
                        rem[ax][0] -= b_step
                        rem[ax][1] -= a_step
                padding = tuple(v for pair in reversed(step_pairs) for v in pair)
                padded = torch.nn.functional.pad(padded, padding, mode=step_mode)
        return padded if has_channel else padded.squeeze(0)

    # NumPy padding
    pad_width = ((0, 0),) + tuple(pad_pairs) if has_channel else tuple(pad_pairs)
    np_mode = normalize_numpy_pad_mode(mode)
    if np_mode == "constant":
        return np.pad(volume, pad_width, mode="constant", constant_values=constant_value)
    return np.pad(volume, pad_width, mode=cast(Any, np_mode))


def split_and_pad_volume(
    volume: Union[np.ndarray, torch.Tensor],
    train_ratio: float = 0.8,
    target_size: Optional[Tuple[int, int, int]] = None,
    axis: int = 0,
    pad_mode: str = "reflect",
    min_val_size: Optional[int] = None,
) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
    """
    Split volume into train/val and pad validation if needed.

    This combines splitting and padding in one operation, following DeepEM's
    approach of using 80% for training and padding the smaller validation
    volume to match model input requirements.

    Args:
        volume: Input volume (D, H, W) or (C, D, H, W)
        train_ratio: Ratio for training split (default: 0.8)
        target_size: Target size for padding validation (default: None, no padding)
        axis: Split axis (default: 0 for Z-axis)
        pad_mode: Padding mode for validation volume (default: 'reflect')
        min_val_size: Minimum validation size (default: None)

    Returns:
        train_volume: Training portion (unchanged)
        val_volume: Validation portion (padded to target_size if specified)

    Example:
        >>> # Volume with 100 slices
        >>> volume = np.random.randn(100, 256, 256)
        >>>
        >>> # Split 80/20 and pad validation to model size
        >>> train_vol, val_vol = split_and_pad_volume(
        ...     volume,
        ...     train_ratio=0.8,
        ...     target_size=(32, 256, 256),  # Model input size
        ...     pad_mode='reflect'
        ... )
        >>>
        >>> print(train_vol.shape)  # (80, 256, 256) - first 80 slices
        >>> print(val_vol.shape)    # (32, 256, 256) - last 20 slices, padded to 32
    """
    # Determine spatial shape
    has_channel = volume.ndim == 4
    if has_channel:
        spatial_shape = volume.shape[1:]
    else:
        spatial_shape = volume.shape

    # Get split slices
    train_slices, val_slices = split_volume_train_val(
        spatial_shape, train_ratio, axis, min_val_size
    )

    # Split volume
    if has_channel:
        train_volume = volume[(slice(None),) + train_slices]
        val_volume = volume[(slice(None),) + val_slices]
    else:
        train_volume = volume[train_slices]
        val_volume = volume[val_slices]

    # Pad validation if target size specified
    if target_size is not None:
        val_volume = pad_volume_to_size(val_volume, target_size, mode=pad_mode)

    return train_volume, val_volume


# Convenience function for saving masks to HDF5 (DeepEM style)
def save_split_masks_h5(
    output_dir: Union[str, Path],
    volume_shape: Tuple[int, int, int],
    train_ratio: float = 0.8,
    axis: int = 0,
    train_filename: str = "msk_train.h5",
    val_filename: str = "msk_val.h5",
):
    """
    Save train/val split masks to HDF5 files (DeepEM compatible).

    Args:
        output_dir: Directory to save mask files
        volume_shape: Shape of the volume (D, H, W)
        train_ratio: Training split ratio (default: 0.8)
        axis: Split axis (default: 0)
        train_filename: Filename for training mask (default: 'msk_train.h5')
        val_filename: Filename for validation mask (default: 'msk_val.h5')
    """
    import h5py

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create masks
    train_mask, val_mask = create_split_masks(volume_shape, train_ratio, axis)

    # Save to HDF5
    train_path = output_dir / train_filename
    val_path = output_dir / val_filename

    with h5py.File(train_path, "w") as f:
        f.create_dataset("main", data=train_mask, compression="gzip")

    with h5py.File(val_path, "w") as f:
        f.create_dataset("main", data=val_mask, compression="gzip")

    logger.info("Saved training mask to: %s", train_path)
    logger.info("Saved validation mask to: %s", val_path)
    logger.info("Training region: %d voxels", train_mask.sum())
    logger.info("Validation region: %d voxels", val_mask.sum())


# ============================================================================
# MONAI Transform for applying splits during data loading
# ============================================================================


class ApplyVolumetricSplitd(MapTransform):
    """
    MONAI transform to apply volumetric split during data loading.

    This transform extracts a spatial region from loaded volumes based on
    split metadata stored in the data dictionary. It supports automatic
    padding for validation regions.

    Expected metadata in data dict:
        - 'split_slices': Tuple of slice objects defining the region
        - 'split_mode': 'train' or 'val'
        - 'split_pad' (optional): Whether to pad validation
        - 'split_pad_size' (optional): Target size for padding
        - 'split_pad_mode' (optional): Padding mode ('reflect', etc.)

    Args:
        keys: Keys of data dict to apply split to (e.g., ['image', 'label'])
        allow_missing_keys: Don't raise error if key is missing

    Example:
        >>> from monai.transforms import Compose
        >>> transforms = Compose([
        ...     LoadImaged(keys=['image', 'label']),
        ...     ApplyVolumetricSplitd(keys=['image', 'label']),
        ...     # ... other transforms
        ... ])
    """

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
    ):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data: dict) -> dict:
        """Apply volumetric split to data dictionary."""
        d = dict(data)

        # Check if split metadata exists
        if "split_slices" not in d:
            return d  # No split to apply

        split_slices = d["split_slices"]
        split_mode = d.get("split_mode", "train")

        # Apply split to each key
        ndim = len(split_slices)
        for key in self.key_iterator(d):
            if key in d and d[key] is not None:
                volume = d[key]

                # Apply slicing (supports channel-first and bare spatial volumes)
                if volume.ndim == ndim + 1:
                    sliced = volume[(slice(None),) + tuple(split_slices)]
                elif volume.ndim == ndim:
                    sliced = volume[tuple(split_slices)]
                else:
                    raise ValueError(
                        f"Expected {ndim}D or {ndim + 1}D volume for key {key!r}, "
                        f"got shape {volume.shape}"
                    )
                d[key] = (
                    np.ascontiguousarray(sliced)
                    if isinstance(sliced, np.ndarray)
                    else sliced.contiguous()
                )

        # Apply padding if validation mode and padding requested
        if split_mode == "val" and d.get("split_pad", False):
            target_size = d.get("split_pad_size")
            pad_mode = d.get("split_pad_mode", "reflect")

            if target_size is not None:
                for key in self.key_iterator(d):
                    if key in d and d[key] is not None:
                        d[key] = pad_volume_to_size(
                            d[key],
                            target_size=target_size,
                            mode=pad_mode,
                        )

        # Remove consumed slice metadata so PyTorch default_collate never sees raw slice objects
        for meta_key in (
            "split_slices",
            "split_mode",
            "split_pad",
            "split_pad_mode",
            "split_pad_size",
        ):
            d.pop(meta_key, None)

        return d


def apply_volumetric_split(
    volume: Union[np.ndarray, torch.Tensor],
    split_slices: Tuple[slice, ...],
    pad: bool = False,
    pad_size: Optional[Tuple[int, ...]] = None,
    pad_mode: str = "reflect",
) -> Union[np.ndarray, torch.Tensor]:
    """
    Apply volumetric split to a single volume (convenience function).

    Args:
        volume: Input volume (D, H, W) or (C, D, H, W)
        split_slices: Tuple of slice objects
        pad: Whether to pad after splitting
        pad_size: Target size for padding (only if pad=True)
        pad_mode: Padding mode ('reflect', 'replicate', 'constant')

    Returns:
        Split (and optionally padded) volume
    """
    # Apply split
    if volume.ndim == 4:
        result = volume[:, split_slices[0], split_slices[1], split_slices[2]]
    elif volume.ndim == 3:
        result = volume[split_slices]
    else:
        raise ValueError(f"Expected 3D or 4D volume, got shape {volume.shape}")

    # Apply padding if requested
    if pad and pad_size is not None:
        result = pad_volume_to_size(result, target_size=pad_size, mode=pad_mode)

    return result


__all__ = [
    "VALID_SPLIT_PAD_MODES",
    "normalize_numpy_pad_mode",
    "slices_to_bounds",
    "split_volume_by_ranges",
    "split_volume_train_val",
    "create_split_masks",
    "pad_volume_to_size",
    "split_and_pad_volume",
    "save_split_masks_h5",
    "apply_volumetric_split",
    "ApplyVolumetricSplitd",
]
