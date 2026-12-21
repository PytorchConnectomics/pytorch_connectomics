"""Patch/volume geometry read from the data config (patch size, read scale, crops)."""

from __future__ import annotations

from typing import List, Optional

from ...config import Config


def _extract_spatial_shape(vol_shape: tuple[int, ...]) -> tuple[int, ...]:
    """Strip a channel axis from a 4D volume shape (handles channel-first and channel-last)."""
    if len(vol_shape) == 4:
        if vol_shape[-1] <= 8 and all(dim > 8 for dim in vol_shape[:3]):
            return tuple(int(v) for v in vol_shape[:3])
        return tuple(int(v) for v in vol_shape[1:])
    return tuple(int(v) for v in vol_shape)


def _apply_split_slices_to_shape(
    vol_shape: tuple[int, ...],
    split_slices: Optional[tuple[slice, ...]],
) -> tuple[int, ...]:
    """Compute the spatial shape resulting from applying ``split_slices`` to ``vol_shape``."""
    if not split_slices:
        return vol_shape
    from ...data.datasets.split import slices_to_bounds

    bounds = slices_to_bounds(split_slices, vol_shape)
    return tuple(stop - start for start, stop in bounds)


def _target_context(cfg: Config) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(pre, post)`` per-axis voxel counts for target_context extension.

    Length-3 ``[a, b, c]`` is taken as trailing-only extension (legacy);
    length-6 ``[pre0, pre1, pre2, post0, post1, post2]`` is asymmetric.
    """
    spatial_ndim = len(cfg.data.dataloader.patch_size)
    raw = getattr(cfg.data.dataloader, "target_context", None) or []
    values = [int(v) for v in raw]
    if not values:
        zero = tuple(0 for _ in range(spatial_ndim))
        return zero, zero
    if len(values) == spatial_ndim:
        return tuple(0 for _ in range(spatial_ndim)), tuple(values)
    if len(values) == 2 * spatial_ndim:
        return tuple(values[:spatial_ndim]), tuple(values[spatial_ndim:])
    raise ValueError(
        "data.dataloader.target_context length must be 0, "
        f"{spatial_ndim} (trailing-only), or {2 * spatial_ndim} (pre+post). "
        f"Got {raw}."
    )


def _effective_patch_size(cfg: Config) -> tuple[int, ...]:
    patch_size = tuple(int(v) for v in cfg.data.dataloader.patch_size)
    pre, post = _target_context(cfg)
    return tuple(patch_size[i] + pre[i] + post[i] for i in range(len(patch_size)))


def _volume_crop(cfg: Config, split: str) -> Optional[List[int]]:
    """``data.<split>.crop`` as a plain list of ints, or None."""
    crop = getattr(getattr(cfg.data, split), "crop", None)
    return None if crop is None else [int(v) for v in crop]


def _read_downscale(cfg: Config) -> tuple[float, ...]:
    """Return validated per-axis train/val native-read scale factors."""
    raw = getattr(cfg.data.dataloader, "read_downscale", 1.0)
    ndim = len(cfg.data.dataloader.patch_size)
    if isinstance(raw, (list, tuple)):
        factors = tuple(float(value) for value in raw)
        if len(factors) != ndim:
            raise ValueError(
                "data.dataloader.read_downscale must be a scalar or have one factor "
                f"per patch axis ({ndim}); got {raw}."
            )
    else:
        factors = (float(raw),) * ndim
    if any(value <= 0.0 for value in factors):
        raise ValueError(
            "data.dataloader.read_downscale factors must be positive; "
            f"got {raw}. Use 1.0 for native reads, or e.g. [1, 2, 2] "
            "to read native 4 nm XY data then downsample to 8 nm."
        )
    return factors


def _read_patch_size(cfg: Config) -> tuple[int, ...]:
    """Native train/val crop size = effective patch size * read_downscale.

    With ``read_downscale == 1.0`` this is exactly ``_effective_patch_size``
    (a no-op). Non-unit factors permit resampling an anisotropic native crop to
    model space. ``data.data_transform.resize`` restores the effective patch
    size before erosion/affinity target generation, so target and model sizes
    stay unchanged.
    """
    eff = _effective_patch_size(cfg)
    factors = _read_downscale(cfg)
    if all(value == 1.0 for value in factors):
        return eff
    return tuple(int(round(e * factor)) for e, factor in zip(eff, factors))


def _validate_read_downscale(cfg: Config) -> None:
    """Guard: non-unit ``read_downscale`` requires ``resize == effective patch size``.

    ``data.data_transform.resize`` must return the effective patch size;
    otherwise the model would silently train at an unintended input size.
    Validated once at datamodule build time so the failure is loud and early.
    """
    factors = _read_downscale(cfg)
    if all(value == 1.0 for value in factors):
        return
    eff = _effective_patch_size(cfg)
    resize = getattr(cfg.data.data_transform, "resize", None)
    resize_tuple = tuple(int(v) for v in resize) if resize else None
    if resize_tuple != eff:
        raise ValueError(
            "data.dataloader.read_downscale="
            f"{list(factors)} (with a non-unit factor) requires "
            "data.data_transform.resize to equal the "
            f"effective patch size {list(eff)} (= patch_size + target_context) "
            "so the smaller native read is upsampled back exactly. "
            f"Got data.data_transform.resize={resize}. "
            f"Set data.data_transform.resize: {list(eff)}."
        )


def _read_stride(cfg: Config) -> tuple[int, ...]:
    raw = getattr(cfg.data.dataloader, "read_stride", 1)
    ndim = len(cfg.data.dataloader.patch_size)
    stride = tuple(int(v) for v in raw) if isinstance(raw, (list, tuple)) else (int(raw),) * ndim
    if len(stride) != ndim or any(s < 1 for s in stride):
        raise ValueError(f"data.dataloader.read_stride must be {ndim} positive ints, got {raw}")
    return stride


def _validate_read_stride(cfg: Config, use_lazy_zarr: bool) -> tuple[int, ...]:
    """Strided reads exist only in the lazy zarr dataset; refuse them elsewhere."""
    stride = _read_stride(cfg)
    if all(s == 1 for s in stride):
        return stride
    if not use_lazy_zarr:
        raise ValueError(
            f"data.dataloader.read_stride={list(stride)} requires use_lazy_zarr: true "
            "(train mode with iter_num > 0); other datasets would ignore it."
        )
    if any(value != 1.0 for value in _read_downscale(cfg)):
        raise ValueError("data.dataloader.read_stride cannot be combined with read_downscale.")
    return stride
