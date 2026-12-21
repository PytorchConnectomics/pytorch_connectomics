"""Affinity target generation and valid-region helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple

import numpy as np

from ...utils.channel_slices import resolve_channel_range
from ...utils.config_access import cfg_get

if TYPE_CHECKING:
    import torch

__all__ = [
    "AFFINITY_MODES",
    "AffinityTarget",
    "compute_affinity_crop_pad",
    "compute_affinity_valid_mask",
    "crop_spatial_by_offsets",
    "crop_spatial_by_pad",
    "normalize_affinity_mode",
    "parse_affinity_offsets",
    "resolve_affinity_channel_groups_from_cfg",
    "resolve_affinity_mode_from_cfg",
    "resolve_affinity_offsets_from_kwargs",
    "resolve_affinity_offsets_for_channel_slice",
    "resolve_stacked_label_channel_count",
    "seg_to_affinity",
    "local_caliber",
    "seg_to_thin_affinity_weight",
]


@dataclass(frozen=True)
class AffinityTarget:
    """Explicit affinity target + loss-mask pair (no sentinel encoding).

    Both ``values`` and ``mask`` are bool ``np.ndarray`` of shape
    ``(C, A0, A1, A2)`` where ``C`` is the number of affinity offsets and the
    spatial layout follows the input segmentation. ``mask[c, ...]`` is
    ``True`` exactly at the voxels that should participate in the loss for
    affinity channel ``c`` (both source and destination labeled, and inside
    the valid storage region for that offset). The two ``affinity_mode``s
    differ only in the storage convention:

    - ``deepem``: edge stored at the destination voxel.
    - ``banis``:  edge stored at the source voxel.

    The mask is returned alongside the values rather than encoded as a
    sentinel, so the loss contract is explicit at every consumer.
    """

    values: np.ndarray
    mask: np.ndarray
    affinity_mode: str

    def __post_init__(self) -> None:
        if self.values.shape != self.mask.shape:
            raise ValueError(
                "AffinityTarget values and mask must have matching shape: "
                f"{self.values.shape} vs {self.mask.shape}"
            )
        if self.values.dtype != np.bool_ or self.mask.dtype != np.bool_:
            raise TypeError(
                "AffinityTarget values and mask must be bool, got "
                f"values={self.values.dtype}, mask={self.mask.dtype}"
            )

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.values.shape

    @property
    def num_channels(self) -> int:
        return int(self.values.shape[0])

    def __array__(self, dtype=None) -> np.ndarray:
        # Backwards-compatible: callers that ``np.asarray(target)`` get the
        # values tensor. ``target.mask`` must be accessed explicitly.
        if dtype is None:
            return self.values
        return self.values.astype(dtype, copy=False)


AFFINITY_MODES = ("deepem", "banis")


def normalize_affinity_mode(mode: Any) -> str:
    """Validate and normalize the configured affinity target convention."""
    if mode is None:
        raise ValueError("Affinity targets require kwargs.affinity_mode: 'deepem' or 'banis'.")
    normalized = str(mode).strip().lower()
    if normalized not in AFFINITY_MODES:
        allowed = ", ".join(AFFINITY_MODES)
        raise ValueError(f"Unsupported affinity_mode {mode!r}. Expected one of: {allowed}.")
    return normalized


def _task_name(task: Any) -> Optional[str]:
    if isinstance(task, str):
        return task
    name = cfg_get(task, "name", None)
    if name is not None:
        return name
    task_name = cfg_get(task, "task", None)
    if task_name is not None:
        return task_name
    return cfg_get(task, "type", None)


def _task_kwargs(task: Any) -> dict[str, Any]:
    raw = cfg_get(task, "kwargs", None)
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if hasattr(raw, "items"):
        return dict(raw.items())
    return dict(raw)


def _task_entries(targets: Any) -> list[Any]:
    if targets is None:
        return []
    if isinstance(targets, str):
        return [targets]
    try:
        return list(targets)
    except TypeError:
        return []


def parse_affinity_offsets(offsets: Sequence[Any]) -> list[tuple[int, int, int]]:
    """Parse affinity offsets from config values."""
    parsed: list[tuple[int, int, int]] = []
    for offset in offsets:
        if isinstance(offset, str):
            parts = offset.split("-")
            if len(parts) != 3:
                raise ValueError(f"Invalid affinity offset {offset!r}. Expected 'z-y-x' format.")
            parsed.append((int(parts[0]), int(parts[1]), int(parts[2])))
            continue
        if isinstance(offset, (list, tuple)) and len(offset) == 3:
            parsed.append((int(offset[0]), int(offset[1]), int(offset[2])))
            continue
        raise ValueError(
            f"Unsupported affinity offset {offset!r}. Expected 'z-y-x' string or length-3 sequence."
        )
    return parsed


def resolve_affinity_offsets_from_kwargs(kwargs: dict[str, Any]) -> list[tuple[int, int, int]]:
    """Resolve configured affinity offsets, including the 6-channel long-range form."""
    long_range = kwargs.get("long_range", None)
    if long_range is not None:
        long_range = int(long_range)
        return [
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (long_range, 0, 0),
            (0, long_range, 0),
            (0, 0, long_range),
        ]

    offsets = kwargs.get("offsets", None)
    if offsets is None or len(offsets) == 0:
        offsets = ["1-0-0", "0-1-0", "0-0-1"]
    return parse_affinity_offsets(offsets)


def resolve_affinity_mode_from_cfg(cfg: Any) -> Optional[str]:
    """Return the configured affinity mode, or ``None`` when no affinity target exists."""
    data_cfg = getattr(cfg, "data", None)
    label_cfg = getattr(data_cfg, "label_transform", None) if data_cfg is not None else None
    if label_cfg is None:
        return None

    modes: list[str] = []
    for task in _task_entries(getattr(label_cfg, "targets", None)):
        if _task_name(task) != "affinity":
            continue
        kwargs = _task_kwargs(task)
        modes.append(normalize_affinity_mode(kwargs.get("affinity_mode")))

    if not modes:
        return None
    unique_modes = sorted(set(modes))
    if len(unique_modes) != 1:
        raise ValueError(
            f"Mixed affinity_mode values are not supported in one label stack: {unique_modes}"
        )
    return unique_modes[0]


def _resolve_stacked_label_layout(
    cfg: Any,
) -> tuple[int, list[tuple[tuple[int, int], list[tuple[int, int, int]]]]]:
    """Return the total stacked width and affinity channel groups."""
    data_cfg = getattr(cfg, "data", None)
    label_cfg = getattr(data_cfg, "label_transform", None) if data_cfg is not None else None
    if label_cfg is None:
        return 0, []

    targets = getattr(label_cfg, "targets", None)
    stack_outputs = bool(getattr(label_cfg, "stack_outputs", True))

    def _task_channels(name: Optional[str], kwargs: dict[str, Any]) -> int:
        if name == "affinity":
            return len(resolve_affinity_offsets_from_kwargs(kwargs))
        if name == "polarity":
            return 1 if bool(kwargs.get("exclusive", False)) else 3
        return 1

    groups: list[tuple[tuple[int, int], list[tuple[int, int, int]]]] = []
    if targets is None or not stack_outputs:
        return 0, groups

    task_entries = _task_entries(targets)
    if not task_entries:
        return 0, groups

    channel_start = 0
    for task in task_entries:
        name = _task_name(task)
        kwargs = _task_kwargs(task)
        num_channels = _task_channels(name, kwargs)
        if name == "affinity":
            parsed_offsets = resolve_affinity_offsets_from_kwargs(kwargs)
            groups.append(((channel_start, channel_start + num_channels), parsed_offsets))
        channel_start += num_channels

    return channel_start, groups


def resolve_affinity_channel_groups_from_cfg(
    cfg: Any,
) -> list[tuple[tuple[int, int], list[tuple[int, int, int]]]]:
    """Resolve stacked label channel ranges for configured affinity tasks."""
    _total_channels, groups = _resolve_stacked_label_layout(cfg)
    return groups


def resolve_stacked_label_channel_count(cfg: Any) -> int:
    """Return the total number of channels in the configured stacked label tensor."""
    total_channels, _groups = _resolve_stacked_label_layout(cfg)
    return total_channels


def resolve_affinity_offsets_for_channel_slice(
    cfg: Any,
    *,
    num_channels: int,
    channel_slice: Optional[int | str],
) -> Optional[list[tuple[int, int, int]]]:
    """Return affinity offsets for a selected stacked-label channel slice, if applicable."""
    groups = resolve_affinity_channel_groups_from_cfg(cfg)
    if not groups:
        return None

    if channel_slice is None:
        if len(groups) == 1:
            (start, end), offsets = groups[0]
            if start == 0 and end == num_channels:
                return list(offsets)
        return None

    start_idx, end_idx = resolve_channel_range(
        channel_slice,
        num_channels=num_channels,
        context="affinity channel slice",
    )
    for (group_start, group_end), offsets in groups:
        if start_idx < group_start or end_idx > group_end:
            continue
        rel_start = start_idx - group_start
        rel_end = end_idx - group_start
        return list(offsets[rel_start:rel_end])
    return None


def compute_affinity_crop_pad(
    offsets: Sequence[tuple[int, int, int]],
    *,
    affinity_mode: str = "deepem",
) -> tuple[tuple[int, int], ...]:
    """Return asymmetric valid-region crop pads for the given offsets."""
    if not offsets:
        return ()

    mode = normalize_affinity_mode(affinity_mode)
    ndim = len(offsets[0])
    leading = [0] * ndim
    trailing = [0] * ndim
    for offset in offsets:
        if len(offset) != ndim:
            raise ValueError(f"Mixed affinity offset dimensions are not supported: {offsets!r}")
        for axis, value in enumerate(offset):
            value = int(value)
            if mode == "deepem":
                leading[axis] = max(leading[axis], max(value, 0))
                trailing[axis] = max(trailing[axis], max(-value, 0))
            else:
                leading[axis] = max(leading[axis], max(-value, 0))
                trailing[axis] = max(trailing[axis], max(value, 0))
    return tuple((leading[axis], trailing[axis]) for axis in range(ndim))


def crop_spatial_by_pad(
    data: np.ndarray | torch.Tensor,
    crop_pad: Sequence[tuple[int, int]],
    *,
    item_name: str = "data",
) -> np.ndarray | torch.Tensor:
    """Crop asymmetric borders from the last spatial axes."""
    if not crop_pad:
        return data
    if data.ndim < len(crop_pad):
        raise ValueError(
            f"Cannot crop {item_name}: rank {data.ndim} is smaller than crop rank {len(crop_pad)}"
        )

    slices = [slice(None)] * data.ndim
    spatial_shape = tuple(int(v) for v in data.shape[-len(crop_pad) :])
    for spatial_idx, (before, after) in enumerate(crop_pad):
        dim_size = spatial_shape[spatial_idx]
        if before < 0 or after < 0:
            raise ValueError(f"Crop pad must be non-negative for {item_name}, got {crop_pad}")
        if before + after >= dim_size:
            raise ValueError(
                f"Cannot crop {item_name}: crop pad {tuple(crop_pad)} "
                f"is too large for shape {tuple(data.shape)}"
            )
        axis = data.ndim - len(crop_pad) + spatial_idx
        end = dim_size - after if after > 0 else dim_size
        slices[axis] = slice(before, end)
    return data[tuple(slices)]


def crop_spatial_by_offsets(
    data: np.ndarray | torch.Tensor,
    offsets: Sequence[tuple[int, int, int]],
    *,
    affinity_mode: str = "deepem",
    item_name: str = "data",
) -> np.ndarray | torch.Tensor:
    """Crop to the common valid spatial region across affinity offsets."""
    crop_pad = compute_affinity_crop_pad(offsets, affinity_mode=affinity_mode)
    return crop_spatial_by_pad(data, crop_pad, item_name=item_name)


def _source_destination_slices(
    offset: Sequence[int],
) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    src_slice: list[slice] = []
    dst_slice: list[slice] = []
    for value in offset:
        value = int(value)
        if value > 0:
            src_slice.append(slice(None, -value))
            dst_slice.append(slice(value, None))
        elif value < 0:
            src_slice.append(slice(-value, None))
            dst_slice.append(slice(None, value))
        else:
            src_slice.append(slice(None))
            dst_slice.append(slice(None))
    return tuple(src_slice), tuple(dst_slice)


def _storage_slice_for_offset(offset: Sequence[int], affinity_mode: str) -> tuple[slice, ...]:
    src_slice, dst_slice = _source_destination_slices(offset)
    return dst_slice if normalize_affinity_mode(affinity_mode) == "deepem" else src_slice


def compute_affinity_valid_mask(
    offsets: Sequence[tuple[int, int, int]],
    spatial_shape: Sequence[int],
    *,
    affinity_mode: str = "deepem",
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build per-channel valid mask for affinity offsets.

    For each channel *i* with offset ``(dz, dy, dx)``, the valid region is
    where both source and destination voxels exist.  ``deepem`` stores that
    edge at the destination voxel; ``banis`` stores it at the source voxel.
    Voxels outside the selected convention's valid region are set to 0.

    Args:
        offsets: Parsed offsets, each a 3-tuple ``(dz, dy, dx)``.
        spatial_shape: ``(D, H, W)`` of the prediction / target.
        affinity_mode: ``deepem`` for destination-index targets or ``banis``
            for source-index targets.
        device: Torch device for the returned tensor.

    Returns:
        Bool tensor of shape ``(len(offsets), D, H, W)`` with True in valid
        positions and False elsewhere.
    """
    mode = normalize_affinity_mode(affinity_mode)
    num_channels = len(offsets)
    import torch

    mask = torch.zeros(num_channels, *spatial_shape, device=device, dtype=torch.bool)

    for i, offset in enumerate(offsets):
        if all(int(value) == 0 for value in offset):
            mask[i] = True
            continue

        mask[i][_storage_slice_for_offset(offset, mode)] = True

    return mask


def seg_to_affinity(
    seg: np.ndarray,
    offsets: Optional[Sequence[str | tuple[int, int, int]]] = None,
    long_range: Optional[int] = None,
    affinity_mode: str = "deepem",
    semantic: bool = False,
) -> AffinityTarget:
    """
    Compute affinity maps from segmentation.

    ``deepem`` stores each edge at the destination voxel. ``banis`` stores
    each edge at the source voxel and follows ``lib/banis`` target semantics.
    Edges outside the valid source/destination region, or touching ``seg == -1``
    unlabeled voxels, are marked invalid in the returned mask.

    Axis convention: this function operates positionally on the input array's
    spatial dimensions — offset ``(a, b, c)`` shifts along ``seg`` axes 0, 1, 2
    in that order, regardless of whether callers label them ZYX or XYZ. The
    user is responsible for keeping the disk layout, label-target generation,
    and decoder expectations on the same axis convention. Your ``lib/banis``
    setup stores zarr volumes XYZ and reads them without a spatial transpose,
    so axis 0 = X here, matching BANIS's ``comp_affinities``.

    Args:
        seg: Segmentation array, ``0`` is background. Spatial shape ``(A0, A1, A2)``
             where the meaning of each axis is set by the caller's convention.
        offsets: List of ``"a-b-c"`` strings or 3-tuples; each defines one
                 affinity channel as a shift ``(da0, da1, da2)`` along the
                 input's axes 0, 1, 2.
        long_range: When set, returns a 6-channel output:
                    - Channels 0-2: short-range (offset 1) along axes 0, 1, 2
                    - Channels 3-5: long-range (offset ``long_range``) along
                      axes 0, 1, 2
        affinity_mode: ``deepem`` or ``banis``.
        semantic: Treat ``seg`` as a semantic foreground mask rather than an
                  instance map — every positive value is collapsed to one ID
                  (``-1`` still means unlabeled). For unit offsets this is
                  exactly the instance affinity, because two 6-adjacent
                  foreground voxels are always the same object.

                  **A semantic mask can never yield LONG-RANGE affinity.** At
                  offset > 1 the target asks "are these two voxels the same
                  object", and a mask cannot answer it — two foreground voxels
                  10 apart routinely belong to different cells, so every
                  cross-cell pair would be labelled connected. There is no
                  approximation available and no flag to loosen this; if you
                  need the 6-channel banis+ target, you need real instance
                  labels. Non-unit offsets therefore raise rather than emit a
                  silently wrong target.

    Returns:
        :class:`AffinityTarget` carrying ``values`` (bool) and ``mask`` (bool),
        each of shape ``(num_channels, A0, A1, A2)``. The two ``affinity_mode``s
        differ only in the edge-storage convention; the masking machinery is
        identical, mirroring ``lib/banis``'s ``loss_mask`` and ``lib/DeepEM``'s
        ``affinity_mask`` / valid-crop semantics.
    """
    mode = normalize_affinity_mode(affinity_mode)
    parsed_offsets = resolve_affinity_offsets_from_kwargs(
        {"offsets": offsets, "long_range": long_range}
    )
    if semantic:
        non_unit = [o for o in parsed_offsets if sum(abs(v) for v in o) > 1]
        if non_unit:
            raise ValueError(
                "semantic=True supports unit offsets only; got "
                f"{['-'.join(map(str, o)) for o in non_unit]}. Long-range affinity "
                "cannot be recovered from a semantic mask — two foreground voxels "
                "that far apart may be different objects."
            )
        seg = np.where(seg > 0, 1, seg)  # collapse IDs, keep 0 background and -1 ignore

    num_channels = len(parsed_offsets)
    values = np.zeros((num_channels, *seg.shape), dtype=bool)
    mask = np.zeros((num_channels, *seg.shape), dtype=bool)

    seg_cmp = seg
    if seg.size > 0 and np.issubdtype(seg.dtype, np.unsignedinteger):
        has_ignore = False
    elif seg.size > 0 and np.issubdtype(seg.dtype, np.integer):
        lo = int(seg.min())
        hi = int(seg.max())
        has_ignore = lo <= -1 and bool((seg == -1).any())
        # Narrowing to int16 doubles AVX2 comparison width across many affinity offsets.
        if seg.itemsize > 2 and num_channels >= 6 and -32768 <= lo and hi <= 32767:
            seg_cmp = seg.astype(np.int16)
    else:
        has_ignore = bool((seg == -1).any())

    fg = seg_cmp > 0
    labeled_mask = (seg_cmp != -1) if has_ignore else None

    for i, offset in enumerate(parsed_offsets):
        if all(value == 0 for value in offset):
            values[i] = fg
            if has_ignore:
                assert labeled_mask is not None
                mask[i] = labeled_mask
            else:
                mask[i] = True
            continue

        src_slice, dst_slice = _source_destination_slices(offset)
        storage_slice = dst_slice if mode == "deepem" else src_slice
        values[i][storage_slice] = (seg_cmp[src_slice] == seg_cmp[dst_slice]) & fg[storage_slice]
        if has_ignore:
            assert labeled_mask is not None
            mask[i][storage_slice] = labeled_mask[src_slice] & labeled_mask[dst_slice]
        else:
            mask[i][storage_slice] = True

    return AffinityTarget(values=values, mask=mask, affinity_mode=mode)


def local_caliber(
    seg: np.ndarray,
    resolution: Sequence[float] = (1.0, 1.0, 1.0),
    medial_window: int = 5,
) -> np.ndarray:
    """Half-thickness of the process each foreground voxel belongs to.

    NOT the same thing as ``distance_transform_edt(seg > 0)``. That EDT is how
    far a voxel sits below the nearest membrane, so it is small both inside a
    genuinely thin neurite AND just under the membrane of a thick one. Measured
    on a microscopy 256^3 crop, 76.8% of the voxels with EDT < 27 nm actually live in
    processes whose caliber exceeds 72 nm, and their median true caliber is
    120 nm (``corr(edt, caliber) = 0.56``). Anything that means to say "this
    process is thin" and reaches for the raw EDT is measuring the wrong thing.

    Caliber is a property of the process, not of the voxel's depth, so it must be
    read off the medial axis and propagated outward: approximate the medial axis
    by the local maxima of the boundary EDT, then give every foreground voxel the
    EDT value of its nearest medial point.

    Args:
        seg: Instance segmentation, ``0`` background. Spatial shape ``(A0, A1, A2)``.
        resolution: Physical voxel size per array axis; the returned caliber is in
            those units.
        medial_window: Window (in voxels) for the local-maximum ridge detection.
            Larger keeps only stronger ridges.

    Returns:
        ``float32`` array shaped like ``seg``; ``0`` outside the foreground.
    """
    from scipy import ndimage as ndi

    sampling = tuple(float(value) for value in resolution)
    foreground = seg > 0
    edt = ndi.distance_transform_edt(foreground, sampling=sampling).astype(np.float32)
    if not foreground.any():
        return edt

    medial = foreground & (edt >= ndi.maximum_filter(edt, size=medial_window) - 1e-6)
    if not medial.any():  # degenerate crop: fall back to the raw EDT
        return edt
    _, idx = ndi.distance_transform_edt(~medial, sampling=sampling, return_indices=True)
    caliber = edt[tuple(idx)]
    return np.where(foreground, caliber, 0.0).astype(np.float32)


def seg_to_thin_affinity_weight(
    seg: np.ndarray,
    offsets: Optional[Sequence[str | tuple[int, int, int]]] = None,
    long_range: Optional[int] = None,
    affinity_mode: str = "banis",
    resolution: Sequence[float] = (1.0, 1.0, 1.0),
    radius_ref: float = 8.0,
    max_weight: float = 4.0,
    include_negative: bool = False,
    medial_window: int = 5,
) -> np.ndarray:
    """Per-edge affinity loss weight that upweights TRUE edges on thin processes.

    Motivation (measured on a reference volume):
    the predicted affinity on genuine same-instance edges falls with the local
    caliber of the process -- median 0.52 below 27 nm, then 0.62, 0.67, 0.74 above
    72 nm -- while the affinity on cross-instance edges is flat at 0.36 (p95 0.51)
    at *every* caliber. The decoder applies one global threshold, so the threshold
    that is safe against cross-instance edges (0.70) sits above the same-instance
    median of every caliber band below 72 nm, and a quarter of the GT skeleton
    falls out of the segmentation even though the model put 0.63 affinity on it.

    Class-balanced BCE has no reason to fix this: thin edges are a minority of
    voxels but carry most of the *skeleton length* that ERL scores, so the model
    is free to hedge on them. This target restores the balance by weighting each
    same-instance edge by how thin its process is::

        w = 1 + (max_weight - 1) * clip((radius_ref - r) / radius_ref, 0, 1)

    with ``r`` the LOCAL CALIBER at the edge's storage voxel -- see
    :func:`local_caliber`, and note it is deliberately NOT the raw boundary EDT,
    which conflates a thin neurite with the skin of a thick one (76.8% of the
    voxels with EDT < 27 nm sit in processes wider than 72 nm). Cross-instance
    edges keep weight 1 (unless ``include_negative``), so the pressure is
    one-sided: it raises confidence on true thin continuations without teaching
    the model to connect across a membrane.

    Feed the result to ``PerChannelBCEWithLogitsLoss`` through the loss term's
    ``mask_slice``; the orchestrator multiplies it into the affinity valid mask.

    Args:
        seg: Instance segmentation, ``0`` background, ``-1`` unlabeled. Spatial
            shape ``(A0, A1, A2)``; as in :func:`seg_to_affinity` the axis meaning
            follows the caller's convention (BANIS-layout NISB volumes are
            ``(X, Y, Z)``).
        offsets: Affinity offsets; must match the affinity target this weight is
            paired with so channel ``c`` weights the same edge.
        long_range: Long-range shorthand, as in :func:`seg_to_affinity`.
        affinity_mode: ``deepem`` or ``banis``; must match the paired affinity.
        resolution: Physical voxel size along axes 0, 1, 2, in the same unit as
            ``radius_ref``. Defaults to voxel units.
        radius_ref: Caliber at and above which the weight is 1.
        max_weight: Weight at zero caliber.
        medial_window: Ridge-detection window passed to :func:`local_caliber`.
        include_negative: Also weight cross-instance edges by caliber. Off by
            default -- the measured deficit is one-sided.

    Returns:
        ``float32`` array of shape ``(num_channels, A0, A1, A2)`` with values in
        ``[1, max_weight]``.
    """

    if max_weight < 1.0:
        raise ValueError(f"max_weight must be >= 1, got {max_weight}.")
    if radius_ref <= 0:
        raise ValueError(f"radius_ref must be > 0, got {radius_ref}.")

    mode = normalize_affinity_mode(affinity_mode)
    parsed_offsets = resolve_affinity_offsets_from_kwargs(
        {"offsets": offsets, "long_range": long_range}
    )
    sampling = tuple(float(value) for value in resolution)
    if len(sampling) != seg.ndim:
        raise ValueError(
            f"resolution length {len(sampling)} != seg ndim {seg.ndim}; resolution "
            "must give one spacing per spatial axis."
        )

    caliber = local_caliber(seg, resolution=sampling, medial_window=medial_window)
    thin = np.clip((float(radius_ref) - caliber) / float(radius_ref), 0.0, 1.0)
    voxel_weight = 1.0 + (float(max_weight) - 1.0) * thin

    weights = np.ones((len(parsed_offsets), *seg.shape), dtype=np.float32)
    for i, offset in enumerate(parsed_offsets):
        if all(value == 0 for value in offset):
            weights[i] = voxel_weight if include_negative else np.where(seg > 0, voxel_weight, 1.0)
            continue

        src_slice, dst_slice = _source_destination_slices(offset)
        storage_slice = dst_slice if mode == "deepem" else src_slice
        w = voxel_weight[storage_slice]
        if not include_negative:
            same = (seg[src_slice] == seg[dst_slice]) & (seg[storage_slice] > 0)
            w = np.where(same, w, 1.0)
        weights[i][storage_slice] = w
    return weights
