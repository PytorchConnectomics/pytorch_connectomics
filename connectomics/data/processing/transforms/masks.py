"""Mask and label-manipulation transforms."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from connectomics.utils.dependencies import require_optional_packages
from connectomics.utils.transforms import (
    KeysCollection,
    MapTransform,
    ensure_tuple_rep,
)

from ..segment import seg_selection
from ..target import seg_erosion_dilation, seg_to_binary, seg_to_instance_bd

__all__ = [
    "SegToBinaryMaskd",
    "SegToInstanceBoundaryMaskd",
    "SegErosiond",
    "SegDilationd",
    "SegErosionInstanced",
    "RelabelConnectedComponentsd",
    "LeadingSpatialCropd",
    "SegSelectiond",
]


class SegToBinaryMaskd(MapTransform):
    """Convert segmentation to binary mask using MapTransform.

    Args:
        keys: Keys to transform
        segment_id: List of segment IDs to include as foreground.
                   Empty list [] means all non-zero labels (default).
                   E.g., [1, 2, 3] to select specific segments.
        allow_missing_keys: Whether to allow missing keys
    """

    def __init__(
        self,
        keys: KeysCollection,
        segment_id: Sequence[int] = (),
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.segment_id = segment_id

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                d[key] = seg_to_binary(d[key], self.segment_id)
        return d


class SegToInstanceBoundaryMaskd(MapTransform):
    """Convert segmentation to instance boundary mask using MapTransform.

    Args:
        keys: Keys to transform
        thickness: Thickness of the boundary (half-size of dilation struct) (default: 1)
        edge_mode: Edge detection mode - "all", "seg-all", or "seg-no-bg" (default: "seg-all")
        mode: '2d' for slice-by-slice or '3d' for full 3D boundary detection (default: '3d')
        allow_missing_keys: Whether to allow missing keys
    """

    def __init__(
        self,
        keys: KeysCollection,
        thickness: int = 1,
        edge_mode: str = "seg-all",
        mode: str = "3d",
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        if thickness != 1:
            require_optional_packages(type(self).__name__, [("scipy", "scipy")])
        self.thickness = thickness
        self.edge_mode = edge_mode
        self.mode = mode

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                label = d[key]
                if isinstance(label, torch.Tensor):
                    label = label.detach().cpu().numpy()
                d[key] = seg_to_instance_bd(label, self.thickness, self.edge_mode, self.mode)
        return d


class SegErosiond(MapTransform):
    """Apply morphological erosion to segmentation using MapTransform."""

    def __init__(
        self,
        keys: KeysCollection,
        kernel_size: int = 1,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        require_optional_packages(type(self).__name__, [("skimage", "scikit-image")])
        self.kernel_size = kernel_size

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                d[key] = seg_erosion_dilation(d[key], "erosion", self.kernel_size)
        return d


class SegDilationd(MapTransform):
    """Apply morphological dilation to segmentation using MapTransform."""

    def __init__(
        self,
        keys: KeysCollection,
        kernel_size: int = 1,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        require_optional_packages(type(self).__name__, [("skimage", "scikit-image")])
        self.kernel_size = kernel_size

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                d[key] = seg_erosion_dilation(d[key], "dilation", self.kernel_size)
        return d


class SegErosionInstanced(MapTransform):
    """Erode instance segmentation borders (Kisuk Lee's preprocessing for SNEMI3D).

    Marks voxels at boundaries between different segments as background.
    This is different from standard morphological erosion.
    """

    def __init__(
        self,
        keys: KeysCollection,
        tsz_h: int | Sequence[int] = 1,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.tsz_h = tsz_h

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        from ..segment import seg_erosion_instance

        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                label = d[key]
                restore_channel_dim = label.ndim in (3, 4) and label.shape[0] == 1
                label_for_erosion = label[0] if restore_channel_dim else label
                eroded = seg_erosion_instance(label_for_erosion, self.tsz_h)
                d[key] = eroded[None, ...] if restore_channel_dim else eroded
        return d


class RelabelConnectedComponentsd(MapTransform):
    """Relabel disconnected components inside each crop while preserving unlabeled voxels."""

    def __init__(
        self,
        keys: KeysCollection,
        connectivity: int = 6,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.connectivity = int(connectivity)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        try:
            import cc3d
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ModuleNotFoundError(
                "relabel_connected_components requires cc3d. Install connected-components-3d."
            ) from exc

        d = dict(data)
        for key in self.key_iterator(d):
            if key not in d:
                continue

            label = d[key]
            label_np = label.detach().cpu().numpy() if isinstance(label, torch.Tensor) else label
            label_np = np.asarray(label_np)
            restore_channel_dim = label_np.ndim == 4 and label_np.shape[0] == 1
            seg = label_np[0] if restore_channel_dim else label_np
            if seg.ndim != 3:
                raise ValueError(
                    "RelabelConnectedComponentsd expects a 3D label crop "
                    f"with optional singleton channel dim, got {tuple(label_np.shape)}"
                )

            invalid = seg == -1
            relabeled = cc3d.connected_components(
                seg,
                connectivity=self.connectivity,
                out_dtype=np.uint32,
            ).astype(np.int32)
            relabeled[invalid] = -1
            d[key] = relabeled[None, ...] if restore_channel_dim else relabeled
        return d


class LeadingSpatialCropd:
    """Crop arrays/tensors to ``roi_size`` starting at ``roi_start`` per spatial axis.

    Defaults ``roi_start`` to all zeros, preserving the legacy "crop from the
    low-index corner" behavior. Pass a non-zero ``roi_start`` to crop a window
    that has been extended on its leading side (asymmetric ``target_context``).
    """

    def __init__(
        self,
        roi_size: Sequence[int],
        roi_start: Optional[Sequence[int]] = None,
        keys: Optional[Sequence[str]] = None,
        allow_missing_keys: bool = True,
    ) -> None:
        self.roi_size = tuple(int(v) for v in roi_size)
        if roi_start is None:
            self.roi_start = tuple(0 for _ in self.roi_size)
        else:
            self.roi_start = tuple(int(v) for v in roi_start)
            if len(self.roi_start) != len(self.roi_size):
                raise ValueError(
                    f"roi_start {roi_start} must have the same length as roi_size {roi_size}."
                )
        self.keys = tuple(keys) if keys is not None else None
        self.allow_missing_keys = allow_missing_keys

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        keys = self.keys if self.keys is not None else tuple(d.keys())
        spatial_ndim = len(self.roi_size)

        for key in keys:
            if key not in d:
                if not self.allow_missing_keys:
                    raise KeyError(key)
                continue

            value = d[key]
            ndim = getattr(value, "ndim", None)
            if ndim is None or int(ndim) < spatial_ndim:
                continue

            spatial_shape = tuple(int(v) for v in value.shape[-spatial_ndim:])
            already_target = all(spatial_shape[i] == self.roi_size[i] for i in range(spatial_ndim))
            if already_target and all(s == 0 for s in self.roi_start):
                continue

            slices = [slice(None)] * int(ndim)
            first_spatial_axis = int(ndim) - spatial_ndim
            for axis_offset in range(spatial_ndim):
                start = self.roi_start[axis_offset]
                size = self.roi_size[axis_offset]
                slices[first_spatial_axis + axis_offset] = slice(start, start + size)
            d[key] = value[tuple(slices)]

        return d


class SegSelectiond(MapTransform):
    """Select specific segmentation indices using MapTransform.

    This transform selects only the specified label indices from a segmentation,
    renumbering them consecutively starting from 1.
    """

    def __init__(
        self,
        keys: KeysCollection,
        indices: Union[List[int], int],
        allow_missing_keys: bool = False,
    ) -> None:
        """
        Args:
            keys: Keys to be processed from the input dictionary.
            indices: List of label indices to select, or single index.
            allow_missing_keys: Whether to ignore missing keys.
        """
        super().__init__(keys, allow_missing_keys)
        self.indices = (
            ensure_tuple_rep(indices, 1) if not isinstance(indices, (list, tuple)) else indices
        )

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                d[key] = seg_selection(d[key], self.indices)
        return d
