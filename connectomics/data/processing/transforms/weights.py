"""Weight-map transforms."""

from __future__ import annotations

from typing import Any, Dict, Sequence

from connectomics.utils.dependencies import require_optional_packages
from connectomics.utils.transforms import KeysCollection, MapTransform

__all__ = [
    "ComputeBinaryRatioWeightd",
    "ComputeUNet3DWeightd",
]


class ComputeBinaryRatioWeightd(MapTransform):
    """Compute binary ratio weights using MapTransform."""

    def __init__(
        self,
        keys: KeysCollection,
        target_opt: Sequence[str] = ("1",),
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.target_opt = target_opt

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                require_optional_packages(
                    type(self).__name__, [("scipy", "scipy"), ("skimage", "scikit-image")]
                )
                from ..weight import seg_to_weights

                d[key] = seg_to_weights([d[key]], [self.target_opt])[0]
        return d


class ComputeUNet3DWeightd(MapTransform):
    """Compute UNet3D weights using MapTransform."""

    def __init__(
        self,
        keys: KeysCollection,
        target_opt: Sequence[str] = ("1", "1", "5.0", "0.3"),
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.target_opt = target_opt

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                require_optional_packages(
                    type(self).__name__, [("scipy", "scipy"), ("skimage", "scikit-image")]
                )
                from ..weight import seg_to_weights

                d[key] = seg_to_weights([d[key]], [self.target_opt])[0]
        return d
