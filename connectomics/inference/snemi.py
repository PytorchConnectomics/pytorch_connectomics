"""Sliding-window inference for the SNEMI3D XY E1 recipe."""

from __future__ import annotations

import numpy as np
import torch

from ..data.datasets.split import normalize_numpy_pad_mode
from ..data.processing import affinity
from .tta import TTAPredictor
from .window import build_sliding_inferer


def _normalize_windows(x: torch.Tensor) -> torch.Tensor:
    """Normalize each raw window separately, mapping constant windows to zero."""
    lo = x.amin(dim=(1, 2, 3, 4), keepdim=True)
    span = x.amax(dim=(1, 2, 3, 4), keepdim=True) - lo
    return torch.where(span > 1e-8, (x - lo) / span.clamp_min(1e-8), 0.0)


class _EndpointPredictor(TTAPredictor):
    """Blend a logit only when its window contains both endpoints of the edge."""

    def __init__(self, cfg, model, offsets):
        roi = cfg.inference.window.window_size
        self.mask = affinity.compute_affinity_valid_mask(offsets, roi).float()
        self.coverage = None
        self.coverage_key = None

        def forward(patches):
            raw = model(_normalize_windows(patches))
            return raw * self.mask.to(raw)

        super().__init__(cfg, build_sliding_inferer(cfg), forward)

    def _run_network(self, images, *, channel_indexer=None, **kwargs):
        # Let PyTC handle the offset permutation for each rotated or flipped view.
        logits = super()._run_network(images, channel_indexer=channel_indexer, **kwargs)
        key = (images.shape[2:], channel_indexer)
        if key != self.coverage_key:
            selected = self.mask if channel_indexer is None else self.mask[channel_indexer]

            def valid_windows(patches):
                return selected.to(patches.device).expand(len(patches), *selected.shape)

            self.coverage = self.sliding_inferer(inputs=images, network=valid_windows)
            self.coverage_key = key
        # Both fields have the same bump weights. Divide before activation and TTA.
        coverage = self.coverage.to(logits)
        return torch.where(coverage > 0, logits / coverage.clamp_min(1e-30), 0.0)


@torch.inference_mode()
def predict_snemi(cfg, model: torch.nn.Module, volume: np.ndarray) -> np.ndarray:
    """Return X1, Y1, Z1, X3, Y3, Z3 probabilities on the original ZYX field."""
    if volume.ndim != 3 or volume.dtype != np.uint8:
        raise ValueError("SNEMI input must be a uint8 ZYX volume")
    groups = affinity.resolve_affinity_channel_groups_from_cfg(cfg)
    if len(groups) != 1 or affinity.resolve_affinity_mode_from_cfg(cfg) != "deepem":
        raise ValueError("SNEMI requires one DeepEM affinity target")
    ((_, offsets),) = groups
    selected = [offsets[i] for i in cfg.inference.model.select_channel]
    if selected != [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, 3), (0, 3, 0), (3, 0, 0)]:
        raise ValueError("Expected X1, Y1, Z1, X3, Y3, Z3 affinities in that order")

    transform = cfg.data.data_transform
    pad = [(n, n) for n in transform.pad_size]
    padded = np.pad(
        volume.astype(np.float32), pad, mode=normalize_numpy_pad_mode(transform.pad_mode)
    )
    predictor = _EndpointPredictor(cfg, model, offsets)
    result = predictor.predict(torch.from_numpy(padded)[None, None])[0]
    # Removing the symmetric input halo combines the configured crop and the
    # leading DeepEM crop. Remove edges whose other endpoint was in the halo.
    field = tuple(slice(lo, lo + n) for (lo, _), n in zip(pad, volume.shape))
    valid = affinity.compute_affinity_valid_mask(selected, volume.shape)
    return (result[(slice(None), *field)].cpu() * valid).numpy()
