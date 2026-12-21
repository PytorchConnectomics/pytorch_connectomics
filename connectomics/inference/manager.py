"""
Inference utilities for PyTorch Connectomics.

This orchestrator wires together sliding-window inference and TTA. Decoding and
evaluation are separate stages.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig

from ..config import Config
from ..models.memory_format import apply_channels_last_3d
from .tta import TTAPredictor
from .window import build_sliding_inferer, is_2d_inference_mode

logger = logging.getLogger(__name__)


class InferenceManager:
    """Manager for inference operations including sliding window and TTA."""

    def __init__(
        self,
        cfg: Config | DictConfig,
        model: nn.Module,
        forward_fn: Callable,
    ):
        self.cfg = cfg
        self.model = model
        if getattr(getattr(cfg, "model", None), "channels_last_3d", False):
            apply_channels_last_3d(self.model)
        self.forward_fn = forward_fn

        if is_2d_inference_mode(cfg):
            self.sliding_inferer = None
            logger.warning(
                "Sliding-window inference disabled for 2D models with do_2d=True. "
                "Using direct inference instead."
            )
        else:
            self.sliding_inferer = build_sliding_inferer(cfg)

        self.tta = TTAPredictor(
            cfg=cfg, sliding_inferer=self.sliding_inferer, forward_fn=self.forward_fn
        )

    def predict_with_tta(
        self,
        images: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        mask_align_to_image: bool = False,
        requested_head: Optional[str] = None,
    ) -> torch.Tensor:
        """Run prediction with optional TTA and sliding window."""
        return self.tta.predict(
            images,
            mask=mask,
            mask_align_to_image=mask_align_to_image,
            requested_head=requested_head,
        )

    def predict_named_heads_with_tta(
        self,
        images: torch.Tensor,
        heads: list[str],
        mask: Optional[torch.Tensor] = None,
        mask_align_to_image: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Predict every requested head and return a mapping of tensors.

        Direct inference shares the network forwards between the heads; see
        ``TTAPredictor.predict_heads``.
        """
        predictions = self.tta.predict_heads(
            images,
            heads,
            mask=mask,
            mask_align_to_image=mask_align_to_image,
        )
        return dict(zip(heads, predictions))

    def is_distributed_tta_sharding_enabled(self) -> bool:
        """Return whether distributed TTA sharding is active for this process."""
        return self.tta.is_distributed_sharding_enabled()

    def is_distributed_window_sharding_enabled(self) -> bool:
        """Return whether lazy sliding-window sharding is active for this process.

        Gated on (a) ``inference.window.distributed_sharding=True``,
        (b) DDP active with ``world_size > 1``, and (c) the data path being
        lazy (``data.dataloader.use_lazy_zarr`` or ``use_lazy_h5``). Eager
        test data must never trip this gate; otherwise ranks would skip
        postprocessing without ever having reduced an accumulator.
        """
        sliding_cfg = getattr(getattr(self.cfg, "inference", None), "window", None)
        if sliding_cfg is None:
            return False
        dataloader_cfg = getattr(getattr(self.cfg, "data", None), "dataloader", None)
        is_lazy = bool(
            getattr(dataloader_cfg, "use_lazy_zarr", False)
            or getattr(dataloader_cfg, "use_lazy_h5", False)
        )
        is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        world_size = torch.distributed.get_world_size() if is_dist else 1
        return bool(
            is_lazy
            and getattr(sliding_cfg, "distributed_sharding", False)
            and is_dist
            and world_size > 1
        )

    def should_skip_postprocess_on_rank(self) -> bool:
        """Return True on ranks that only contributed a distributed inference shard."""
        if self.tta.should_skip_postprocess_on_rank():
            return True
        if self.is_distributed_window_sharding_enabled():
            return torch.distributed.get_rank() != 0
        return False


__all__ = ["InferenceManager"]
