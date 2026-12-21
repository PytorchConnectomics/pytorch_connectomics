"""
MONAI-native loss functions for PyTorch Connectomics.

This module provides loss function composition using MONAI's native losses,
with additional connectomics-specific loss functions as needed.

Design pattern aligned with the rest of the normalized package layout.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

from ...utils.monai_compat import HAS_MONAI, require_monai

# Import custom connectomics losses
from .embedding import EmbeddingMeanLoss
from .losses import (
    CrossEntropyLossWrapper,
    GANLoss,
    PerChannelBCEWithLogitsLoss,
    ScnpLoss,
    SmoothL1Loss,
    SoftClDiceLoss,
    WeightedBCEWithLogitsLoss,
    WeightedMAELoss,
    WeightedMSELoss,
)
from .malis import MalisLoss
from .metadata import (
    LossMetadata,
    attach_loss_metadata,
    get_loss_metadata,
    get_loss_metadata_for_module,
)

# Import regularization losses
from .regularization import (
    BinaryRegularization,
    ContourDistanceConsistency,
    ForegroundContourConsistency,
    ForegroundDistanceConsistency,
    NonOverlapRegularization,
)
from .stable_softmax import LogitCrossEntropyLoss, stable_softmax


def _stable_softmax_dim1(logits: torch.Tensor) -> torch.Tensor:
    return stable_softmax(logits, dim=1)


if HAS_MONAI:
    # Import MONAI losses
    from monai.losses import (
        DiceCELoss,
        DiceFocalLoss,
        DiceLoss,
        FocalLoss,
        GeneralizedDiceLoss,
        TverskyLoss,
    )

    class _StableDiceCELoss(DiceCELoss):
        """MONAI ``DiceCELoss`` backed by collapse-free softmax and cross-entropy."""

        def __init__(self, *args, softmax: bool = False, other_act=None, **kwargs):
            if softmax and other_act is None:
                softmax = False
                other_act = _stable_softmax_dim1
            super().__init__(*args, softmax=softmax, other_act=other_act, **kwargs)
            orig_ce: Any = self.cross_entropy  # type: ignore[has-type]
            self.cross_entropy = CrossEntropyLossWrapper(
                weight=orig_ce.weight,
                ignore_index=orig_ce.ignore_index,
                reduction=orig_ce.reduction,
                label_smoothing=orig_ce.label_smoothing,
            )


def _get_loss_registry() -> Dict[str, type[nn.Module]]:
    """Return the canonical mapping of loss names to constructors."""
    return {
        **(
            {
                # MONAI Dice variants
                "DiceLoss": DiceLoss,
                "DiceCELoss": _StableDiceCELoss,
                "DiceFocalLoss": DiceFocalLoss,
                "GeneralizedDiceLoss": GeneralizedDiceLoss,
                # MONAI other losses
                "FocalLoss": FocalLoss,
                "TverskyLoss": TverskyLoss,
            }
            if HAS_MONAI
            else {}
        ),
        # PyTorch standard losses (for convenience)
        "BCEWithLogitsLoss": nn.BCEWithLogitsLoss,
        "CrossEntropyLoss": CrossEntropyLossWrapper,  # Collapse-free CE + shape handling
        "LogitCrossEntropyLoss": LogitCrossEntropyLoss,
        "MSELoss": nn.MSELoss,
        "L1Loss": nn.L1Loss,
        "SmoothL1Loss": SmoothL1Loss,
        # Custom connectomics losses
        "WeightedBCEWithLogitsLoss": WeightedBCEWithLogitsLoss,
        "PerChannelBCEWithLogitsLoss": PerChannelBCEWithLogitsLoss,
        "ScnpLoss": ScnpLoss,
        "SoftClDiceLoss": SoftClDiceLoss,
        "WeightedMSELoss": WeightedMSELoss,
        "WeightedMAELoss": WeightedMAELoss,
        "MalisLoss": MalisLoss,
        "EmbeddingMeanLoss": EmbeddingMeanLoss,
        "GANLoss": GANLoss,
        # Regularization losses
        "BinaryRegularization": BinaryRegularization,
        "ForegroundDistanceConsistency": ForegroundDistanceConsistency,
        "ContourDistanceConsistency": ContourDistanceConsistency,
        "ForegroundContourConsistency": ForegroundContourConsistency,
        "NonOverlapRegularization": NonOverlapRegularization,
    }


def create_loss(loss_name: str, **kwargs) -> nn.Module:
    """
    Create a single loss function by name.

    Args:
        loss_name: Name of the loss function
        **kwargs: Loss-specific parameters

    Returns:
        Initialized loss function

    Examples:
        >>> loss = create_loss('DiceLoss', include_background=False)
        >>> loss = create_loss('DiceCELoss', to_onehot_y=True, softmax=True)
        >>> loss = create_loss('FocalLoss', gamma=2.0)
    """
    if loss_name in {
        "DiceCELoss",
        "DiceLoss",
        "DiceFocalLoss",
        "GeneralizedDiceLoss",
        "FocalLoss",
        "TverskyLoss",
    }:
        require_monai(f"Loss {loss_name!r}")
    loss_registry = _get_loss_registry()

    if loss_name not in loss_registry:
        available = list(loss_registry.keys())
        raise ValueError(f"Unknown loss: {loss_name}. Available losses: {available}")

    loss_fn = loss_registry[loss_name](**kwargs)
    return attach_loss_metadata(loss_fn, loss_name)


def list_available_losses() -> List[str]:
    """List all available loss functions."""
    return list(_get_loss_registry().keys())


__all__ = [
    "create_loss",
    "list_available_losses",
    "LossMetadata",
    "get_loss_metadata",
    "get_loss_metadata_for_module",
]
