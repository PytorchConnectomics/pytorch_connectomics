"""PyTorch losses and regularization for connectomics."""

# Main factory functions (recommended interface)
from .build import (
    create_loss,
    list_available_losses,
)

# Connectomics-specific losses (for direct use if needed)
from .losses import (
    GANLoss,
    SoftClDiceLoss,
    WeightedMAELoss,
    WeightedMSELoss,
)
from .metadata import LossMetadata, get_loss_metadata, get_loss_metadata_for_module

# Regularization losses
from .regularization import (
    BinaryRegularization,
    ContourDistanceConsistency,
    ForegroundContourConsistency,
    ForegroundDistanceConsistency,
    NonOverlapRegularization,
)
from .stable_softmax import (
    LogitCrossEntropyLoss,
    stable_cross_entropy,
    stable_cross_entropy_with_logits,
    stable_log_softmax,
    stable_softmax,
)

__all__ = [
    # Factory functions (primary interface)
    "create_loss",
    # Utility
    "list_available_losses",
    "LossMetadata",
    "get_loss_metadata",
    "get_loss_metadata_for_module",
    # Custom losses
    "GANLoss",
    "LogitCrossEntropyLoss",
    "SoftClDiceLoss",
    "WeightedMAELoss",
    "WeightedMSELoss",
    # Stable softmax / cross-entropy primitives
    "stable_cross_entropy",
    "stable_cross_entropy_with_logits",
    "stable_log_softmax",
    "stable_softmax",
    # Regularization losses
    "BinaryRegularization",
    "ForegroundDistanceConsistency",
    "ContourDistanceConsistency",
    "ForegroundContourConsistency",
    "NonOverlapRegularization",
]
