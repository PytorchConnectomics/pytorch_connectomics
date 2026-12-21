"""Memory format conversions shared by training and inference."""

import torch
from torch import nn


def apply_channels_last_3d(module: nn.Module) -> nn.Module:
    """Preserve parameter identities and leave mixed-dimensional layers alone."""
    for layer in module.modules():
        if isinstance(layer, (nn.Conv3d, nn.ConvTranspose3d)) and layer.weight.ndim == 5:
            layer.weight.data = layer.weight.data.to(memory_format=torch.channels_last_3d)
    return module


def to_channels_last_3d_if_5d(x: torch.Tensor, enabled: bool) -> torch.Tensor:
    if enabled and x.ndim == 5:
        return x.contiguous(memory_format=torch.channels_last_3d)
    return x
