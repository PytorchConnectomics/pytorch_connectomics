"""
Configurable Residual Symmetric U-Net (RSUNet) for connectomics.

Inspired by pytorch-emvision (Kisuk Lee, MIT) but with modern PyTorch design:
- Single configurable class (not multiple separate functions)
- Support for 2D, 3D, and 2D/3D hybrid convolutions
- Flexible normalization (Batch, Group, Instance, None)
- Flexible activation functions (ReLU, LeakyReLU, PReLU, ELU)
- Configurable downsampling factors (anisotropic/isotropic)
- Deep supervision support
- PyTorch Connectomics interface

Key design principles from EMVision:
- Pre-activation residual blocks (BN→Act→Conv)
- Addition-based skip connections (not concatenation)
- Bilinear upsampling for smooth gradients
- Anisotropic convolutions for EM data (1,2,2) by default
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import functional as F

from .base import ConnectomicsModel
from .registry import register_architecture


class BilinearUp3d(nn.Module):
    """
    Fixed, separable linear interpolation along all three spatial axes.

    The grouped transposed convolution uses zero extension outside the input,
    so constants are preserved in the interior and attenuated at the boundary.
    Factor 1 leaves an axis unchanged; output sizes equal input sizes times factor.
    """

    def __init__(
        self, in_channels: int, out_channels: int, factor: Tuple[int, int, int] = (1, 2, 2)
    ):
        super().__init__()
        if in_channels != out_channels:
            raise ValueError("BilinearUp3d requires in_channels == out_channels")
        if len(factor) != 3 or any(type(f) is not int or f < 1 for f in factor):
            raise ValueError("factor must contain three positive integers")
        self.groups = in_channels
        self.factor = factor
        self.kernel_size = [(2 * f) - (f % 2) for f in self.factor]
        self.padding = [int(math.ceil((f - 1) / 2.0)) for f in factor]
        self.init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv_transpose3d(
            x, self.weight, stride=self.factor, padding=self.padding, groups=self.groups
        )

    def init_weights(self):
        """Initialize the tensor product of three one-dimensional linear kernels."""
        kernels = [
            1 - (torch.arange(size, dtype=torch.float32) - (size - 1) / 2).abs() / factor
            for size, factor in zip(self.kernel_size, self.factor)
        ]
        weight = kernels[0][:, None, None] * kernels[1][None, :, None] * kernels[2][None, None, :]
        weight = weight[None, None].repeat(self.groups, 1, 1, 1, 1)
        self.register_buffer("weight", weight)


class NormAct(nn.Module):
    """Normalization + Activation layer."""

    def __init__(
        self,
        channels: int,
        norm: str = "batch",
        activation: str = "relu",
        num_groups: int = 8,
        **act_kwargs,
    ):
        super().__init__()

        # Normalization
        if norm == "batch":
            self.norm = nn.BatchNorm3d(channels)
        elif norm == "group":
            # Ensure num_groups divides channels
            num_groups = min(num_groups, channels)
            while channels % num_groups != 0:
                num_groups -= 1
            self.norm = nn.GroupNorm(num_groups, channels)
        elif norm == "instance":
            self.norm = nn.InstanceNorm3d(channels)
        elif norm == "none":
            self.norm = nn.Identity()
        else:
            raise ValueError(f"Unknown normalization: {norm}")

        # Activation
        if activation == "relu":
            self.act = nn.ReLU(inplace=True)
        elif activation == "leakyrelu":
            slope = act_kwargs.get("negative_slope", 0.01)
            self.act = nn.LeakyReLU(slope, inplace=True)
        elif activation == "prelu":
            init = act_kwargs.get("init", 0.25)
            self.act = nn.PReLU(init=init)
        elif activation == "elu":
            alpha = act_kwargs.get("alpha", 1.0)
            self.act = nn.ELU(alpha, inplace=True)
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(x))


class ResBlock(nn.Module):
    """
    Residual block with pre-activation design.

    Architecture: x → Norm→Act→Conv → Norm→Act→Conv → (+) → out
                  ↓_____________________________________↑
    """

    def __init__(
        self,
        channels: int,
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        norm: str = "batch",
        activation: str = "relu",
        num_groups: int = 8,
        **act_kwargs,
    ):
        super().__init__()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        padding = tuple(k // 2 for k in kernel_size)

        self.norm_act1 = NormAct(channels, norm, activation, num_groups, **act_kwargs)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size, padding=padding, bias=False)

        self.norm_act2 = NormAct(channels, norm, activation, num_groups, **act_kwargs)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(self.norm_act1(x))
        x = self.conv2(self.norm_act2(x))
        return x + residual


class ConvBlock(nn.Module):
    """
    Convolution block: Pre→Residual(s)→Post

    Pattern from EMVision: provides richer features than single ResBlock.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        norm: str = "batch",
        activation: str = "relu",
        num_groups: int = 8,
        residual_blocks: int = 1,
        **act_kwargs,
    ):
        super().__init__()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        padding = tuple(k // 2 for k in kernel_size)

        # Pre-convolution
        self.pre = nn.Sequential(
            NormAct(in_channels, norm, activation, num_groups, **act_kwargs),
            nn.Conv3d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
        )

        # Residual block
        self.res = ResBlock(out_channels, kernel_size, norm, activation, num_groups, **act_kwargs)
        self.extra_res = nn.Sequential(
            *[
                ResBlock(out_channels, kernel_size, norm, activation, num_groups, **act_kwargs)
                for _ in range(residual_blocks - 1)
            ]
        )

        # Post-convolution
        self.post = nn.Sequential(
            NormAct(out_channels, norm, activation, num_groups, **act_kwargs),
            nn.Conv3d(out_channels, out_channels, kernel_size, padding=padding, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        x = self.res(x)
        x = self.extra_res(x)
        return self.post(x)


class DownBlock(nn.Module):
    """Downsampling block: MaxPool → ConvBlock"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        down_factor: Tuple[int, int, int] = (1, 2, 2),
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        norm: str = "batch",
        activation: str = "relu",
        num_groups: int = 8,
        residual_blocks: int = 1,
        **act_kwargs,
    ):
        super().__init__()
        self.pool = nn.MaxPool3d(down_factor)
        self.conv = ConvBlock(
            in_channels,
            out_channels,
            kernel_size,
            norm,
            activation,
            num_groups,
            residual_blocks,
            **act_kwargs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    """
    Upsampling block with skip connection.

    Uses addition (not concatenation) for efficiency.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        up_factor: Tuple[int, int, int] = (1, 2, 2),
        kernel_size: Union[int, Tuple[int, int, int]] = 3,
        norm: str = "batch",
        activation: str = "relu",
        num_groups: int = 8,
        residual_blocks: int = 1,
        **act_kwargs,
    ):
        super().__init__()

        # Upsampling
        self.up = BilinearUp3d(in_channels, in_channels, factor=up_factor)

        # 1x1 conv to match channels
        self.proj = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)

        # Convolution after skip addition
        self.conv = ConvBlock(
            out_channels,
            out_channels,
            kernel_size,
            norm,
            activation,
            num_groups,
            residual_blocks,
            **act_kwargs,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.proj(x) + skip  # Addition, not concatenation
        return self.conv(x)


class RSUNet(ConnectomicsModel):
    """
    Residual Symmetric U-Net with flexible configuration.

    Features:
    - Configurable depth and channel widths
    - Support for 2D, 3D, and 2D/3D hybrid convolutions
    - Flexible normalization (batch/group/instance/none)
    - Flexible activation (relu/leakyrelu/prelu/elu)
    - Anisotropic or isotropic downsampling
    - Deep supervision support
    - Addition-based skip connections (efficient)

    Args:
        in_channels: Number of input channels
        out_channels: Number of output classes
        width: Channel width at each level (e.g., [16, 32, 64, 128])
        residual_blocks_per_stage: Positive residual-block counts, one per width,
            ordered finest resolution to bottleneck. Decoder stages use the count
            at their matching encoder resolution. None means one block everywhere;
            each block contains two convolutions, between the stage's pre/post convolutions.
        kernel_sizes: Kernel size per level (int or list of tuples)
        down_factors: Downsampling factors per level (anisotropic/isotropic)
        norm: Normalization type ('batch', 'group', 'instance', 'none')
        activation: Activation function ('relu', 'leakyrelu', 'prelu', 'elu')
        num_groups: Number of groups for GroupNorm (default: 8)
        deep_supervision: Enable multi-scale outputs (default: False)
        depth_2d: Number of shallow layers using 2D convolutions (0 = all 3D)
        kernel_2d: Kernel size for 2D layers (e.g., (1, 3, 3))
        **act_kwargs: Additional activation arguments (e.g., negative_slope for LeakyReLU)

    Example:
        # Anisotropic EM data (default)
        model = RSUNet(1, 2, width=[16, 32, 64, 128])

        # Isotropic data
        model = RSUNet(1, 2, width=[16, 32, 64], down_factors=[(2,2,2)] * 2)

        # 2D/3D hybrid
        model = RSUNet(1, 2, width=[16, 32, 64, 128], depth_2d=2, kernel_2d=(1,3,3))

        # With Group Norm and PReLU
        model = RSUNet(1, 2, width=[16, 32, 64], norm='group', activation='prelu', init=0.1)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        width: Optional[List[int]] = None,
        kernel_sizes: Union[int, List[Union[int, Tuple[int, int, int]]]] = 3,
        down_factors: Optional[List[Tuple[int, int, int]]] = None,
        norm: str = "batch",
        activation: str = "relu",
        num_groups: int = 8,
        deep_supervision: bool = False,
        depth_2d: int = 0,
        kernel_2d: Tuple[int, int, int] = (1, 3, 3),
        residual_blocks_per_stage: Optional[List[int]] = None,
        **act_kwargs,
    ):
        super().__init__()

        if width is None:
            width = [16, 32, 64, 128, 256]
        if len(width) <= 1:
            raise ValueError("Need at least 2 levels")
        if residual_blocks_per_stage is None:
            residual_blocks_per_stage = [1] * len(width)
        if len(residual_blocks_per_stage) != len(width):
            raise ValueError("residual_blocks_per_stage must contain one count per width")
        if any(type(count) is not int or count < 1 for count in residual_blocks_per_stage):
            raise ValueError("residual_blocks_per_stage counts must be positive integers")
        self.residual_blocks_per_stage = list(residual_blocks_per_stage)
        self.depth = len(width) - 1
        self.width = width
        self.supports_deep_supervision = deep_supervision
        num_ds_heads = min(4, self.depth)
        self.output_scales = (1 + num_ds_heads) if deep_supervision else 1

        # Default: anisotropic downsampling (1,2,2) for EM data
        if down_factors is None:
            down_factors = [(1, 2, 2)] * self.depth
        if len(down_factors) != self.depth:
            raise ValueError(
                f"down_factors length ({len(down_factors)}) must match depth ({self.depth})"
            )

        # Process kernel sizes
        if isinstance(kernel_sizes, int):
            kernel_sizes = [kernel_sizes] * len(width)
        elif len(kernel_sizes) < len(width):
            kernel_sizes = list(kernel_sizes) + [kernel_sizes[-1]] * (
                len(width) - len(kernel_sizes)
            )

        # Handle 2D/3D hybrid
        if depth_2d > 0:
            for i in range(min(depth_2d, len(kernel_sizes))):
                kernel_sizes[i] = kernel_2d

        # Initial convolution
        self.input_conv = ConvBlock(
            in_channels,
            width[0],
            kernel_sizes[0],
            norm,
            activation,
            num_groups,
            residual_blocks_per_stage[0],
            **act_kwargs,
        )

        # Encoder (downsampling path)
        self.down_blocks = nn.ModuleList()
        for d in range(self.depth):
            self.down_blocks.append(
                DownBlock(
                    width[d],
                    width[d + 1],
                    down_factors[d],
                    kernel_sizes[d + 1],
                    norm,
                    activation,
                    num_groups,
                    residual_blocks_per_stage[d + 1],
                    **act_kwargs,
                )
            )

        # Decoder (upsampling path)
        self.up_blocks = nn.ModuleList()
        for d in reversed(range(self.depth)):
            self.up_blocks.append(
                UpBlock(
                    width[d + 1],
                    width[d],
                    down_factors[d],
                    kernel_sizes[d],
                    norm,
                    activation,
                    num_groups,
                    residual_blocks_per_stage[d],
                    **act_kwargs,
                )
            )

        # Final normalization
        self.final_norm = NormAct(width[0], norm, activation, num_groups, **act_kwargs)

        # Output head
        self.output_head = nn.Conv3d(width[0], out_channels, kernel_size=1)

        # Deep supervision heads ordered from finest supervised scale to coarsest:
        # ds_1 (level 1, 1/2 res) ... ds_k (level k, 1/2^k res), matching
        # ConnectomicsModel, MedNeXtWrapper, and LossOrchestrator expectations.
        if deep_supervision:
            self.ds_heads = nn.ModuleList(
                [
                    nn.Conv3d(width[level_idx], out_channels, kernel_size=1)
                    for level_idx in range(1, num_ds_heads + 1)
                ]
            )

        # Initialize weights
        self.init_weights()

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass.

        Args:
            x: Input tensor (B, C, D, H, W)

        Returns:
            Single tensor or dict with deep supervision outputs
        """
        # Encoder
        x = self.input_conv(x)

        skips = []
        for down in self.down_blocks:
            skips.append(x)
            x = down(x)

        # Collect deep supervision features keyed by resolution level (1..num_ds_heads)
        ds_features: Dict[int, torch.Tensor] = {}

        # Decoder
        for i, up in enumerate(self.up_blocks):
            level_idx = self.depth - i
            if self.supports_deep_supervision and 1 <= level_idx <= len(self.ds_heads):
                ds_features[level_idx] = x

            x = up(x, skips.pop())

        # Final output
        x = self.final_norm(x)
        output = self.output_head(x)

        # Return with or without deep supervision
        if not self.supports_deep_supervision:
            return output

        # Deep supervision outputs: ds_1 (1/2 res) through ds_N (coarsest supervised res)
        # Matches ConnectomicsModel, MedNeXtWrapper, and LossOrchestrator expectations.
        result = {"output": output}
        for level_idx, head in enumerate(self.ds_heads, start=1):
            result[f"ds_{level_idx}"] = head(ds_features[level_idx])

        return result

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Checkpoints saved before the deep-supervision reorder stored ds_heads
        # coarsest-first (ds_heads[0] on width[depth]). Reverse those keys when the
        # first head's input width shows the old order. Undetectable (and left
        # as-is) when the supervised levels all share one width.
        if self.supports_deep_supervision:
            ds_prefix = f"{prefix}ds_heads."
            num_heads = len(self.ds_heads)
            first = state_dict.get(f"{ds_prefix}0.weight")
            if (
                first is not None
                and first.shape[1] == self.width[num_heads]
                and first.shape[1] != self.width[1]
            ):
                legacy = {k: state_dict.pop(k) for k in list(state_dict) if k.startswith(ds_prefix)}
                for key, value in legacy.items():
                    idx, rest = key[len(ds_prefix) :].split(".", 1)
                    state_dict[f"{ds_prefix}{num_heads - 1 - int(idx)}.{rest}"] = value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def init_weights(self):
        """Initialize model weights with Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm3d, nn.GroupNorm, nn.InstanceNorm3d)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


# ============================================================================
# Architecture Registry Builders
# ============================================================================


@register_architecture("rsunet")
def build_rsunet(cfg) -> RSUNet:
    """
    Build RSUNet from OmegaConf config.

    Config example:
        model:
          architecture: rsunet
          in_channels: 1
          out_channels: 2
          rsunet:
            width: [16, 32, 64, 128]
            norm: batch
            activation: relu
            num_groups: 8
            down_factors: [[1,2,2], [1,2,2], [1,2,2]]
          loss:
            deep_supervision: false    # Enable multi-scale outputs
            depth_2d: 0
            kernel_2d: [1, 3, 3]
    """
    width = list(getattr(cfg.model.rsunet, "width", [16, 32, 64, 128]))

    # Parse down factors
    down_factors = None
    if getattr(cfg.model.rsunet, "down_factors", None) is not None:
        down_factors = [tuple(f) for f in cfg.model.rsunet.down_factors]

    # Parse kernel for 2D
    kernel_2d = (1, 3, 3)
    if getattr(cfg.model.rsunet, "kernel_2d", None) is not None:
        kernel_2d = tuple(cfg.model.rsunet.kernel_2d)

    # Activation kwargs
    act_kwargs: Dict[str, Any] = {}
    act_kwargs["negative_slope"] = getattr(cfg.model.rsunet, "act_negative_slope", 0.01)
    act_kwargs["init"] = getattr(cfg.model.rsunet, "act_init", 0.25)

    return RSUNet(
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        width=width,
        residual_blocks_per_stage=cfg.model.rsunet.residual_blocks_per_stage,
        norm=getattr(cfg.model.rsunet, "norm", "batch"),
        activation=getattr(cfg.model.rsunet, "activation", "relu"),
        num_groups=getattr(cfg.model.rsunet, "num_groups", 8),
        deep_supervision=getattr(cfg.model.loss, "deep_supervision", False),
        down_factors=down_factors,
        depth_2d=getattr(cfg.model.rsunet, "depth_2d", 0),
        kernel_2d=kernel_2d,
        **act_kwargs,
    )


@register_architecture("rsunet_iso")
def build_rsunet_iso(cfg) -> RSUNet:
    """
    Build RSUNet for isotropic data.

    Convenience builder that sets down_factors to (2,2,2).
    """
    width = list(getattr(cfg.model.rsunet, "width", [16, 32, 64, 128]))
    depth = len(width) - 1

    kernel_2d = (1, 3, 3)
    if getattr(cfg.model.rsunet, "kernel_2d", None) is not None:
        kernel_2d = tuple(cfg.model.rsunet.kernel_2d)

    act_kwargs: Dict[str, Any] = {}
    act_kwargs["negative_slope"] = getattr(cfg.model.rsunet, "act_negative_slope", 0.01)
    act_kwargs["init"] = getattr(cfg.model.rsunet, "act_init", 0.25)

    return RSUNet(
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        width=width,
        residual_blocks_per_stage=cfg.model.rsunet.residual_blocks_per_stage,
        down_factors=[(2, 2, 2)] * depth,  # Isotropic
        norm=getattr(cfg.model.rsunet, "norm", "batch"),
        activation=getattr(cfg.model.rsunet, "activation", "relu"),
        num_groups=getattr(cfg.model.rsunet, "num_groups", 8),
        deep_supervision=getattr(cfg.model.loss, "deep_supervision", False),
        depth_2d=getattr(cfg.model.rsunet, "depth_2d", 0),
        kernel_2d=kernel_2d,
        **act_kwargs,
    )


__all__ = ["RSUNet", "BilinearUp3d", "build_rsunet", "build_rsunet_iso"]
