"""
MedNeXt model wrappers with deep supervision support.

MedNeXt is a ConvNeXt-based architecture for 3D medical image segmentation.
Supports 4 model sizes (S, B, M, L) and multiple kernel sizes (3, 5, 7).

Reference:
    Roy et al., "MedNeXt: Transformer-driven Scaling of ConvNets
    for Medical Image Segmentation", MICCAI 2023
    https://arxiv.org/abs/2303.09975
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...utils.config_access import cfg_get
from .base import ConnectomicsModel
from .mednext import (
    MedNeXt,
    MedNeXtBlock,
    ShiftSumDepthwiseConv3d,
    apply_mednext_depthwise_impl,
    apply_xy_levels,
    create_mednext_v1,
)
from .registry import register_architecture

logger = logging.getLogger(__name__)


class MedNeXtWrapper(ConnectomicsModel):
    """Expose full resolution logits and optional supervision scales."""

    def __init__(self, model: nn.Module, deep_supervision: bool = False):
        super().__init__()
        self.model = model
        self.supports_deep_supervision = deep_supervision
        self.output_scales = 5 if deep_supervision else 1

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        outputs = self.model(x)

        if self.supports_deep_supervision and isinstance(outputs, list):
            # Convert list to dict for Lightning compatibility
            return {
                "output": outputs[0],  # Main output (full resolution)
                "ds_1": outputs[1],  # 1/2 resolution
                "ds_2": outputs[2],  # 1/4 resolution
                "ds_3": outputs[3],  # 1/8 resolution
                "ds_4": outputs[4],  # 1/16 resolution (bottleneck)
            }
        else:
            return outputs


def _infer_mednext_head_block_kwargs(model: nn.Module) -> dict[str, Any]:
    """Infer head block parameters from the final decoder block of a MedNeXt trunk."""
    if not hasattr(model, "dec_block_0") or len(model.dec_block_0) == 0:
        raise ValueError("MedNeXt trunk must expose a non-empty dec_block_0 to build task heads.")

    ref_block = model.dec_block_0[0]
    if not isinstance(ref_block, MedNeXtBlock):
        raise TypeError(
            "Expected MedNeXt dec_block_0 to contain MedNeXtBlock instances for multi-head reuse."
        )

    kernel_size = ref_block.conv1.kernel_size
    if isinstance(kernel_size, tuple):
        kernel_size = kernel_size[0]

    if isinstance(ref_block.norm, nn.GroupNorm):
        norm_type = "group"
    elif isinstance(ref_block.norm, nn.modules.batchnorm._BatchNorm):
        norm_type = "batch"
    else:
        norm_type = "layer"

    return {
        "exp_r": ref_block.conv2.out_channels // ref_block.conv2.in_channels,
        "kernel_size": int(kernel_size),
        "do_res": ref_block.do_res,
        "norm_type": norm_type,
        "dim": ref_block.dim,
        "grn": ref_block.grn,
    }


class MedNeXtTaskHead(nn.Module):
    """A task-specific MedNeXt head on top of the shared full-resolution feature map."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        hidden_channels: int | None = None,
        *,
        exp_r: int,
        kernel_size: int,
        do_res: bool,
        norm_type: str,
        dim: str,
        grn: bool,
    ):
        super().__init__()
        if num_blocks < 0:
            raise ValueError(f"MedNeXt task head num_blocks must be >= 0, got {num_blocks}")
        if out_channels <= 0:
            raise ValueError(f"MedNeXt task head out_channels must be positive, got {out_channels}")
        if hidden_channels is None:
            hidden_channels = in_channels
        if hidden_channels <= 0:
            raise ValueError(
                f"MedNeXt task head hidden_channels must be positive, got {hidden_channels}"
            )
        if hidden_channels > in_channels:
            raise ValueError(
                "MedNeXt task head hidden_channels must not exceed the shared feature width "
                f"({hidden_channels} > {in_channels})"
            )
        if dim == "2d":
            conv = nn.Conv2d
        elif dim == "3d":
            conv = nn.Conv3d
        else:
            raise ValueError(f"MedNeXt task head dim must be '2d' or '3d', got {dim}")

        self.input_projection = (
            conv(in_channels, hidden_channels, kernel_size=1)
            if hidden_channels != in_channels
            else nn.Identity()
        )
        blocks = [
            MedNeXtBlock(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                exp_r=exp_r,
                kernel_size=kernel_size,
                do_res=do_res,
                norm_type=norm_type,
                dim=dim,
                grn=grn,
            )
            for _ in range(num_blocks)
        ]
        self.blocks = nn.Sequential(*blocks) if blocks else nn.Identity()
        self.projection = conv(hidden_channels, out_channels, kernel_size=1)
        self.hidden_channels = hidden_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        x = self.blocks(x)
        return self.projection(x)


class MedNeXtMultiHeadWrapper(ConnectomicsModel):
    """
    MedNeXt wrapper with multiple named task heads at the final resolution.

    Output contract:
        {"output": {"head_name": tensor, ...}}

    Deep supervision is intentionally unsupported here in v1.
    """

    def __init__(
        self,
        model: nn.Module,
        heads: Mapping[str, Any],
        *,
        primary_head: str | None = None,
    ):
        super().__init__()
        if getattr(model, "do_ds", False):
            raise ValueError(
                "MedNeXtMultiHeadWrapper does not support deep supervision yet. "
                "Disable deep supervision for the trunk first."
            )
        if not hasattr(model, "forward_features"):
            raise ValueError(
                "MedNeXt trunk must expose forward_features() before using MedNeXtMultiHeadWrapper."
            )
        if not heads:
            raise ValueError("MedNeXtMultiHeadWrapper requires at least one named task head.")

        self.model = model
        self.supports_deep_supervision = False
        self.output_scales = 1
        self.feature_channels = int(self.model.stem.out_channels)
        self.head_block_kwargs = _infer_mednext_head_block_kwargs(model)

        task_heads = {}
        head_specs = {}
        for head_name, head_cfg in heads.items():
            out_channels = int(cfg_get(head_cfg, "out_channels", head_cfg))
            num_blocks = int(cfg_get(head_cfg, "num_blocks", 0))
            hidden_channels = cfg_get(head_cfg, "hidden_channels", None)
            hidden_channels = int(hidden_channels) if hidden_channels is not None else None
            task_heads[head_name] = MedNeXtTaskHead(
                in_channels=self.feature_channels,
                out_channels=out_channels,
                num_blocks=num_blocks,
                hidden_channels=hidden_channels,
                **self.head_block_kwargs,
            )
            head_specs[head_name] = {
                "out_channels": out_channels,
                "num_blocks": num_blocks,
                "hidden_channels": hidden_channels or self.feature_channels,
            }

        self.heads = nn.ModuleDict(task_heads)
        self.head_specs = head_specs
        resolved_primary_head = primary_head or next(iter(self.heads.keys()))
        if resolved_primary_head not in self.heads:
            raise ValueError(
                f"primary_head '{resolved_primary_head}' is not one of the configured heads: "
                f"{sorted(self.heads.keys())}"
            )
        self.primary_head = resolved_primary_head

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Expose the shared MedNeXt feature map for downstream head logic."""
        return self.model.forward_features(x)

    def forward_heads(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Apply all named task heads to a shared feature map."""
        return {head_name: head(features) for head_name, head in self.heads.items()}

    def forward(self, x: torch.Tensor) -> Dict[str, Dict[str, torch.Tensor]]:
        features = self.forward_features(x)
        return {"output": self.forward_heads(features)}


def _get_mednext_heads_cfg(cfg) -> tuple[dict[str, Any], str | None]:
    """Extract named MedNeXt head configuration from cfg.model."""
    raw_heads = getattr(cfg.model, "heads", None)
    if not raw_heads:
        return {}, None
    return dict(raw_heads), getattr(cfg.model, "primary_head", None)


def _resolve_mednext_num_classes(cfg, head_cfg: Mapping[str, Any]) -> int:
    """Choose the vendored MedNeXt projection width."""
    if head_cfg:
        total_head_channels = 0
        for spec in head_cfg.values():
            total_head_channels += int(cfg_get(spec, "out_channels", 0))
        return max(1, total_head_channels)
    return int(cfg.model.out_channels)


def _apply_mednext_depthwise_impl(model: nn.Module, cfg) -> None:
    """Swap stride-1 depthwise convs in place when model.mednext_depthwise_impl='shift_sum'."""
    swapped = apply_mednext_depthwise_impl(
        model, cfg.model.mednext_depthwise_impl, compiled=bool(cfg.model.compile)
    )
    if swapped:
        logger.info("MedNeXt: %d depthwise convs use the shift-sum implementation", swapped)


def _build(cfg, *, custom: bool) -> ConnectomicsModel:
    options = cfg.model.mednext
    heads, primary = _get_mednext_heads_cfg(cfg)
    classes = _resolve_mednext_num_classes(cfg, heads)
    ds = cfg.model.loss.deep_supervision
    if custom:
        if options.xy_levels:
            raise ValueError(
                "model.mednext.xy_levels requires a mednext preset, not mednext_custom"
            )
        model = MedNeXt(
            cfg.model.in_channels,
            options.base_channels,
            classes,
            exp_r=options.exp_r,
            kernel_size=options.kernel_size,
            deep_supervision=ds,
            do_res=options.do_res,
            do_res_up_down=options.do_res_up_down,
            block_counts=options.block_counts,
            checkpoint_style=options.checkpoint_style,
            norm_type=options.norm,
            dim=options.dim,
            grn=options.grn,
        )
    else:
        if options.xy_levels not in (0, 2):
            raise ValueError("model.mednext.xy_levels must be 0 or 2")
        if options.xy_levels and (options.dim != "3d" or ds or heads):
            raise ValueError(
                "model.mednext.xy_levels requires a single-head 3D preset without deep supervision"
            )
        model = create_mednext_v1(
            cfg.model.in_channels,
            classes,
            options.size,
            options.kernel_size,
            ds,
            options.checkpoint_style,
            options.norm,
        )
        apply_xy_levels(model, options.xy_levels)
    if cfg.model.mednext_freeze_dummy_tensor and not ds:
        model.dummy_tensor.requires_grad_(False)
    _apply_mednext_depthwise_impl(model, cfg)
    if heads:
        return MedNeXtMultiHeadWrapper(model, heads, primary_head=primary)
    return MedNeXtWrapper(model, deep_supervision=ds)


@register_architecture("mednext")
def build_mednext(cfg) -> ConnectomicsModel:
    return _build(cfg, custom=False)


@register_architecture("mednext_custom")
def build_mednext_custom(cfg) -> ConnectomicsModel:
    return _build(cfg, custom=True)


def upkern_load_weights(
    target_model: MedNeXtWrapper, source_model: MedNeXtWrapper
) -> MedNeXtWrapper:
    """Initialize a larger-kernel MedNeXt by interpolating the source convolution weights."""
    weights = source_model.model.state_dict()
    for key, param in target_model.model.state_dict().items():
        source = weights[key]
        if source.shape == param.shape:
            continue
        if source.ndim not in (4, 5) or source.shape[:2] != param.shape[:2]:
            raise ValueError(f"Incompatible UpKern weights for {key}")
        mode = "trilinear" if source.ndim == 5 else "bilinear"
        weights[key] = F.interpolate(source, size=param.shape[2:], mode=mode, align_corners=False)
    target_model.model.load_state_dict(weights)
    return target_model


__all__ = [
    "MedNeXtMultiHeadWrapper",
    "MedNeXtTaskHead",
    "MedNeXtWrapper",
    "ShiftSumDepthwiseConv3d",
    "build_mednext",
    "build_mednext_custom",
    "upkern_load_weights",
]
