"""Retino2D-MedNeXt: a contrast-normalizing 2D stem in front of a 3D MedNeXt.

Each section passes through multi-scale local divisive normalization (MS-LDN), then
two reflect-padded 2D convolutions with instance normalization. This replaces
MedNeXt's unnormalized 1x1x1 stem, whose residual path carries raw contrast and
brightness shifts to the output. The 3D trunk is unchanged, so checkpointing, the
shift-sum depthwise kernels and torch.compile work as they do for MedNeXt.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .base import ConnectomicsModel
from .mednext_models import _apply_mednext_depthwise_impl, create_mednext_v1
from .registry import register_architecture


def _disable_autocast(x: torch.Tensor):
    """Disable AMP autocast safely across cuda, cpu, and meta devices."""
    device_type = x.device.type
    if device_type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device_type, enabled=False)
    return nullcontext()


def _separable_tent_lowpass_2d(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Apply a smooth 2D separable tent (2-pass box) low-pass filter with reflect padding.

    Properties:
    - Exact constant preservation everywhere: ``L(c) == c``.
    - Exact linear-ramp preservation in the interior (distance >= kernel_size - 1).
    - Non-negative, zero-ringing, zero-parameter, O(H*W) cost.
    """
    if kernel_size <= 1:
        return x
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")

    pad = kernel_size // 2
    h, w = x.shape[-2], x.shape[-1]
    pad_mode_h = "reflect" if pad < h else "replicate"
    pad_mode_w = "reflect" if pad < w else "replicate"

    y = x
    for _ in range(2):
        y = F.pad(y, (pad, pad, 0, 0), mode=pad_mode_w)
        y = F.avg_pool2d(y, kernel_size=(1, kernel_size), stride=1)
        y = F.pad(y, (0, 0, pad, pad), mode=pad_mode_h)
        y = F.avg_pool2d(y, kernel_size=(kernel_size, 1), stride=1)
    return y


class MultiScaleLDN2d(nn.Module):
    """Per-slice Multi-Scale Stabilized Local Divisive Normalization (MS-LDN2d).

    Operates on 2D slices of shape ``(N, C, H, W)`` in float32 for bfloat16 stability.
    For each scale ``k`` in ``kernel_sizes``:
        1. Numerical pre-conditioning per slice (eliminates arbitrary scale shifts before eps):
               ``u = (x - mean_hw(x)) / sqrt(var_hw(x) + 1e-12)``
        2. High-pass local contrast residual (reflect-padded separable tent low-pass):
               ``d_s = u - L_s(u)``
               ``var_s = L_s(d_s^2)``
               ``rms_var_s = mean_hw(var_s)``
        3. Ramp-invariant stabilized local divisive normalization:
               ``v_s = d_s / sqrt(var_s + tau_s^2 * rms_var_s + eps)``
           where ``tau_s = softplus(raw_tau_s) + min_tau`` is a learned positive floor.
    """

    def __init__(
        self,
        in_channels: int = 1,
        kernel_sizes: Sequence[int] = (5, 13),
        init_tau: float = 0.75,
        min_tau: float = 0.1,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if not kernel_sizes:
            raise ValueError("kernel_sizes must be non-empty")
        for k in kernel_sizes:
            if k < 3 or k % 2 == 0:
                raise ValueError(f"Each kernel size must be an odd int >= 3, got {k}")
        if min_tau <= 0.0:
            raise ValueError(f"min_tau must be positive, got {min_tau}")
        if init_tau <= min_tau:
            raise ValueError(f"init_tau ({init_tau}) must exceed min_tau ({min_tau})")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.in_channels = in_channels
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.out_channels = in_channels * len(self.kernel_sizes)
        self.min_tau = float(min_tau)
        self.eps = float(eps)

        raw_init = math.log(math.expm1(init_tau - min_tau))
        self.raw_tau = nn.Parameter(
            torch.full((len(self.kernel_sizes), in_channels), raw_init, dtype=torch.float32)
        )

    def tau(self) -> torch.Tensor:
        return F.softplus(self.raw_tau) + self.min_tau

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with _disable_autocast(x):
            xf = x.float()
            mean_hw = xf.mean(dim=(-2, -1), keepdim=True)
            centered = xf - mean_hw
            var_hw = (centered * centered).mean(dim=(-2, -1), keepdim=True)
            u = centered * torch.rsqrt(var_hw + 1e-12)

            taus = self.tau()
            outs = []
            for idx, k in enumerate(self.kernel_sizes):
                local_mean = _separable_tent_lowpass_2d(u, k)
                diff = u - local_mean
                local_var = _separable_tent_lowpass_2d(diff * diff, k).clamp_min(0.0)
                rms_local_var = local_var.mean(dim=(-2, -1), keepdim=True)
                tau_s = taus[idx].view(1, -1, 1, 1)
                denom = torch.sqrt(local_var + (tau_s * tau_s) * rms_local_var + self.eps)
                outs.append(diff / denom)

            out = torch.cat(outs, dim=1)
        return out.to(orig_dtype)


class FP32InstanceNorm2d(nn.Module):
    """BFloat16-safe per-slice 2D InstanceNorm using ``nn.GroupNorm(C, C)``.

    Wrapping ``nn.GroupNorm(num_features, num_features)`` is mathematically identical
    to per-channel 2D instance normalization over ``(H, W)``, uses PyTorch's fused
    native GroupNorm kernel, and is automatically excluded from AdamW weight decay
    by ``connectomics.training.optimization.build.build_optimizer``.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = float(eps)
        self.affine = affine
        self.norm = nn.GroupNorm(
            num_groups=num_features,
            num_channels=num_features,
            eps=eps,
            affine=affine,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with _disable_autocast(x):
            y = self.norm(x.float())
        return y.to(orig_dtype)


class Retino2DStem(nn.Module):
    """Residual-free, reflect-padded 2D contrast-invariant stem for 3D MedNeXt.

    Input:  ``(B, in_channels, D, H, W)``
    Output: ``(B, out_channels, D, H, W)``
    Exposes ``.in_channels`` and ``.out_channels`` to match ``nn.Conv3d`` stem interface.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ldn_kernels: Sequence[int] = (5, 13),
        init_tau: float = 0.75,
        min_tau: float = 0.1,
        norm_eps: float = 1e-5,
        use_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_checkpointing = bool(use_checkpointing)
        self.ms_ldn = MultiScaleLDN2d(
            in_channels=in_channels,
            kernel_sizes=ldn_kernels,
            init_tau=init_tau,
            min_tau=min_tau,
            eps=norm_eps,
        )
        self.conv1 = nn.Conv2d(
            self.ms_ldn.out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode="reflect",
            bias=False,
        )
        self.norm1 = FP32InstanceNorm2d(out_channels, eps=norm_eps, affine=True)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            padding_mode="reflect",
            bias=False,
        )
        self.norm2 = FP32InstanceNorm2d(out_channels, eps=norm_eps, affine=True)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        for m in (self.norm1.norm, self.norm2.norm):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        feat = self.ms_ldn(x2d)
        feat = self.act(self.norm1(self.conv1(feat)))
        feat = self.norm2(self.conv2(feat))
        return feat.reshape(b, d, self.out_channels, h, w).permute(0, 2, 1, 3, 4).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class Retino2DMedNeXt(ConnectomicsModel):
    """Drop-in Retino2D stem + unmodified 3D MedNeXt wrapper conforming to ConnectomicsModel."""

    def __init__(
        self,
        trunk: nn.Module,
        *,
        ldn_kernels: Sequence[int] = (5, 13),
        init_tau: float = 0.75,
        min_tau: float = 0.1,
        norm_eps: float = 1e-5,
        deep_supervision: bool = False,
        checkpoint_style: Optional[str] = None,
    ) -> None:
        super().__init__()
        if checkpoint_style not in (None, "outside_block"):
            raise ValueError(
                f"checkpoint_style must be None or 'outside_block', got {checkpoint_style!r}"
            )
        self.supports_deep_supervision = bool(deep_supervision)
        self.output_scales = 5 if deep_supervision else 1
        self.use_checkpointing = checkpoint_style == "outside_block"

        in_channels = int(trunk.stem.in_channels)
        out_channels = int(trunk.stem.out_channels)
        trunk.outside_block_checkpointing = self.use_checkpointing
        trunk.stem = Retino2DStem(
            in_channels=in_channels,
            out_channels=out_channels,
            ldn_kernels=ldn_kernels,
            init_tau=init_tau,
            min_tau=min_tau,
            norm_eps=norm_eps,
            use_checkpointing=self.use_checkpointing,
        )
        self.trunk = trunk

    @staticmethod
    def _validate_input_shape(x: torch.Tensor) -> None:
        if x.ndim != 5:
            raise ValueError(
                f"Retino2DMedNeXt expects 5D [B, C, D, H, W] input, got {tuple(x.shape)}"
            )
        _, _, d, h, w = x.shape
        if d % 16 != 0 or h % 16 != 0 or w % 16 != 0:
            raise ValueError(
                f"Retino2DMedNeXt requires D, H, W divisible by 16; got spatial shape {(d, h, w)}"
            )
        bn_voxels = (d // 16) * (h // 16) * (w // 16)
        if bn_voxels < 2:
            raise ValueError(
                f"Retino2DMedNeXt bottleneck shape {(d // 16, h // 16, w // 16)} has only "
                f"{bn_voxels} voxel; MedNeXt GroupNorm requires >= 2 bottleneck voxels."
            )

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        self._validate_input_shape(x)
        outputs = self.trunk(x)
        if self.supports_deep_supervision and isinstance(outputs, list):
            return {
                "output": outputs[0],
                "ds_1": outputs[1],
                "ds_2": outputs[2],
                "ds_3": outputs[3],
                "ds_4": outputs[4],
            }
        return outputs


@register_architecture("retino2d_mednext")
def build_retino2d_mednext(cfg) -> Retino2DMedNeXt:
    """Build the 2D stem and a preset MedNeXt trunk from the Hydra config."""
    options, stem = cfg.model.mednext, cfg.model.retino2d_mednext
    if options.xy_levels or cfg.model.heads or options.dim != "3d":
        raise ValueError("retino2d_mednext needs a single-head 3D MedNeXt preset")
    deep_supervision = bool(cfg.model.loss.deep_supervision)
    trunk = create_mednext_v1(
        cfg.model.in_channels,
        cfg.model.out_channels,
        options.size,
        options.kernel_size,
        deep_supervision,
        options.checkpoint_style,
        options.norm,
    )
    if cfg.model.mednext_freeze_dummy_tensor and not deep_supervision:
        trunk.dummy_tensor.requires_grad_(False)
    _apply_mednext_depthwise_impl(trunk, cfg)
    return Retino2DMedNeXt(
        trunk,
        ldn_kernels=tuple(stem.ldn_kernels),
        init_tau=stem.init_tau,
        min_tau=stem.min_tau,
        norm_eps=stem.norm_eps,
        deep_supervision=deep_supervision,
        checkpoint_style=options.checkpoint_style,
    )


__all__ = ["Retino2DMedNeXt", "Retino2DStem", "build_retino2d_mednext"]
