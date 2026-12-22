"""MedNeXt v1 in PyTorch, adapted from PytorchConnectomics/MedNeXt
ddf7398815d9aa39904e732b8d6fa18b160c9df7 (Apache-2.0, see MedNeXt.LICENSE).

The encoder and decoder share a stage builder. Preserve the original module
names, parameter order, and asymmetric padding for trained models and optimizers.
"""

from contextlib import contextmanager, nullcontext
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

# Width multipliers for the expansion layers and depths of the nine stages.
_PRESETS = {
    "S": ([2] * 9, [2] * 9),
    "B": ([2, 3, 4, 4, 4, 4, 4, 3, 2], [2] * 9),
    "M": ([2, 3, 4, 4, 4, 4, 4, 3, 2], [3, 4, 4, 4, 4, 4, 4, 4, 3]),
    "L": ([3, 4, 8, 8, 8, 8, 8, 4, 3], [3, 4, 8, 8, 8, 8, 8, 4, 3]),
}
_CONV = {"2d": nn.Conv2d, "3d": nn.Conv3d}
_BATCH_NORM = {"2d": nn.BatchNorm2d, "3d": nn.BatchNorm3d}
_TRANSPOSE = {"2d": nn.ConvTranspose2d, "3d": nn.ConvTranspose3d}


@contextmanager
def _frozen_statistics(module):
    """Keep checkpoint recomputation from updating batch statistics a second time."""
    norms = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in norms]
    for m in norms:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, momentum in zip(norms, momenta):
            m.momentum = momentum


class _ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = (x - mean).square().mean(1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        shape = (-1,) + (1,) * (x.ndim - 2)
        return self.weight.view(shape) * normalized + self.bias.view(shape)


def _checkpoint_contexts(layer):
    return nullcontext(), _frozen_statistics(layer)


class MedNeXtBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        exp_r,
        kernel_size,
        do_res,
        norm_type,
        dim,
        grn,
        sampling=None,
    ):
        super().__init__()
        self.dim, self.grn, self.do_res, self.sampling = dim, grn, do_res, sampling
        conv = _CONV[dim]
        width = exp_r * in_channels
        self.conv1 = conv(
            in_channels, in_channels, kernel_size, padding=kernel_size // 2, groups=in_channels
        )
        if norm_type == "batch":
            self.norm = _BATCH_NORM[dim](in_channels)
        elif norm_type == "group":
            self.norm = nn.GroupNorm(in_channels, in_channels)
        else:
            self.norm = _ChannelNorm(in_channels)
        self.conv2 = conv(in_channels, width, 1)
        self.act = nn.GELU()
        self.conv3 = conv(width, out_channels, 1)
        if grn:
            shape = (1, width) + (1,) * int(dim[0])
            self.grn_beta = nn.Parameter(torch.zeros(shape))
            self.grn_gamma = nn.Parameter(torch.zeros(shape))
        if sampling:
            # Replacing conv1 last also preserves initialization under a fixed seed.
            sampler = _TRANSPOSE[dim] if sampling == "up" else conv
            if do_res:
                self.res_conv = sampler(in_channels, out_channels, 1, stride=2)
            self.conv1 = sampler(
                in_channels,
                in_channels,
                kernel_size,
                stride=2,
                padding=kernel_size // 2,
                groups=in_channels,
            )

    def forward(self, x):
        y = self.act(self.conv2(self.norm(self.conv1(x))))
        if self.grn:
            norm = torch.norm(y, p=2, dim=tuple(range(2, y.ndim)), keepdim=True)
            response = norm / (norm.mean(1, keepdim=True) + 1e-6)
            y = self.grn_gamma * (y * response) + self.grn_beta + y
        y = self.conv3(y)
        if self.do_res:
            y = y + (self.res_conv(x) if self.sampling else x)
        if self.sampling == "up":
            y = F.pad(y, (1, 0) * (x.ndim - 2))
        return y


class OutBlock(nn.Module):
    def __init__(self, channels, classes, dim):
        super().__init__()
        self.conv_out = _TRANSPOSE[dim](channels, classes, 1)

    def forward(self, x):
        return self.conv_out(x)


class MedNeXt(nn.Module):
    def __init__(
        self,
        in_channels,
        n_channels,
        n_classes,
        *,
        exp_r=4,
        kernel_size=3,
        deep_supervision=False,
        do_res=False,
        do_res_up_down=False,
        block_counts=(2,) * 9,
        checkpoint_style=None,
        norm_type="group",
        dim="3d",
        grn=False,
    ):
        super().__init__()
        if checkpoint_style not in (None, "outside_block"):
            raise ValueError("model.mednext.checkpoint_style must be None or 'outside_block'")
        if dim not in _CONV or norm_type not in ("group", "layer", "batch"):
            raise ValueError("MedNeXt requires 2d or 3d and group, layer or batch normalization")
        if isinstance(exp_r, int):
            exp_r = [exp_r] * 9
        if len(exp_r) != 9 or len(block_counts) != 9:
            raise ValueError("MedNeXt block_counts and expansion ratios require nine stages")
        self.do_ds = deep_supervision
        self.batch_norm = norm_type == "batch"
        self.outside_block_checkpointing = checkpoint_style == "outside_block"
        self.stem = _CONV[dim](in_channels, n_channels, 1)
        self.block_counts = block_counts

        def block(stage, cin, cout, sampling=None):
            # The original first downsampler always omits global response normalization.
            return MedNeXtBlock(
                cin,
                cout,
                exp_r[stage],
                kernel_size,
                do_res_up_down if sampling else do_res,
                norm_type,
                dim,
                grn and not (sampling == "down" and stage == 1),
                sampling,
            )

        def stack(stage, channels):
            return nn.Sequential(
                *(block(stage, channels, channels) for _ in range(block_counts[stage]))
            )

        for i in range(4):
            c = n_channels << i
            setattr(self, f"enc_block_{i}", stack(i, c))
            setattr(self, f"down_{i}", block(i + 1, c, 2 * c, "down"))
        self.bottleneck = stack(4, n_channels * 16)
        for i in reversed(range(4)):
            c = n_channels << i
            setattr(self, f"up_{i}", block(8 - i, 2 * c, c, "up"))
            setattr(self, f"dec_block_{i}", stack(8 - i, c))
        # Existing Lightning and EMA checkpoints include this parameter.
        self.dummy_tensor = nn.Parameter(torch.ones(1))
        for i in range(5 if self.do_ds else 1):
            setattr(self, f"out_{i}", OutBlock(n_channels << i, n_classes, dim))

    def _run(self, module, x):
        if not self.outside_block_checkpointing or not torch.is_grad_enabled():
            return module(x)
        for layer in module if isinstance(module, nn.Sequential) else (module,):
            if self.batch_norm and not torch.compiler.is_compiling():
                contexts = partial(_checkpoint_contexts, layer)
                x = checkpoint(layer, x, use_reentrant=False, context_fn=contexts)
            else:
                # torch.compile applies each buffer update once.
                x = checkpoint(layer, x, use_reentrant=False)
        return x

    def _decode(self, x, supervise):
        x = self.stem(x)
        skips = []
        for i in range(4):
            x = self._run(getattr(self, f"enc_block_{i}"), x)
            skips.append(x)
            x = self._run(getattr(self, f"down_{i}"), x)
        x = self._run(self.bottleneck, x)
        aux = []
        for i in reversed(range(4)):
            if supervise:
                aux.append(self._run(getattr(self, f"out_{i + 1}"), x))
            x = skips.pop() + self._run(getattr(self, f"up_{i}"), x)
            x = self._run(getattr(self, f"dec_block_{i}"), x)
        return x, aux

    def forward_features(self, x):
        return self._decode(x, False)[0]

    def forward_output(self, features):
        return self._run(self.out_0, features)

    def forward(self, x):
        x, aux = self._decode(x, self.do_ds)
        output = self.forward_output(x)
        return [output, *reversed(aux)] if self.do_ds else output


def create_mednext_v1(
    num_input_channels,
    num_classes,
    model_id,
    kernel_size=3,
    deep_supervision=False,
    checkpoint_style=None,
    norm_type="group",
):
    if model_id not in _PRESETS:
        raise ValueError("model.mednext.size must be one of S, B, M, or L")
    if kernel_size not in (3, 5, 7):
        raise ValueError("model.mednext.kernel_size must be 3, 5, or 7")
    expansion, depths = _PRESETS[model_id]
    return MedNeXt(
        num_input_channels,
        32,
        num_classes,
        exp_r=expansion,
        block_counts=depths,
        kernel_size=kernel_size,
        deep_supervision=deep_supervision,
        do_res=True,
        do_res_up_down=True,
        checkpoint_style=checkpoint_style,
        norm_type=norm_type,
    )


class ShiftSumDepthwiseConv3d(nn.Conv3d):
    """Stride-1 depthwise Conv3d computed as k^3 shifted multiply-adds.

    Keeps nn.Conv3d parameters and state_dict keys so checkpoints load unchanged.
    Under torch.compile, inductor fuses the shifts into Triton kernels (fp32 accumulation),
    replacing the slow at::native conv_depthwise3d forward/backward kernels.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight, bias = self.weight, self.bias
        if torch.is_autocast_enabled(x.device.type):
            dtype = torch.get_autocast_dtype(x.device.type)
            x, weight = x.to(dtype), weight.to(dtype)
            bias = bias.to(dtype) if bias is not None else None
        kd, kh, kw = self.kernel_size
        pd, ph, pw = self.padding
        channels = x.shape[1]
        depth, height, width = x.shape[2:]
        padded = F.pad(x, (pw, pw, ph, ph, pd, pd))
        out = None
        for i in range(kd):
            for j in range(kh):
                for k in range(kw):
                    tap = weight[:, 0, i, j, k].view(1, channels, 1, 1, 1)
                    term = tap * padded[:, :, i : i + depth, j : j + height, k : k + width]
                    out = term if out is None else out + term
        if bias is not None:
            out = out + bias.view(1, channels, 1, 1, 1)
        return out


def _is_shift_sum_eligible(module: nn.Module) -> bool:
    return (
        type(module) is nn.Conv3d
        and module.groups == module.in_channels == module.out_channels
        and module.stride == (1, 1, 1)
        and module.dilation == (1, 1, 1)
        and module.padding_mode == "zeros"
        and isinstance(module.padding, tuple)
        and all(p == k // 2 and k % 2 == 1 for p, k in zip(module.padding, module.kernel_size))
    )


def apply_mednext_depthwise_impl(model: nn.Module, impl: str, *, compiled: bool) -> int:
    """Swap stride-1 depthwise convs in place when ``impl='shift_sum'``."""
    if impl == "native":
        return 0
    if impl != "shift_sum":
        raise ValueError(
            f"model.mednext_depthwise_impl must be 'native' or 'shift_sum', got {impl!r}"
        )
    if not compiled:
        raise ValueError(
            "model.mednext_depthwise_impl='shift_sum' requires model.compile=true: "
            "uncompiled it runs k^3 separate kernels and accumulates in the autocast dtype"
        )
    if not hasattr(torch, "get_autocast_dtype") or not hasattr(nn.Module, "compile"):
        raise RuntimeError(
            "shift_sum requires torch.get_autocast_dtype and torch.nn.Module.compile"
        )
    swapped = 0
    for module in model.modules():
        if _is_shift_sum_eligible(module):
            module.__class__ = ShiftSumDepthwiseConv3d
            swapped += 1
    return swapped


class _MedNeXtXYBlock(nn.Module):
    """Run a 2D MedNeXt block on each section, including its normalization."""

    def __init__(self, original) -> None:
        super().__init__()
        channels = original.conv1.in_channels
        batch_norm = isinstance(original.norm, nn.BatchNorm3d)
        if (
            not (batch_norm or isinstance(original.norm, nn.GroupNorm))
            or original.conv2.out_channels % channels
        ):
            raise ValueError("xy_levels requires group or batch norm and integer expansion")
        self.block = type(original)(
            in_channels=channels,
            out_channels=original.conv3.out_channels,
            exp_r=original.conv2.out_channels // channels,
            kernel_size=original.conv1.kernel_size[-1],
            do_res=original.do_res,
            sampling=original.sampling,
            norm_type="batch" if batch_norm else "group",
            dim="2d",
            grn=original.grn,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, z, y, w = x.shape
        out = self.block(x.transpose(1, 2).reshape(b * z, c, y, w))
        return out.reshape(b, z, *out.shape[1:]).transpose(1, 2)


def apply_xy_levels(model: nn.Module, levels: int) -> None:
    """Replace fine-scale blocks before loading any checkpoint weights."""
    for i in range(levels):
        for kind in ("enc_block", "dec_block"):
            blocks = getattr(model, f"{kind}_{i}")
            for k, block in enumerate(blocks):
                blocks[k] = _MedNeXtXYBlock(block)
        for kind in ("down", "up"):
            name = f"{kind}_{i}"
            setattr(model, name, _MedNeXtXYBlock(getattr(model, name)))
