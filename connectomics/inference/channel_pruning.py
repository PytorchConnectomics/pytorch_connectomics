"""Restrict output-channel pruning to known, unmodified terminal convolutions."""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import torch
from torch import nn

from ..models.architectures.mednext_models import MedNeXtBase, MedNeXtWrapper
from ..models.architectures.monai_models import MONAIModelWrapper
from ..models.architectures.rsunet import RSUNet
from ..models.memory_format import to_channels_last_3d_if_5d

try:
    from monai.networks.nets import BasicUNet
except ImportError:
    BasicUNet = None

try:
    from nnunet_mednext.network_architecture.mednextv1.blocks import OutBlock
except ImportError:
    OutBlock = None


@dataclass(frozen=True)
class PrunableModelForward:
    """Retain the runtime dispatch until a verified pruned forward is active."""

    model: nn.Module
    channels_last_3d: bool = False
    original_fn: Callable | None = None
    is_eligible: Callable[[Callable, nn.Module], bool] | None = None

    def __call__(self, x: torch.Tensor):
        if self.original_fn is not None:
            return self.original_fn(x)
        return self.model(to_channels_last_3d_if_5d(x, self.channels_last_3d))


_CONVS = (nn.Conv2d, nn.Conv3d)
_TRANSPOSED = (nn.ConvTranspose2d, nn.ConvTranspose3d)
_MODULE_CALL = nn.Module.__call__
_CALL_IMPL = nn.Module._call_impl
_PRUNABLE_CALL = PrunableModelForward.__call__
_FORWARDS = {
    cls: cls.forward
    for cls in (
        *_CONVS,
        *_TRANSPOSED,
        RSUNet,
        MedNeXtWrapper,
        MedNeXtBase,
        OutBlock,
        MONAIModelWrapper,
        BasicUNet,
    )
    if cls is not None
}
_CONV_METHODS = {cls: cls._conv_forward for cls in _CONVS}
_PADDING_METHODS = {cls: cls._output_padding for cls in _TRANSPOSED}


def has_global_forward_hooks() -> bool:
    return any(
        getattr(nn.modules.module, name, None)
        for name in (
            "_global_forward_hooks",
            "_global_forward_pre_hooks",
            "_global_forward_hooks_with_kwargs",
            "_global_forward_pre_hooks_with_kwargs",
        )
    )


def _canonical(module: nn.Module) -> bool:
    cls = type(module)
    return (
        cls in _FORWARDS
        and cls.forward is _FORWARDS[cls]
        and cls.__call__ is _MODULE_CALL
        and cls._call_impl is _CALL_IMPL
        and not {"forward", "_call_impl", "__call__"}.intersection(vars(module))
        and getattr(module, "_compiled_call_impl", None) is None
        and not module._forward_hooks
        and not module._forward_pre_hooks
    )


@dataclass(frozen=True)
class _Target:
    parent: nn.Module | None
    attr: str
    conv: Any
    weight_out_dim: int


def resolve_prunable_forward(forward_fn) -> _Target | None:
    """Verify the callable and every enclosing module before bypassing dispatch."""
    if has_global_forward_hooks():
        return None
    if type(forward_fn) is PrunableModelForward:
        if (
            type(forward_fn).__call__ is not _PRUNABLE_CALL
            or "__call__" in vars(forward_fn)
            or (
                forward_fn.original_fn is not None
                and (
                    forward_fn.is_eligible is None
                    or not forward_fn.is_eligible(forward_fn.original_fn, forward_fn.model)
                )
            )
        ):
            return None
        model = forward_fn.model
    elif inspect.ismethod(forward_fn):
        model = forward_fn.__self__
        if forward_fn.__func__ is not _FORWARDS.get(type(model)):
            return None
    else:
        model = forward_fn
    if not isinstance(model, nn.Module) or not _canonical(model):
        return None

    parent = None
    attr = ""
    allowed: tuple[type, ...]
    if type(model) is RSUNet:
        parent, attr, allowed = model, "output_head", (nn.Conv3d,)
    elif type(model) is MedNeXtWrapper:
        base = model.model
        if type(base) is not MedNeXtBase or not _canonical(base):
            return None
        if type(base.out_0) is not OutBlock or not _canonical(base.out_0):
            return None
        parent, attr, allowed = base.out_0, "conv_out", _TRANSPOSED
    elif type(model) is MONAIModelWrapper:
        if type(model.model) is not BasicUNet or not _canonical(model.model):
            return None
        parent, attr, allowed = model.model, "final_conv", _CONVS
    else:
        allowed = _CONVS + _TRANSPOSED

    conv = model if parent is None else getattr(parent, attr, None)
    if conv is None:
        return None
    cls = type(conv)
    if cls not in allowed or not _canonical(conv) or conv.groups != 1:
        return None
    if "_conv_forward" in vars(conv) or "_output_padding" in vars(conv):
        return None
    if cls in _CONVS:
        if cls._conv_forward is not _CONV_METHODS[cls]:
            return None
    elif cls._output_padding is not _PADDING_METHODS[cls]:
        return None
    return _Target(parent, attr, conv, int(cls in _TRANSPOSED))


@contextmanager
def pruned_output_conv_context(
    forward_fn, keep_source_indices: Sequence[int]
) -> Iterator[Callable]:
    """Swap only the verified head, restoring the original object even on errors."""
    target = resolve_prunable_forward(forward_fn)
    if target is None:
        raise ValueError("Cannot prune an unverified forward")
    original = target.conv
    indices = torch.as_tensor(keep_source_indices, dtype=torch.long, device=original.weight.device)
    weight = original.weight.detach().index_select(target.weight_out_dim, indices)
    if weight.ndim == 5 and original.weight.is_contiguous(memory_format=torch.channels_last_3d):
        weight = weight.contiguous(memory_format=torch.channels_last_3d)
    # Supply the selected parameters to deepcopy so it never clones the full head.
    parameters = {id(original.weight): nn.Parameter(weight, requires_grad=False)}
    if original.bias is not None:
        parameters[id(original.bias)] = nn.Parameter(
            original.bias.detach().index_select(0, indices), requires_grad=False
        )

    clone = deepcopy(original, parameters)
    clone.out_channels = len(keep_source_indices)
    active = forward_fn if target.parent is not None else clone
    if type(forward_fn) is PrunableModelForward:
        model = forward_fn.model if target.parent is not None else clone
        active = PrunableModelForward(model, forward_fn.channels_last_3d)
    if target.parent is None:
        yield active
        return
    try:
        setattr(target.parent, target.attr, clone)
        yield active
    finally:
        setattr(target.parent, target.attr, original)
