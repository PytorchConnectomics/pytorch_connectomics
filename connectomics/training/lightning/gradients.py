"""Clipping for regular and fused optimizers under Lightning precision plugins."""

import torch


def clip_optimizer_gradients(module, optimizer, gradient_clip_val, gradient_clip_algorithm):
    # Lightning's MixedPrecision refuses clipping for fused optimizers even under bf16, where
    # there is no GradScaler and gradients are already unscaled; clip those directly.
    scaler = getattr(module.trainer.precision_plugin, "scaler", None)
    if gradient_clip_val and optimizer.defaults.get("fused") and scaler is None:
        params = [p for group in optimizer.param_groups for p in group["params"]]
        if gradient_clip_algorithm == "value":
            torch.nn.utils.clip_grad_value_(params, gradient_clip_val)
        else:
            torch.nn.utils.clip_grad_norm_(params, gradient_clip_val)
        return
    module.clip_gradients(optimizer, gradient_clip_val, gradient_clip_algorithm)
