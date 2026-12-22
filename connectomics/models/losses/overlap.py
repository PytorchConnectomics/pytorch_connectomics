"""Overlap and focal objectives for channel-first logits and optional validity masks."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .losses import CrossEntropyLossWrapper
from .stable_softmax import stable_softmax


def _target(pred, target, onehot):
    if onehot and pred.shape[1] > 1:
        labels = target.squeeze(1) if target.ndim == pred.ndim else target
        target = F.one_hot(labels.long(), pred.shape[1]).movedim(-1, 1)
    if pred.shape != target.shape:
        raise ValueError(f"Expected target shape {pred.shape}, got {target.shape}")
    return target.to(pred.dtype)


def _reduce(loss, reduction):
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Unsupported reduction {reduction!r}")


class DiceLoss(nn.Module):
    def __init__(
        self,
        *,
        include_background=True,
        to_onehot_y=False,
        sigmoid=False,
        softmax=False,
        other_act=None,
        squared_pred=False,
        jaccard=False,
        smooth_nr=1e-5,
        smooth_dr=1e-5,
        reduction="mean",
        batch=False,
        weight=None,
    ):
        super().__init__()
        if sum((sigmoid, softmax, other_act is not None)) > 1:
            raise ValueError("Choose a single activation")
        self.sigmoid, self.softmax, self.other_act = sigmoid, softmax, other_act
        self.include_background, self.to_onehot_y = include_background, to_onehot_y
        self.squared_pred, self.jaccard = squared_pred, jaccard
        self.smooth_nr, self.smooth_dr = smooth_nr, smooth_dr
        self.reduction, self.batch = reduction, batch
        self.register_buffer("class_weight", None if weight is None else torch.as_tensor(weight))

    def _score(self, intersection, predicted, actual):
        denom = predicted + actual
        if self.jaccard:
            denom = 2 * (denom - intersection)
        return (2 * intersection + self.smooth_nr) / (denom + self.smooth_dr)

    def forward(self, pred, target, valid_for_pred=None, valid_for_target=None):
        probs = pred
        if self.sigmoid:
            probs = pred.sigmoid()
        elif self.softmax and pred.shape[1] > 1:
            probs = stable_softmax(pred, dim=1)
        elif self.other_act is not None:
            probs = self.other_act(pred)
        probs = probs.to(torch.promote_types(probs.dtype, torch.float32))
        if valid_for_target is not None:
            safe_dtype = torch.long if (self.to_onehot_y and probs.shape[1] > 1) else probs.dtype
            target = torch.where(valid_for_target, target.to(safe_dtype), 0)
        truth = _target(probs, target, self.to_onehot_y)
        if valid_for_pred is not None:
            probs = probs.masked_fill(~valid_for_pred, 0)
            truth = truth.masked_fill(~valid_for_pred, 0)
        if not self.include_background and probs.shape[1] > 1:
            probs, truth = probs[:, 1:], truth[:, 1:]
        axes = ([0] if self.batch else []) + list(range(2, probs.ndim))
        intersection = (probs * truth).sum(axes)
        if self.squared_pred:
            probs, truth = probs.square(), truth.square()
        loss = 1 - self._score(intersection, probs.sum(axes), truth.sum(axes))
        if self.class_weight is not None and probs.shape[1] > 1:
            loss = loss * self.class_weight.to(loss)
        if self.reduction == "none":
            loss = loss.reshape(*loss.shape, *([1] * (pred.ndim - 2)))
        loss = _reduce(loss, self.reduction)
        if valid_for_pred is not None:
            loss = torch.where(valid_for_pred.any(), loss, 0.0)
        return loss


class TverskyLoss(DiceLoss):
    def __init__(self, *, alpha=0.5, beta=0.5, **kwargs):
        super().__init__(**kwargs)
        self.alpha, self.beta = alpha, beta

    def _score(self, intersection, predicted, actual):
        errors = self.alpha * (predicted - intersection) + self.beta * (actual - intersection)
        return (intersection + self.smooth_nr) / (intersection + errors + self.smooth_dr)


class GeneralizedDiceLoss(DiceLoss):
    def __init__(self, *, w_type="square", **kwargs):
        super().__init__(**kwargs)
        self.power = {"uniform": 0, "simple": 1, "square": 2}[w_type]

    def _score(self, intersection, predicted, actual):
        weights = actual.pow(-self.power)
        missing = weights.isinf()
        weights = weights.masked_fill(missing, 0)
        weights = torch.where(missing, weights.amax(-1, keepdim=True), weights)
        num = (weights * intersection).sum(-1, keepdim=True)
        den = (weights * (predicted + actual)).sum(-1, keepdim=True)
        return (2 * num + self.smooth_nr) / (den + self.smooth_dr)


class FocalLoss(nn.Module):
    def __init__(
        self,
        *,
        include_background=True,
        to_onehot_y=False,
        gamma=2.0,
        alpha=None,
        weight=None,
        reduction="mean",
        use_softmax=False,
    ):
        super().__init__()
        self.include_background, self.to_onehot_y = include_background, to_onehot_y
        self.gamma, self.alpha, self.use_softmax = gamma, alpha, use_softmax
        self.reduction = reduction
        self.register_buffer("weight", None if weight is None else torch.as_tensor(weight))

    def forward(self, pred, target):
        pred = pred.to(torch.promote_types(pred.dtype, torch.float32))
        y = _target(pred, target, self.to_onehot_y)
        if not self.include_background and pred.shape[1] > 1:
            pred, y = pred[:, 1:], y[:, 1:]
        if self.use_softmax:
            logp = F.log_softmax(pred, dim=1)
            loss = -y * (1 - logp.exp()).pow(self.gamma) * logp
            if self.alpha is not None and self.include_background:
                loss = torch.cat(((1 - self.alpha) * loss[:, :1], self.alpha * loss[:, 1:]), dim=1)
        else:
            ce = F.binary_cross_entropy_with_logits(pred, y, reduction="none")
            loss = ce * torch.sigmoid(pred * (1 - 2 * y)).pow(self.gamma)
            if self.alpha is not None:
                loss = loss * (y * self.alpha + (1 - y) * (1 - self.alpha))
        if self.weight is not None:
            loss = loss * self.weight.to(loss).reshape(1, -1, *([1] * (pred.ndim - 2)))
        if self.reduction == "sum":
            loss = loss.flatten(2).mean(2)
        return _reduce(loss, self.reduction)


class DiceCELoss(nn.Module):
    def __init__(
        self,
        *,
        lambda_dice=1.0,
        lambda_ce=1.0,
        weight=None,
        reduction="mean",
        label_smoothing=0.0,
        include_background=True,
        **kwargs,
    ):
        super().__init__()
        self.lambda_dice, self.lambda_ce = lambda_dice, lambda_ce
        weights = None if weight is None else torch.as_tensor(weight, dtype=torch.float32)
        dice_weight = weights if include_background or weights is None else weights[1:]
        self.dice = DiceLoss(
            weight=dice_weight, reduction=reduction, include_background=include_background, **kwargs
        )
        self.cross_entropy = CrossEntropyLossWrapper(
            weight=weights, reduction=reduction, label_smoothing=label_smoothing
        )
        self.binary_cross_entropy = nn.BCEWithLogitsLoss(pos_weight=weights, reduction=reduction)

    def forward(self, pred, target):
        ce = (
            self.cross_entropy(pred, target)
            if pred.shape[1] > 1
            else self.binary_cross_entropy(pred, target.to(pred.dtype))
        )
        return self.lambda_dice * self.dice(pred, target) + self.lambda_ce * ce


class DiceFocalLoss(nn.Module):
    def __init__(self, *, lambda_dice=1.0, lambda_focal=1.0, gamma=2.0, alpha=None, **kwargs):
        super().__init__()
        self.lambda_dice, self.lambda_focal = lambda_dice, lambda_focal
        self.dice = DiceLoss(**kwargs)
        shared = {
            k: v
            for k, v in kwargs.items()
            if k in ("weight", "include_background", "to_onehot_y", "reduction")
        }
        self.focal = FocalLoss(gamma=gamma, alpha=alpha, **shared)

    def forward(self, pred, target):
        return self.lambda_dice * self.dice(pred, target) + self.lambda_focal * self.focal(
            pred, target
        )
