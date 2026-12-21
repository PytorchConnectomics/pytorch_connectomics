"""
Adaptive loss balancing strategies for multi-task learning.

Supports:
- Uncertainty weighting (Kendall et al. 2018): learns log-variance per task
- GradNorm (Chen et al. 2018): balances tasks by matching gradient norms
"""

from __future__ import annotations

import warnings
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _select_shared_parameters(
    losses: Sequence[torch.Tensor], candidates: Sequence[nn.Parameter]
) -> List[nn.Parameter]:
    """
    Select the last shared weight tensor for GradNorm gradient measurement.

    A candidate is shared when every task loss sends a nonzero gradient to at
    least one common element of it. This excludes per-task heads (gradient from
    one task only) and a multi-channel output conv whose channels belong to
    different tasks (per-task gradients touch disjoint rows).

    Args:
        losses: Per-task losses with the autograd graph attached.
        candidates: Parameters in model registration order.

    Returns:
        ``[parameter]``, or ``[]`` when no candidate is shared by all tasks.
    """
    candidates = list(candidates)
    if not candidates or len(losses) == 0:
        return []
    shared = [torch.ones_like(p, dtype=torch.bool) for p in candidates]
    for loss in losses:
        if not loss.requires_grad:
            return []
        grads = torch.autograd.grad(loss, candidates, retain_graph=True, allow_unused=True)
        for mask, grad in zip(shared, grads):
            if grad is None:
                mask.zero_()
            else:
                mask &= grad != 0
    for param, mask in zip(reversed(candidates), reversed(shared)):
        if bool(mask.any()):
            return [param]
    return []


class BaseLossWeighter(nn.Module):
    """Interface for loss weighting strategies."""

    def combine(
        self,
        losses: Sequence[torch.Tensor],
        names: Sequence[str],
        stage: str,
        task_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Combine task losses into a single scalar.

        Args:
            losses: Iterable of task losses (unweighted).
            names: Task names (same order as losses) for logging.
            stage: "train" or "val" (used for conditional logic/logging).

        Returns:
            total_loss: Scalar loss used for backprop.
            weights: Tensor of weights applied per task (for logging).
            log_dict: Additional logs related to weighting.
        """
        raise NotImplementedError


class UncertaintyLossWeighter(BaseLossWeighter):
    """Learned uncertainty weighting (Kendall et al., 2018)."""

    def __init__(self, num_tasks: int, log_var_bounds: Tuple[float, float] = (-10.0, 10.0)):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        self.log_var_bounds = log_var_bounds

    def combine(
        self,
        losses: Sequence[torch.Tensor],
        names: Sequence[str],
        stage: str,
        task_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        loss_tensor = torch.stack(list(losses))
        clamped_log_vars = self.log_vars.clamp(self.log_var_bounds[0], self.log_var_bounds[1])
        if task_indices is not None:
            idx_t = torch.as_tensor(
                list(task_indices), device=clamped_log_vars.device, dtype=torch.long
            )
            clamped_log_vars = clamped_log_vars.index_select(0, idx_t)
        elif len(losses) != int(clamped_log_vars.numel()):
            raise ValueError(
                f"UncertaintyLossWeighter expected {int(clamped_log_vars.numel())} task losses "
                f"(or explicit task_indices), got {len(losses)}."
            )
        weights = torch.exp(-clamped_log_vars)

        # Standard homoscedastic uncertainty formulation
        weighted_losses = 0.5 * weights * loss_tensor
        reg_term = 0.5 * clamped_log_vars
        reg_sum = reg_term.sum()
        total_loss = weighted_losses.sum() + reg_sum

        weights_detached = weights.detach()
        log_dict = {
            f"{stage}_loss_uncertainty/{name}_weight": weight
            for name, weight in zip(names, weights_detached)
        }
        log_dict[f"{stage}_loss_uncertainty/reg"] = reg_sum.detach()
        return total_loss, weights_detached, log_dict


class GradNormLossWeighter(BaseLossWeighter):
    """GradNorm (Chen et al., 2018) for balancing task training rates."""

    initial_losses: torch.Tensor

    def __init__(
        self,
        num_tasks: int,
        alpha: float = 0.5,
        gradnorm_lambda: float = 1.0,
        shared_parameters: Optional[Iterable[nn.Parameter]] = None,
        candidate_parameters: Optional[Iterable[nn.Parameter]] = None,
    ):
        super().__init__()
        self.alpha = alpha
        self.gradnorm_lambda = gradnorm_lambda
        self.task_weights = nn.Parameter(torch.ones(num_tasks))
        # All-zero means "not recorded yet" (recorded values are clamped >= 1e-12).
        # A fixed-shape buffer keeps the state dict loadable into a fresh weighter.
        self.register_buffer("initial_losses", torch.zeros(num_tasks))
        self._initial_losses_ready = False
        self.shared_parameters = list(shared_parameters) if shared_parameters is not None else []
        # When no explicit shared_parameters are given, the shared parameter is
        # picked from these candidates at the first training call (see
        # _select_shared_parameters) and cached in self.shared_parameters.
        self.candidate_parameters = (
            list(candidate_parameters) if candidate_parameters is not None else []
        )

    def _normalized_weights(self) -> torch.Tensor:
        # Keep weights positive and with constant sum for stability
        raw = torch.relu(self.task_weights)
        return raw * (len(raw) / (raw.sum() + 1e-6))

    def combine(
        self,
        losses: Sequence[torch.Tensor],
        names: Sequence[str],
        stage: str,
        task_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        losses_tensor = torch.stack(list(losses))
        full_weights = self._normalized_weights()
        idx_t: Optional[torch.Tensor] = None
        if task_indices is not None:
            idx_t = torch.as_tensor(
                list(task_indices), device=full_weights.device, dtype=torch.long
            )
            weights = full_weights.index_select(0, idx_t)
        elif len(losses) != int(full_weights.numel()):
            raise ValueError(
                f"GradNormLossWeighter expected {int(full_weights.numel())} task losses "
                f"(or explicit task_indices), got {len(losses)}."
            )
        else:
            weights = full_weights

        # Detach weights in the model objective so task losses only differentiate
        # w.r.t. model parameters and never leak gradients into self.task_weights.
        weighted_losses = weights.detach() * losses_tensor
        total_weighted_loss = weighted_losses.sum()

        is_partial = idx_t is not None and int(idx_t.numel()) != int(full_weights.numel())
        is_train = self.training and stage == "train" and len(losses_tensor) > 0 and not is_partial
        if is_train and not self.shared_parameters and self.candidate_parameters:
            self.shared_parameters = _select_shared_parameters(losses, self.candidate_parameters)
            if not self.shared_parameters:
                warnings.warn(
                    "GradNorm found no parameter receiving gradient from every task loss; "
                    "task weights are not updated this step.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # No GradNorm updates during validation/inference, partial DS subsets, or without shared params
        weights_detached = weights.detach()
        if not is_train or not self.shared_parameters:
            log_dict = {
                f"{stage}_loss_gradnorm/{name}_weight": w_val
                for name, w_val in zip(names, weights_detached)
            }
            return total_weighted_loss, weights_detached, log_dict

        # Track initial losses for relative training rates (synced across DDP ranks)
        if not self._initial_losses_ready:
            init_losses = losses_tensor.detach().clone()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(init_losses, op=torch.distributed.ReduceOp.AVG)
            # Preserve restored losses without synchronizing a device boolean every batch.
            self.initial_losses.copy_(
                torch.where(
                    self.initial_losses.any(), self.initial_losses, init_losses.clamp_min(1e-12)
                )
            )
            self._initial_losses_ready = True

        # Compute gradient norms for each task on a small shared parameter set
        base_grad_norms = []
        for loss in losses:
            grads = torch.autograd.grad(
                loss,
                self.shared_parameters,
                retain_graph=True,
                allow_unused=True,
            )
            grad_values = [g.norm() for g in grads if g is not None]
            if len(grad_values) == 0:
                grad_norm = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)
            else:
                grad_norm = torch.stack(grad_values).mean()
            base_grad_norms.append(grad_norm.detach())

        base_grad_norms = torch.stack(base_grad_norms)
        weighted_grad_norms = weights * base_grad_norms
        grad_norm_mean = weighted_grad_norms.mean()

        # Relative inverse training rates (clamped so non-positive losses never yield NaN)
        denom = self.initial_losses.clamp_min(1e-12)
        loss_ratios = (losses_tensor.detach() / denom).clamp_min(1e-12)
        loss_ratio_mean = loss_ratios.mean().clamp_min(1e-12)
        relative_rates = (loss_ratios / loss_ratio_mean).clamp_min(1e-12)

        # Detach target_grad_norms so gradients do not flow back through grad_norm_mean
        target_grad_norms = (grad_norm_mean.detach() * (relative_rates**self.alpha)).detach()

        grad_norm_loss = F.l1_loss(weighted_grad_norms, target_grad_norms)
        total_loss = total_weighted_loss + self.gradnorm_lambda * grad_norm_loss

        log_dict = {
            f"{stage}_loss_gradnorm/{name}_weight": weight
            for name, weight in zip(names, weights_detached)
        }
        log_dict[f"{stage}_loss_gradnorm/reg"] = grad_norm_loss.detach()
        return total_loss, weights_detached, log_dict


def build_loss_weighter(
    cfg, num_tasks: int, model: Optional[nn.Module] = None
) -> Optional[BaseLossWeighter]:
    """
    Build a loss weighting strategy from config.

    Args:
        cfg: OmegaConf config.
        num_tasks: Number of task losses to balance.
        model: Model (for GradNorm shared-parameter selection).

    Returns:
        Loss weighter module or None (for static weights).
    """
    if not hasattr(cfg, "model") or not hasattr(cfg.model, "loss"):
        return None

    loss_cfg = getattr(cfg.model, "loss", None)
    if loss_cfg is None:
        return None

    # Prefer the schema-defined nested loss_balancing block, but keep support
    # for older flat configs that placed strategy fields directly under model.loss.
    lb_cfg = getattr(loss_cfg, "loss_balancing", None)
    if lb_cfg is None or getattr(lb_cfg, "strategy", None) is None:
        lb_cfg = loss_cfg

    strategy = getattr(lb_cfg, "strategy", None)
    if strategy is None:
        return None

    strategy = strategy.lower()
    if strategy == "uncertainty":
        return UncertaintyLossWeighter(num_tasks)

    if strategy == "gradnorm":
        trainable = [p for p in model.parameters() if p.requires_grad] if model is not None else []
        param_strategy = (getattr(lb_cfg, "gradnorm_parameter_strategy", "last") or "last").lower()
        shared_params: List[nn.Parameter] = []
        candidate_params: List[nn.Parameter] = []
        if param_strategy == "first":
            shared_params = trainable[:1]
        elif param_strategy == "all":
            shared_params = trainable
        else:
            # "last": the last weight tensor (ndim >= 2) shared by every task,
            # resolved from the task-loss gradients at the first training step.
            candidate_params = [p for p in trainable if p.ndim >= 2]
        return GradNormLossWeighter(
            num_tasks=num_tasks,
            alpha=getattr(lb_cfg, "gradnorm_alpha", 0.5),
            gradnorm_lambda=getattr(lb_cfg, "gradnorm_lambda", 1.0),
            shared_parameters=shared_params,
            candidate_parameters=candidate_params,
        )

    raise ValueError(f"Unknown loss balancing strategy: {strategy}")
