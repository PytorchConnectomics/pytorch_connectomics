"""Exponential moving average of model weights, and loading it from a checkpoint."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
from pytorch_lightning import Callback
from pytorch_lightning.trainer.states import TrainerFn

logger = logging.getLogger(__name__)


def load_ema_state_dict(checkpoint: Dict[str, Any]) -> Optional[Dict[str, torch.Tensor]]:
    """Return the EMA weights stored in ``checkpoint``, keyed like ``model.state_dict()``.

    ``None`` when the run had EMA disabled, or when the checkpoint predates
    :meth:`EMAWeightsCallback.state_dict` (those files only ever held the raw
    training weights, even though ``validate_with_ema`` made the logged ``val_*``
    metrics — and therefore ``ModelCheckpoint``'s ranking — describe the EMA).
    """
    for key, state in (checkpoint.get("callbacks") or {}).items():
        if not isinstance(state, dict) or not str(key).startswith("EMAWeightsCallback"):
            continue
        ema = state.get(EMAWeightsCallback.EMA_STATE_KEY)
        if ema:
            return dict(ema)
    return None


class EMAWeightsCallback(Callback):
    """
    Update EMA weights after optimizer steps and use them for validation during fitting.

    The EMA tensors are checkpointed under this callback's state, for two reasons:

    * **Resume.** ``on_train_start`` seeds the EMA from the live weights, so without
      persisted state every resume silently restarts the average from scratch and
      the configured ``decay`` horizon is a fiction.
    * **Reproducing the logged metric.** With ``validate_with_ema=True`` the
      ``val_*`` scalars — including whatever ``ModelCheckpoint`` monitors — are
      computed on the EMA weights, while ``state_dict`` at save time holds the raw
      training weights (the swap is undone in ``on_validation_epoch_end``, before
      the checkpoint is written). Persisting the EMA keeps those weights loadable;
      see :func:`load_ema_state_dict`.

    Standalone validation and testing use the checkpoint weights selected by the
    model loader; this callback must not overwrite them with a previous fit's EMA.

    Cost: one extra fp32 copy of the model per checkpoint file.
    """

    #: Key under which the EMA weights live inside the callback's checkpoint state.
    EMA_STATE_KEY = "ema_state"

    def __init__(
        self,
        decay: float = 0.999,
        warmup_steps: int = 0,
        validate_with_ema: bool = True,
        device: Optional[str] = None,
        copy_buffers: bool = True,
    ):
        super().__init__()
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.validate_with_ema = validate_with_ema
        self.device = device
        self.copy_buffers = copy_buffers

        self._ema_state: Optional[Dict[str, torch.Tensor]] = None
        self._backup_state: Optional[Dict[str, torch.Tensor]] = None
        self._ema_device: Optional[torch.device] = None
        self._updates: int = 0
        self._last_global_step: int = 0
        self._using_ema: bool = False
        self._restored_state: Optional[Dict[str, torch.Tensor]] = None
        self._restored_updates: Optional[int] = None

    def state_dict(self) -> Dict[str, Any]:
        """EMA tensors (on CPU) + the update counter, for the checkpoint."""
        if self._ema_state is None:
            return {}
        return {
            self.EMA_STATE_KEY: {k: v.detach().cpu().clone() for k, v in self._ema_state.items()},
            "updates": int(self._updates),
            "decay": float(self.decay),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Stash the checkpointed EMA; ``on_train_start`` adopts it instead of reseeding.

        Training starts after Lightning restores both callback state and loop
        progress, including strategies that restore after ``on_fit_start``.
        """
        ema = state_dict.get(self.EMA_STATE_KEY)
        if not ema:
            return
        self._restored_state = {k: v.clone() for k, v in ema.items()}
        self._restored_updates = int(state_dict.get("updates", 0))

    def on_train_start(self, trainer, pl_module):
        self._initialize_ema(pl_module)
        self._last_global_step = trainer.global_step

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs: Dict[str, Any],
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
    ):
        if trainer.global_step <= self._last_global_step or self._ema_state is None:
            return

        self._last_global_step = trainer.global_step
        self._updates += 1
        decay = 0.0 if self._updates <= self.warmup_steps else self.decay
        self._update_ema(pl_module, decay)

    def on_validation_epoch_start(self, trainer, pl_module):
        if (
            trainer.state.fn != TrainerFn.FITTING
            or trainer.sanity_checking
            or not self.validate_with_ema
        ):
            return
        self._apply_ema_weights(pl_module)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.state.fn != TrainerFn.FITTING or trainer.sanity_checking:
            return
        self._restore_original_weights(pl_module)

    def on_fit_end(self, trainer, pl_module):
        self._restore_original_weights(pl_module)

    def _initialize_ema(self, pl_module):
        """Create EMA storage on the desired device, or adopt a restored one."""
        device = torch.device(self.device) if self.device is not None else pl_module.device
        self._ema_device = device

        if self._restored_state is not None:
            live = pl_module.model.state_dict()
            missing = set(live) - set(self._restored_state)
            if missing:
                raise RuntimeError(
                    "Checkpointed EMA state does not match the model: "
                    f"{len(missing)} key(s) missing, e.g. {sorted(missing)[:3]}."
                )
            with torch.no_grad():
                self._ema_state = {
                    name: self._restored_state[name].detach().clone().to(device) for name in live
                }
            self._updates = self._restored_updates or 0
            self._restored_state = None
            self._restored_updates = None
            logger.info("[EMA] resumed from checkpoint (%d prior updates)", self._updates)
            return

        with torch.no_grad():
            self._ema_state = {
                name: tensor.detach().clone().to(device)
                for name, tensor in pl_module.model.state_dict().items()
            }
        self._updates = 0

    def _update_ema(self, pl_module, decay: float):
        """Update EMA weights using the current model parameters."""
        if self._ema_state is None:
            return

        device = self._ema_device or pl_module.device
        groups: dict[Any, Any] = {}
        with torch.no_grad():
            for name, param in pl_module.model.named_parameters():
                if not param.requires_grad:
                    continue
                tensor = param.detach()
                current = self._ema_state.get(name)
                if (
                    current is None
                    or current.device != device
                    or tensor.device != device
                    # Low-precision foreach arithmetic differs from scalar add_ rounding.
                    or (current.dtype, tensor.dtype)
                    in {
                        (torch.float32, torch.bfloat16),
                        (torch.bfloat16, torch.bfloat16),
                    }
                    or not current.is_floating_point()
                    or not tensor.is_floating_point()
                ):
                    self._update_single(name, tensor, decay, device, use_decay=True)
                    continue
                targets, sources = groups.setdefault((current.dtype, tensor.dtype), ([], []))
                targets.append(current)
                sources.append(tensor)
            for targets, sources in groups.values():
                torch._foreach_mul_(targets, decay)
                torch._foreach_add_(targets, sources, alpha=1.0 - decay)

            for name, buffer in pl_module.model.named_buffers():
                if not self.copy_buffers:
                    continue
                self._update_single(name, buffer.detach(), decay, device, use_decay=False)

    def _update_single(
        self, name: str, tensor: torch.Tensor, decay: float, device: torch.device, use_decay: bool
    ):
        if self._ema_state is None:
            return

        tensor = tensor.to(device)
        ema_tensor = self._ema_state.get(name)

        if ema_tensor is None:
            self._ema_state[name] = tensor.clone()
            return

        if ema_tensor.device != device:
            ema_tensor = ema_tensor.to(device)
            self._ema_state[name] = ema_tensor

        if not torch.is_floating_point(ema_tensor) or not use_decay:
            self._ema_state[name] = tensor.clone()
            return

        ema_tensor.mul_(decay).add_(tensor, alpha=1.0 - decay)

    def _apply_ema_weights(self, pl_module):
        """Swap EMA weights into the model for evaluation."""
        if self._ema_state is None or self._using_ema:
            return

        with torch.no_grad():
            self._backup_state = {
                name: tensor.detach().clone()
                for name, tensor in pl_module.model.state_dict().items()
            }

            ema_on_device = {
                name: tensor.to(pl_module.device) for name, tensor in self._ema_state.items()
            }
            pl_module.model.load_state_dict(ema_on_device, strict=True)
            self._using_ema = True

    def _restore_original_weights(self, pl_module):
        """Restore the training weights after evaluation."""
        if not self._using_ema or self._backup_state is None:
            return

        with torch.no_grad():
            pl_module.model.load_state_dict(self._backup_state, strict=True)

        self._backup_state = None
        self._using_ema = False
