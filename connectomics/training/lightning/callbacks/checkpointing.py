"""Step-based checkpointing and LR resync after resume."""

from __future__ import annotations

import logging
from typing import Any

import pytorch_lightning as pl
from pytorch_lightning import Callback
from pytorch_lightning.callbacks import ModelCheckpoint

logger = logging.getLogger(__name__)


class OptimizerStepCheckpoint(ModelCheckpoint):
    """Run periodic batch-end checkpointing only when ``global_step`` advances.

    Lightning does not restore its last-saved-step guard. Without this guard,
    the first resumed accumulation microbatch can overwrite the checkpoint
    from which training resumed, before the next optimizer step completes.
    """

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        super().on_train_start(trainer, pl_module)
        # Loop progress is restored after on_fit_start and before this hook.
        self._last_observed_step = int(trainer.global_step)

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        step = int(trainer.global_step)
        if step <= self._last_observed_step:
            return
        self._last_observed_step = step
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)


class ResyncLRToSchedulerCallback(Callback):
    """Re-apply each scheduler's current LR to its optimizer when training starts.

    After ``--reset-scheduler`` Lightning restores the optimizer state (carrying the old
    LR) over a freshly built scheduler, and after ``--reset-optimizer`` a fresh optimizer
    sits at base LR beside a restored scheduler. Either way the first interval would run
    at the wrong LR (e.g. skipping warmup) until the scheduler's next step.
    """

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        for config in trainer.lr_scheduler_configs:
            scheduler = config.scheduler
            if not hasattr(scheduler, "get_last_lr"):
                continue
            for group, lr in zip(scheduler.optimizer.param_groups, scheduler.get_last_lr()):
                group["lr"] = lr
