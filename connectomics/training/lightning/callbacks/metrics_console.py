"""Plain-text epoch metrics for runs whose only durable record is the console log."""

from __future__ import annotations

import json
import math

import pytorch_lightning as pl
from pytorch_lightning import Callback

PREFIX = "[train-metrics]"


def _scalar(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else repr(value)


class TrainMetricsConsoleCallback(Callback):
    """Print one JSON line of epoch-level training scalars from global rank zero.

    Training losses are logged with ``sync_dist=False``, so the epoch means
    describe rank zero's batches only; the line says so in ``scope``.
    """

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not trainer.is_global_zero:
            return
        record = {
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "scope": "rank0",
        }
        for name, value in sorted(trainer.callback_metrics.items()):
            if name.startswith("train") and name.endswith("_epoch"):
                record[name] = _scalar(value)
        if trainer.optimizers:
            record["lr"] = _scalar(trainer.optimizers[0].param_groups[0]["lr"])
        # Begin a fresh line: a non-TTY progress bar leaves the cursor mid-line.
        print("\n" + PREFIX + " " + json.dumps(record, sort_keys=True), flush=True)
