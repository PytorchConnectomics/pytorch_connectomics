from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class CheckpointConfig:
    """Model checkpointing configuration (checkpoint-specific knobs only).

    The run output base lives at the top-level ``Config.save_path``
    (sibling of ``monitor``, ``inference``, ``decoding``, ``tune``). The
    runtime layer composes ``<save_path>/<timestamp>/checkpoints`` for
    train mode; test/tune modes derive their output dir from
    ``--checkpoint`` and ignore ``save_path``.
    """

    monitor: str = "val_loss"
    mode: str = "min"  # "min" or "max"
    save_top_k: int = 3
    save_last: bool = True
    filename: Optional[str] = None
    checkpoint_filename: str = "{epoch:03d}-{train_loss_total_epoch:.4f}"
    save_every_n_epochs: int = 1
    save_every_n_steps: Optional[int] = None
    step_checkpoint_filename: str = "{step:08d}"
    save_on_train_epoch_end: bool = True


@dataclass
class EarlyStoppingConfig:
    """Early stopping configuration."""

    enabled: bool = False
    monitor: str = "val_loss"
    mode: str = "min"
    patience: int = 100
    min_delta: float = 0.0001
    check_finite: bool = True
    threshold: Optional[float] = 0.02
    divergence_threshold: Optional[float] = 2.0


@dataclass
class ImageLoggingConfig:
    """Image logging configuration."""

    enabled: bool = False
    include_val: bool = False
    interval: str = "epoch"  # "step" or "epoch"
    max_images: int = 4
    num_slices: int = 4
    slice_sampling: str = "uniform"  # "uniform" or "consecutive"
    log_every_n_epochs: int = 1
    max_channels: int = 12
    channels: Optional[Tuple[int, ...]] = None
    channel_mode: str = "all"  # "argmax", "all", or "selected"
    selected_channels: Optional[List[int]] = None
    head: Optional[str] = None


def normalize_progress_bar(value: str) -> str:
    progress = value.strip().lower() if isinstance(value, str) else ""
    if progress not in ("auto", "true", "false"):
        raise ValueError("monitor.logging.progress_bar must be 'auto', 'true' or 'false'")
    return progress


def validate_nan_check_interval(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("monitor.nan_detection.check_every_n_steps must be >= 1")


@dataclass
class LoggingConfig:
    """Logging behavior configuration."""

    csv: bool = True
    progress_bar: str = "auto"
    detailed_losses: bool = True
    images: ImageLoggingConfig = field(default_factory=ImageLoggingConfig)


@dataclass
class NaNDetectionConfig:
    """NaN/Inf detection and debugging configuration."""

    enabled: bool = True
    # Larger intervals allow unchecked optimizer updates between checks.
    check_every_n_steps: int = 1
    debug_on_nan: bool = True


@dataclass
class WandbConfig:
    """Weights & Biases backend configuration."""

    use_wandb: bool = False
    project: str = "connectomics"
    entity: Optional[str] = None
    tags: Optional[Tuple[str, ...]] = None
    name: Optional[str] = None


@dataclass
class MonitorConfig:
    """Monitoring and logging configuration.

    Configuration for experiment monitoring including checkpointing,
    early stopping, TensorBoard logging, and optional Weights & Biases integration.
    """

    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    nan_detection: NaNDetectionConfig = field(default_factory=NaNDetectionConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    detect_anomaly: bool = False
