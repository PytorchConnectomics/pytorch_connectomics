"""
Lightning training package.

Exports Lightning-specific modules (model, data, trainer, callbacks, config/utils).
"""

from .callbacks import (
    EMAWeightsCallback,
    ValidationReseedingCallback,
    VisualizationCallback,
)
from .data import ConnectomicsDataModule, SimpleDataModule
from .data_factory import create_datamodule
from .model import ConnectomicsModule
from .runtime import cleanup_run_directory, modify_checkpoint_state, setup_run_directory
from .trainer import create_trainer
from .utils import (
    extract_best_score_from_checkpoint,
    setup_seed_everything,
)

__all__ = [
    "ConnectomicsModule",
    "ConnectomicsDataModule",
    "SimpleDataModule",
    "create_trainer",
    "VisualizationCallback",
    "EMAWeightsCallback",
    "ValidationReseedingCallback",
    "create_datamodule",
    "setup_run_directory",
    "cleanup_run_directory",
    "modify_checkpoint_state",
    "setup_seed_everything",
    "extract_best_score_from_checkpoint",
]
