"""
PyTorch Lightning trainer utilities for PyTorch Connectomics.

This module provides Lightning trainer factory functions with:
- OmegaConf configuration
- Modern callbacks (checkpointing, early stopping, logging)
- Distributed training support
- Mixed precision training
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import CSVLogger, Logger, TensorBoardLogger
from pytorch_lightning.plugins.environments import LightningEnvironment
from pytorch_lightning.strategies import DDPStrategy

from ...config import Config
from ...config.hardware import get_accelerator_device_count, resolve_accelerator_type
from ...config.schema.monitor import normalize_progress_bar
from ...utils.torch_safe_globals import register_torch_safe_globals
from .callbacks import (
    EMAWeightsCallback,
    OptimizerStepCheckpoint,
    TrainMetricsConsoleCallback,
    ValidationReseedingCallback,
    VisualizationCallback,
)

_log = logging.getLogger(__name__)

register_torch_safe_globals()


def _select_ddp_strategy_kwargs(cfg) -> dict:
    """Keep unused-parameter detection unless the configured graph permits disabling it."""
    return {
        "find_unused_parameters": bool(
            cfg.model.loss.deep_supervision
            or cfg.optimization.ddp_find_unused_parameters
            or (
                cfg.model.arch.type.startswith("mednext")
                # Named heads bypass the trunk's trainable out_0 projection.
                and (not cfg.model.mednext_freeze_dummy_tensor or cfg.model.heads)
            )
        ),
        "static_graph": cfg.optimization.ddp_static_graph,
    }


def create_trainer(
    cfg: Config,
    run_dir: Optional[Path] = None,
    fast_dev_run: bool = False,
    ckpt_path: Optional[str] = None,
    mode: str = "train",
) -> pl.Trainer:
    """
    Create PyTorch Lightning Trainer.

    Step validation intervals count optimizer updates and are converted to
    training batches using the configured gradient accumulation factor.

    Args:
        cfg: Config object
        run_dir: Directory for this training run (required for mode='train')
        fast_dev_run: Whether to run quick debug mode
        ckpt_path: Path to checkpoint for resuming (used to extract best_score)
        mode: 'train' or 'test' - determines which system config to use

    Returns:
        Configured Trainer instance
    """
    _log.info(f"Creating Lightning trainer (mode={mode})...")

    # Setup callbacks (only for training mode)
    callbacks = []

    if mode == "train":
        if run_dir is None:
            raise ValueError("run_dir is required when mode='train'")

        # Setup checkpoint directory
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # With top-k disabled, Lightning 2.6 can defer save_last until train end.
        # For a rolling epoch checkpoint, write one stable file on every epoch.
        checkpoint = cfg.monitor.checkpoint
        rolling = (
            checkpoint.save_top_k == 0
            and checkpoint.save_last
            and checkpoint.save_on_train_epoch_end
            and checkpoint.save_every_n_epochs == 1
        )
        checkpoint_callback = ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="last" if rolling else checkpoint.checkpoint_filename,
            monitor=None if rolling else checkpoint.monitor,
            mode=checkpoint.mode,
            save_top_k=1 if rolling else checkpoint.save_top_k,
            save_last=False if rolling else checkpoint.save_last,
            enable_version_counter=not rolling,
            every_n_epochs=checkpoint.save_every_n_epochs,
            verbose=False,
            save_on_train_epoch_end=checkpoint.save_on_train_epoch_end,
        )
        callbacks.append(checkpoint_callback)

        save_every_n_steps = getattr(cfg.monitor.checkpoint, "save_every_n_steps", None)
        if save_every_n_steps is not None and int(save_every_n_steps) > 0:
            step_checkpoint_callback = OptimizerStepCheckpoint(
                dirpath=str(checkpoint_dir),
                filename=getattr(
                    cfg.monitor.checkpoint,
                    "step_checkpoint_filename",
                    "{step:08d}",
                ),
                monitor=None,
                save_top_k=-1,
                save_last=False,
                every_n_train_steps=int(save_every_n_steps),
                every_n_epochs=0,
                verbose=False,
                save_on_train_epoch_end=False,
            )
            callbacks.append(step_checkpoint_callback)
            _log.info("  Step checkpoints: every %d train steps", int(save_every_n_steps))

        # Early stopping (training only)
        if cfg.monitor.early_stopping.enabled:
            monitor_metric = str(cfg.monitor.early_stopping.monitor)
            check_on_train_epoch_end = monitor_metric.startswith("train")
            early_stop_callback = EarlyStopping(
                monitor=monitor_metric,
                patience=cfg.monitor.early_stopping.patience,
                mode=cfg.monitor.early_stopping.mode,
                min_delta=cfg.monitor.early_stopping.min_delta,
                verbose=False,
                check_on_train_epoch_end=check_on_train_epoch_end,
                check_finite=cfg.monitor.early_stopping.check_finite,  # Stop on NaN/inf
                stopping_threshold=cfg.monitor.early_stopping.threshold,
                divergence_threshold=cfg.monitor.early_stopping.divergence_threshold,
                strict=False,  # Don't crash if metric not available (wait for it)
            )
            callbacks.append(early_stop_callback)

        # Visualization callback (training only, end-of-epoch only)
        if cfg.monitor.logging.images.enabled:
            vis_callback = VisualizationCallback(
                cfg=cfg,
                include_val=cfg.monitor.logging.images.include_val,
                max_images=cfg.monitor.logging.images.max_images,
                num_slices=cfg.monitor.logging.images.num_slices,
                slice_sampling=cfg.monitor.logging.images.slice_sampling,
                log_every_n_epochs=cfg.monitor.logging.images.log_every_n_epochs,
            )
            callbacks.append(vis_callback)
            log_freq = cfg.monitor.logging.images.log_every_n_epochs
            _log.info(f"  Visualization: Enabled (every {log_freq} epoch(s))")
        else:
            _log.info("  Visualization: Disabled")

        # EMA weights for stabler validation
        ema_cfg = getattr(cfg.optimization, "ema", None)
        if ema_cfg and getattr(ema_cfg, "enabled", False):
            ema_callback = EMAWeightsCallback(
                decay=getattr(ema_cfg, "decay", 0.999),
                warmup_steps=getattr(ema_cfg, "warmup_steps", 0),
                validate_with_ema=getattr(ema_cfg, "validate_with_ema", True),
                device=getattr(ema_cfg, "device", None),
                copy_buffers=getattr(ema_cfg, "copy_buffers", True),
            )
            callbacks.append(ema_callback)
            _log.info(
                f"  EMA: Enabled (decay={ema_cfg.decay}, warmup_steps={ema_cfg.warmup_steps}, "
                f"validate_with_ema={ema_cfg.validate_with_ema})"
            )

        # [FIX 1 - PROPER IMPLEMENTATION] Validation reseeding callback
        # Reseeds validation datasets before each validation pass on all ranks.
        val_check_unit_for_reseed = str(
            getattr(cfg.optimization, "val_check_interval_unit", "epoch")
        ).lower()
        validation_reseeding_callback = ValidationReseedingCallback(
            base_seed=cfg.system.seed,
            log_fingerprint=False,
            log_all_ranks=False,
            verbose=False,
            step_interval=(val_check_unit_for_reseed == "step"),
        )
        callbacks.append(validation_reseeding_callback)
        _log.info(f"  Validation Reseeding: Enabled (base_seed={cfg.system.seed})")

        # Epoch losses in the console log survive even if the run directory is lost.
        callbacks.append(TrainMetricsConsoleCallback())

    # Setup logger.
    # Train: keep TensorBoard logs in run_dir/logs.
    # Test/tune: disable logger so no logs/ folder is created in results output directories.
    logger: bool | list[Logger] = False
    if mode == "train":
        if run_dir is None:
            raise ValueError("run_dir is required when mode='train'")

        # TensorBoard stays first: image logging uses trainer.logger.experiment.
        # logs/csv/metrics.csv is a plain-text copy of every logged scalar.
        logger = [
            TensorBoardLogger(
                save_dir=str(run_dir),
                name="",  # No name subdirectory
                version="logs",  # Logs go directly to run_dir/logs/
            ),
        ]
        if cfg.monitor.logging.csv:
            logger.append(CSVLogger(save_dir=str(run_dir / "logs"), name="", version="csv"))
        _log.info("Logs saved to %s/logs/", run_dir)

    progress = normalize_progress_bar(cfg.monitor.logging.progress_bar)
    show_progress = sys.stdout.isatty() if progress == "auto" else progress == "true"

    # Create trainer
    system_cfg = cfg.system

    configured_device_ids = getattr(system_cfg, "device_ids", None)
    if configured_device_ids is not None:
        device_ids = [int(device_id) for device_id in configured_device_ids]
        if not device_ids:
            raise ValueError("system.device_ids must be non-empty when specified")
        requested_devices = len(device_ids)
    else:
        device_ids = None
        requested_devices = int(system_cfg.num_gpus)

    if requested_devices > 0:
        accelerator_type = resolve_accelerator_type(getattr(system_cfg, "accelerator", "auto"))
        available_devices = get_accelerator_device_count(accelerator_type)
        if device_ids is not None:
            invalid_ids = [d for d in device_ids if d < 0 or d >= available_devices]
            if invalid_ids:
                raise RuntimeError(
                    f"system.device_ids={device_ids} contains out-of-range device ordinal(s) "
                    f"{invalid_ids} for {accelerator_type} "
                    f"({available_devices} device(s) available)"
                )
        elif requested_devices > available_devices:
            raise RuntimeError(
                f"system.num_gpus={requested_devices} requested for {accelerator_type}, "
                f"but only {available_devices} device(s) are available"
            )
    else:
        accelerator_type = "cpu"

    lightning_accelerator = "gpu" if accelerator_type == "cuda" else accelerator_type
    trainer_precision = cfg.optimization.precision
    if accelerator_type == "mps" and str(trainer_precision) not in {"32", "32-true"}:
        _log.warning(
            "MPS does not reliably support Lightning mixed precision; "
            "using precision='32-true' instead of %r",
            trainer_precision,
        )
        trainer_precision = "32-true"

    if (
        cfg.optimization.gradient_clip_val is not None
        and cfg.optimization.gradient_clip_val > 0
        and cfg.optimization.optimizer.name.lower() in {"adam", "adamw"}
        and cfg.optimization.optimizer.fused
        and requested_devices > 0
        and accelerator_type == "cuda"
        and torch.cuda.is_available()
        and str(trainer_precision) in {"16-mixed", "16", "fp16"}
    ):
        raise ValueError(
            "optimization.optimizer.fused=true cannot be combined with "
            "optimization.gradient_clip_val > 0 under fp16 GradScaler precision; "
            "use bf16-mixed precision or set optimization.optimizer.fused=false"
        )

    # Check if anomaly detection is enabled (useful for debugging NaN)
    detect_anomaly = getattr(cfg.monitor, "detect_anomaly", False)
    if detect_anomaly:
        _log.warning("PyTorch anomaly detection ENABLED (training will be slower)")
        _log.warning("      This helps pinpoint the exact operation causing NaN in backward pass")

    # Configure DDP strategy for multi-GPU training with deep supervision
    strategy = "auto"  # Default strategy
    if requested_devices > 1:
        ddp_kwargs = _select_ddp_strategy_kwargs(cfg)
        _log.info("DDP strategy: %s", ddp_kwargs)
        strategy = DDPStrategy(**ddp_kwargs)

    # [FIX 2] Implement TRUE step-based training
    # PyTorch Lightning stops when EITHER max_epochs OR max_steps is reached
    # To ensure step-based training works correctly, we must disable epochs when using steps
    max_steps_cfg = getattr(cfg.optimization, "max_steps", None)
    if max_steps_cfg is not None and max_steps_cfg > 0:
        # Step-based training: disable epoch limit
        max_epochs = -1  # -1 means unlimited epochs
        max_steps = max_steps_cfg
        training_mode = f"step-based ({max_steps:,} steps)"
    else:
        # Epoch-based training: disable step limit
        max_epochs = cfg.optimization.max_epochs
        max_steps = -1  # -1 means unlimited steps
        training_mode = f"epoch-based ({max_epochs} epochs)"

    # Treat optimization.val_check_interval as epoch interval by default.
    # BANIS-style reproduction can opt into true step-based validation.
    val_check_cfg = cfg.optimization.val_check_interval
    if isinstance(val_check_cfg, float):
        if not val_check_cfg.is_integer():
            raise ValueError(
                "optimization.val_check_interval must be an integer number of epochs/steps "
                f"(got {val_check_cfg})."
            )
        val_check_interval = int(val_check_cfg)
    else:
        val_check_interval = int(val_check_cfg)

    if val_check_interval < 1:
        raise ValueError(
            f"optimization.val_check_interval must be >= 1 (got {val_check_interval})."
        )

    val_check_unit = str(getattr(cfg.optimization, "val_check_interval_unit", "epoch")).lower()
    if val_check_unit not in {"epoch", "step"}:
        raise ValueError(
            "optimization.val_check_interval_unit must be 'epoch' or 'step' "
            f"(got {val_check_unit!r})."
        )
    trainer_val_check_interval: int | float
    if val_check_unit == "step":
        check_val_every_n_epoch = None
        # Lightning counts training batches here; configured steps count optimizer updates.
        trainer_val_check_interval = val_check_interval * cfg.optimization.accumulate_grad_batches
        _log.info(
            "  Validation: every %d optimizer step(s) (%d training batches)",
            val_check_interval,
            trainer_val_check_interval,
        )
    else:
        check_val_every_n_epoch = val_check_interval
        trainer_val_check_interval = 1.0
        _log.info(f"  Validation: every {check_val_every_n_epoch} epoch(s)")

    # In Slurm jobs launched with ntasks=1, force local process spawning for multi-GPU
    # so Lightning uses world_size=devices instead of treating Slurm as externally launched DDP.
    # For independent single-device test shards under Slurm, prevent SLURMEnvironment
    # from validating/enforcing multi-task DDP.
    plugins = None
    slurm_ntasks = os.environ.get("SLURM_NTASKS")
    if accelerator_type == "cuda" and requested_devices > 1 and slurm_ntasks == "1":
        plugins = [LightningEnvironment()]
        _log.info("  Launch mode: local multi-GPU spawn (SLURM_NTASKS=1)")
    elif device_ids is not None and len(device_ids) == 1 and slurm_ntasks is not None:
        plugins = [LightningEnvironment()]
        _log.info(
            "  Launch mode: independent single-device shard (device_ids=%s, SLURM_NTASKS=%s)",
            device_ids,
            slurm_ntasks,
        )

    trainer_devices: int | list[int] = (
        device_ids
        if device_ids is not None
        else (requested_devices if requested_devices > 0 else 1)
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        max_steps=max_steps,
        accelerator=lightning_accelerator,
        devices=trainer_devices,
        strategy=strategy,
        # Affects only networks with batch normalization.
        sync_batchnorm=requested_devices > 1,
        precision=trainer_precision,
        benchmark=cfg.optimization.benchmark,
        deterministic=cfg.optimization.deterministic,
        gradient_clip_val=cfg.optimization.gradient_clip_val,
        accumulate_grad_batches=cfg.optimization.accumulate_grad_batches,
        check_val_every_n_epoch=check_val_every_n_epoch,
        val_check_interval=trainer_val_check_interval,
        num_sanity_val_steps=cfg.optimization.num_sanity_val_steps,
        log_every_n_steps=cfg.optimization.log_every_n_steps,
        callbacks=callbacks,
        logger=logger,
        fast_dev_run=bool(fast_dev_run),
        detect_anomaly=detect_anomaly,
        enable_progress_bar=show_progress,
        plugins=plugins,
        use_distributed_sampler=mode not in ("test", "tune-test"),
    )

    _log.info(f"  Training mode: {training_mode}")
    _log.info(
        "  Devices: %s (%s, %s mode)",
        trainer_devices,
        accelerator_type,
        mode,
    )
    _log.info(f"  Precision: {trainer_precision}")

    return trainer


__all__ = [
    "create_trainer",
]
