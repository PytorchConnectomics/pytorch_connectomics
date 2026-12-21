"""Runtime and checkpoint orchestration helpers for Lightning training."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


CHECKPOINT_LEAF = "checkpoints"


def _resolve_resume_run_directory(resume_checkpoint_path: str) -> Path:
    """Infer the run directory for a resumed training job from a checkpoint path.

    If the checkpoint lives under a ``checkpoints/`` directory, reuse the
    parent run directory. Otherwise, treat the checkpoint's parent as the
    run directory and continue saving checkpoints into
    ``<parent>/checkpoints``.
    """
    checkpoint_path = Path(resume_checkpoint_path).expanduser()
    if checkpoint_path.parent.name == CHECKPOINT_LEAF:
        return checkpoint_path.parent.parent
    return checkpoint_path.parent


def _resolve_global_rank() -> int:
    """Resolve global process rank across single-process, Lightning, torchrun, and Slurm.

    ``LOCAL_RANK`` outranks ``SLURM_PROCID``: under ``sbatch`` + plain ``python``, Lightning's
    subprocess launcher re-execs the script with only ``LOCAL_RANK`` set while every child
    inherits the batch step's ``SLURM_PROCID=0``.
    """
    import os

    for env_key in ("RANK", "LOCAL_RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        raw = os.environ.get(env_key)
        if raw is not None and raw != "":
            try:
                return int(raw)
            except ValueError:
                continue
    return 0


def _timestamp_file(output_base: Path) -> Path:
    """Rank-0 -> other-ranks handoff file, scoped to this launch.

    The scope keeps a file left behind by a killed run from being read by the next
    launch's non-zero ranks before rank 0 replaces it. Slurm job/step ids are shared by
    all ranks; under bare ``torchrun`` (``RANK`` set) all ranks share the agent's PID as
    parent. Lightning's own launcher spawns children only after rank 0 has written.
    """
    import os

    job = os.environ.get("SLURM_JOB_ID")
    if job:
        scope = f".{job}.{os.environ.get('SLURM_STEP_ID', '')}"
    elif os.environ.get("RANK"):
        scope = f".ppid{os.getppid()}"
    else:
        scope = ""
    return output_base / f".latest_timestamp{scope}"


def setup_run_directory(
    mode: str,
    cfg,
    save_path: str,
    resume_checkpoint_path: Optional[str] = None,
):
    """Setup run directory for the requested mode.

    Train-mode rule (formalised):
        ``<output_base>/<start_timestamp>/checkpoints/``
    where ``<output_base>`` is the value of the top-level
    ``cfg.save_path`` (the user-facing field is the base, never the
    leaf). Multi-process coordination uses global rank 0 (works across
    single-process, Lightning spawn, ``torchrun``, and multi-node ``srun``),
    which publishes the run name atomically in a launch-scoped
    ``<output_base>/.latest_timestamp*`` file (see ``_timestamp_file``).

    Test/tune-mode rule: the caller (``checkpoint_dispatch``) already
    resolved the per-checkpoint output directory and passes it here as
    ``save_path``; this function just mkdirs it.

    Args:
        mode: 'train', 'test', 'tune', or 'tune-test'
        cfg: Config object (modified in-place for training mode)
        save_path: Train mode = output base; test/tune mode = the
            already-resolved per-checkpoint output directory.
        resume_checkpoint_path: Checkpoint path for in-place training resume.

    Returns:
        Path: Run directory (timestamped for train, created for tune/test).
    """
    import os
    from datetime import datetime

    from ...config import save_config

    if mode == "train":
        output_base = Path(save_path)
        resume_run_dir = None
        if resume_checkpoint_path:
            resume_run_dir = _resolve_resume_run_directory(resume_checkpoint_path)
            output_base = resume_run_dir.parent

        global_rank = _resolve_global_rank()
        is_primary_rank = global_rank == 0
        timestamp_file = _timestamp_file(output_base)

        if is_primary_rank:
            # Global rank 0 (or single-process run) creates/reuses run_dir and publishes it.
            if resume_run_dir is not None:
                run_dir = resume_run_dir
                logger.info(f"Resuming into existing run directory: {run_dir}")
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                run_dir = output_base / timestamp
                logger.info(f"Run directory: {run_dir}")

            checkpoint_path = run_dir / CHECKPOINT_LEAF
            cfg.save_path = str(checkpoint_path)

            checkpoint_path.mkdir(parents=True, exist_ok=True)

            # Save config to run directory
            config_save_path = run_dir / "config.yaml"
            save_config(cfg, config_save_path)
            logger.info(f"Config saved to: {config_save_path}")

            # Publish timestamp atomically for non-zero DDP ranks to read.
            tmp_timestamp_file = output_base / f".latest_timestamp.tmp.{os.getpid()}"
            tmp_timestamp_file.write_text(run_dir.name)
            os.replace(tmp_timestamp_file, timestamp_file)
        else:
            # Non-zero DDP rank waiting for global rank 0's atomic timestamp file.
            import time

            deadline = time.monotonic() + 30.0
            timestamp = ""
            while time.monotonic() < deadline:
                if timestamp_file.exists():
                    timestamp = timestamp_file.read_text().strip()
                    if timestamp:
                        break
                time.sleep(0.05)
            if not timestamp:
                raise RuntimeError(
                    f"DDP rank {global_rank} timed out waiting for timestamp file "
                    f"({timestamp_file})"
                )
            run_dir = output_base / timestamp
            cfg.save_path = str(run_dir / CHECKPOINT_LEAF)
            logger.info(f"[DDP Rank {global_rank}] Using run directory: {run_dir}")
    elif mode in ["tune", "tune-test"]:
        # For tune modes, create the directory for Optuna outputs
        run_dir = Path(save_path)
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Tuning output directory: {run_dir}")
    elif mode == "test":
        # For test mode, create the results directory
        run_dir = Path(save_path)
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Test output directory: {run_dir}")
    else:
        # Fallback for unknown modes
        run_dir = Path(save_path).parent / f"{mode}_run"
        logger.info(f"Running in {mode} mode")

    return run_dir


def cleanup_run_directory(output_base: Path):
    """
    Clean up timestamp file after training completes.
    Only runs on global rank 0.

    Args:
        output_base: Base output directory containing timestamp file
    """
    if _resolve_global_rank() == 0:
        timestamp_file = _timestamp_file(output_base)
        if timestamp_file.exists():
            try:
                timestamp_file.unlink()
            except Exception:
                pass  # Ignore cleanup errors


def modify_checkpoint_state(
    checkpoint_path: Optional[str],
    run_dir: Path,
    reset_optimizer: bool = False,
    reset_scheduler: bool = False,
    reset_epoch: bool = False,
    reset_early_stopping: bool = False,
) -> Optional[str]:
    """
    Modify checkpoint state for training resumption with selective resets (Lightning 2.x).

    Args:
        checkpoint_path: Path to checkpoint file to modify (None if no checkpoint)
        run_dir: Run directory for saving modified checkpoint
        reset_optimizer: If True, reset optimizer state
        reset_scheduler: If True, reset scheduler state
        reset_epoch: If True, reset epoch and global step counters (including Lightning 2.x loops)
        reset_early_stopping: If True, reset early stopping patience and best_score sentinel

    Returns:
        Path to modified checkpoint file, or original path if no modifications needed
    """
    import torch

    # Early return if no checkpoint or no resets requested
    if not checkpoint_path:
        return None

    if not (reset_optimizer or reset_scheduler or reset_epoch or reset_early_stopping):
        return checkpoint_path

    logger.info("Modifying checkpoint state:")
    if reset_optimizer:
        logger.info("   - Resetting optimizer state")
    if reset_scheduler:
        logger.info("   - Resetting scheduler state")
    if reset_epoch:
        logger.info("   - Resetting epoch counter")
    if reset_early_stopping:
        logger.info("   - Resetting early stopping patience counter")

    # Load checkpoint (weights_only=False needed for PyTorch 2.6+ to load Lightning
    # checkpoints with custom configs)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Reset optimizer state: Lightning 2.x Strategy.load_optimizer_state_dict indexes
    # checkpoint["optimizer_states"] and zips it with self.optimizers; an empty list
    # skips restoring optimizer states without raising KeyError.
    if reset_optimizer:
        checkpoint["optimizer_states"] = []

    # Reset scheduler state: Lightning 2.x restore_lr_schedulers indexes
    # checkpoint["lr_schedulers"] and zips it with lr_scheduler_configs.
    # Also restore each optimizer param group's lr from initial_lr so a
    # preserved optimizer does not keep the previously decayed learning rate.
    if reset_scheduler:
        checkpoint["lr_schedulers"] = []
        for opt_state in checkpoint.get("optimizer_states", []):
            if not isinstance(opt_state, dict):
                continue
            for group in opt_state.get("param_groups", []):
                if isinstance(group, dict) and "initial_lr" in group:
                    group["lr"] = group["initial_lr"]
        loops = checkpoint.get("loops")
        if isinstance(loops, dict) and isinstance(loops.get("fit_loop"), dict):
            sched_prog = loops["fit_loop"].get("epoch_loop.scheduler_progress")
            if isinstance(sched_prog, dict):
                for bucket in sched_prog.values():
                    if isinstance(bucket, dict):
                        for k in list(bucket.keys()):
                            bucket[k] = 0

    # Reset epoch & global step counters: Lightning 2.x restores progress from
    # checkpoint["loops"]["fit_loop"] when present, so drop loops state as well.
    if reset_epoch:
        checkpoint["epoch"] = 0
        checkpoint["global_step"] = 0
        checkpoint.pop("loops", None)

    # Reset early stopping state using valid numeric inf/-inf sentinel tensors
    # (EarlyStopping.load_state_dict expects a numeric tensor, never None).
    if reset_early_stopping and "callbacks" in checkpoint:
        for cb_key, callback_state in checkpoint["callbacks"].items():
            if not isinstance(callback_state, dict):
                continue
            key_str = str(cb_key)
            if (
                "wait_count" in callback_state
                or "best_score" in callback_state
                or "EarlyStopping" in key_str
            ):
                if "wait_count" in callback_state:
                    callback_state["wait_count"] = 0
                if "stopped_epoch" in callback_state:
                    callback_state["stopped_epoch"] = 0
                if "stopping_reason" in callback_state:
                    callback_state["stopping_reason"] = 0
                if "stopping_reason_message" in callback_state:
                    callback_state["stopping_reason_message"] = None
                if "best_score" in callback_state:
                    is_max = "'mode': 'max'" in key_str or '"mode": "max"' in key_str
                    sentinel = float("-inf") if is_max else float("inf")
                    callback_state["best_score"] = torch.tensor(sentinel)

    # Save modified checkpoint to temporary file
    temp_ckpt_path = run_dir / "temp_modified_checkpoint.ckpt"
    torch.save(checkpoint, temp_ckpt_path)
    logger.info(f"   Modified checkpoint saved to: {temp_ckpt_path}")

    return str(temp_ckpt_path)


__all__ = [
    "setup_run_directory",
    "cleanup_run_directory",
    "modify_checkpoint_state",
]
