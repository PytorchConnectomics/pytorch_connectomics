"""
Automatic Hyperparameter Configuration System.

Inspired by nnUNet's experiment planning, this module automatically determines
optimal hyperparameters based on:
- Available GPU memory
- Dataset characteristics (spacing, size)
- Model architecture
- Training strategy

Users can manually override any auto-determined parameters.
"""

from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from omegaconf import DictConfig, OmegaConf

from .gpu_utils import (
    estimate_gpu_memory_required,
    get_accelerator_device_count,
    get_gpu_info,
    get_optimal_num_workers,
    resolve_accelerator_type,
    suggest_batch_size,
)

logger = logging.getLogger(__name__)


def _available_cpus_for_current_run() -> int:
    """
    Detect CPU slots available to the current process (SLURM/cgroup aware).

    Priority:
    1) CPU affinity mask (best under cgroups/SLURM)
    2) SLURM_CPUS_PER_TASK
    3) os.cpu_count()
    """
    try:
        affinity = os.sched_getaffinity(0)
        if affinity:
            return len(affinity)
    except Exception:
        pass

    slurm_cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus_per_task and slurm_cpus_per_task.isdigit():
        return max(int(slurm_cpus_per_task), 1)

    return max(os.cpu_count() or 1, 1)


def _infer_local_process_count(
    *,
    requested_num_gpus: int,
    available_gpus: int,
) -> int:
    """
    Estimate how many trainer processes will run on this node for a config section.

    In this codebase, when running under Slurm with ``SLURM_NTASKS=1`` and
    ``num_gpus > 1``, Lightning uses local multi-GPU spawn (one process per GPU).
    For externally launched distributed jobs (``SLURM_NTASKS>1``), each task
    should use its own worker budget, so we keep process count at 1 here.
    """
    slurm_ntasks = os.environ.get("SLURM_NTASKS", "1")
    try:
        slurm_ntasks_int = int(slurm_ntasks)
    except ValueError:
        slurm_ntasks_int = 1

    resolved_num_gpus = requested_num_gpus
    if requested_num_gpus == -1:
        resolved_num_gpus = available_gpus

    # CPU-only / single-GPU / externally launched distributed: no local spawn fan-out.
    if resolved_num_gpus <= 1 or slurm_ntasks_int != 1:
        return 1

    # Local spawn fan-out: one process per GPU.
    return int(resolved_num_gpus)


# Upper bound on the per-process MALIS worker threads auto-default, so a large
# batch cannot spawn an excessive thread pool per GPU.
MALIS_WORKER_CAP = 8


def _resolve_malis_worker_budget(config: DictConfig) -> int:
    """Apply the MalisLoss ``malis_num_workers`` auto-default and return the
    MALIS worker threads a single trainer process will spawn.

    For each ``MalisLoss`` entry in ``model.loss.losses`` whose
    ``kwargs.malis_num_workers`` is unset, inject
    ``min(batch_size * 2, MALIS_WORKER_CAP)`` so the loss thread-parallelizes
    its ``B * 2`` passes by default. Explicit values are preserved; a value of
    ``<= 1`` means serial and reserves no threads. Returns 0 when no
    ``MalisLoss`` is configured (so non-MALIS runs are unaffected).
    """
    model = getattr(config, "model", None)
    loss = getattr(model, "loss", None) if model is not None else None
    losses = getattr(loss, "losses", None) if loss is not None else None
    if not losses:
        return 0

    try:
        batch_size = int(config.data.dataloader.batch_size)
    except Exception:
        return 0
    default_workers = max(1, min(batch_size * 2, MALIS_WORKER_CAP))

    total = 0
    for item in losses:
        if not hasattr(item, "get"):
            continue
        if item.get("function") != "MalisLoss":
            continue
        if item.get("kwargs") is None:
            item["kwargs"] = {}
        # Re-fetch so kwargs is the live node (OmegaConf re-wraps assigned dicts).
        kwargs = item.get("kwargs")
        explicit = kwargs.get("malis_num_workers", None)
        if explicit is None:
            # losses entries are live dict/DictConfig nodes; mutate in place.
            kwargs["malis_num_workers"] = default_workers
            effective = default_workers
        else:
            effective = int(explicit)
            if effective <= 1:
                effective = 0
        total += max(0, effective)
    return total


def resolve_runtime_resource_sentinels(
    config: DictConfig,
    print_results: bool = True,
) -> DictConfig:
    """
    Resolve runtime resource sentinels in system.

    Sentinel convention:
      - num_gpus = -1 -> use all GPUs visible to this run
      - num_workers = -1 -> use all CPU slots available to this run

    This is runtime-oriented (SLURM/cgroup aware) and complements auto-planning.
    """
    if not hasattr(config, "system"):
        return config

    requested_accelerator = str(getattr(config.system, "accelerator", "auto"))
    requested_num_gpus = int(getattr(config.system, "num_gpus", 0))
    if requested_num_gpus == 0:
        if requested_accelerator.lower() not in {"auto", "cpu"}:
            raise ValueError(
                "system.num_gpus=0 is incompatible with "
                f"system.accelerator={requested_accelerator!r}"
            )
        resolved_accelerator = "cpu"
    else:
        resolved_accelerator = resolve_accelerator_type(requested_accelerator)

    config.system.accelerator = resolved_accelerator
    available_gpus = get_accelerator_device_count(resolved_accelerator)
    available_cpus = _available_cpus_for_current_run()

    if getattr(config.system, "num_gpus", None) == -1:
        config.system.num_gpus = available_gpus
        if print_results:
            logger.info("Auto-detected system.num_gpus: -1 -> %d", config.system.num_gpus)
    elif resolved_accelerator == "cpu" and config.system.num_gpus > 0:
        if print_results:
            logger.info(
                "No supported accelerator available; setting system.num_gpus: %d -> 0",
                config.system.num_gpus,
            )
        config.system.num_gpus = 0

    if print_results and requested_accelerator != resolved_accelerator:
        logger.info(
            "Resolved system.accelerator: %s -> %s",
            requested_accelerator,
            resolved_accelerator,
        )

    dataloader_cfg = getattr(getattr(config, "data", None), "dataloader", None)
    if (
        resolved_accelerator == "mps"
        and dataloader_cfg is not None
        and bool(getattr(dataloader_cfg, "pin_memory", False))
    ):
        dataloader_cfg.pin_memory = False
        if print_results:
            logger.info("MPS does not support pinned host memory; setting pin_memory=false")

    # Apply the MalisLoss worker auto-default (and learn how many CPU threads
    # the loss will use) before splitting the dataloader budget below.
    malis_workers = _resolve_malis_worker_budget(config)

    if getattr(config.system, "num_workers", None) == -1:
        process_count = _infer_local_process_count(
            requested_num_gpus=getattr(config.system, "num_gpus", 0),
            available_gpus=available_gpus,
        )
        per_process_cpus = max(1, available_cpus // process_count)
        # Reserve the MALIS pass threads from the per-process CPU budget so the
        # dataloader and MALIS do not jointly oversubscribe the CPU request.
        config.system.num_workers = max(1, per_process_cpus - malis_workers)
        if print_results:
            logger.info(
                "Auto-detected system.num_workers: -1 -> %d "
                "(available_cpus=%d, local_processes=%d, malis_workers=%d)",
                config.system.num_workers,
                available_cpus,
                process_count,
                malis_workers,
            )

    if getattr(config.system, "num_gpus", 0) < -1:
        raise ValueError("system.num_gpus must be >= -1")
    if getattr(config.system, "num_workers", 0) < -1:
        raise ValueError("system.num_workers must be >= -1")

    return config


@dataclass
class AutoPlanResult:
    """Results from automatic planning."""

    # Data parameters
    patch_size: List[int] = field(default_factory=list)
    batch_size: int = 2
    num_workers: int = 4

    # Model parameters
    base_features: int = 32
    max_features: int = 320

    # Training parameters
    precision: str = "16-mixed"
    accumulate_grad_batches: int = 1

    # Learning rate
    lr: float = 1e-3

    # GPU info
    gpu_memory_per_sample_gb: float = 0.0
    estimated_gpu_memory_gb: float = 0.0
    available_gpu_memory_gb: float = 0.0

    # Metadata
    auto_planned: bool = True
    planning_notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class AutoConfigPlanner:
    """
    Automatic configuration planner based on GPU capabilities and dataset properties.

    Similar to nnUNet's experiment planning but adapted for PyTorch Lightning + MONAI.
    """

    def __init__(
        self,
        architecture: str = "mednext",
        target_spacing: Optional[List[float]] = None,
        median_shape: Optional[List[int]] = None,
        manual_overrides: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize auto planner.

        Args:
            architecture: Model architecture name
            target_spacing: Target voxel spacing [z, y, x] in mm
            median_shape: Median dataset shape [D, H, W]
            manual_overrides: Dict of manual parameter overrides
        """
        self.architecture = architecture
        self.target_spacing = target_spacing or [1.0, 1.0, 1.0]
        self.median_shape = median_shape or [128, 128, 128]
        self.manual_overrides = manual_overrides or {}

        # Get GPU info
        self.gpu_info = get_gpu_info()

        # Architecture-specific defaults
        self.arch_defaults = self._get_architecture_defaults()

    def _get_architecture_defaults(self) -> Dict[str, Any]:
        """Get architecture-specific default parameters."""
        defaults = {
            "mednext": {
                "base_features": 32,
                "max_features": 320,
                "lr": 1e-3,  # MedNeXt paper recommends 1e-3
                "use_scheduler": False,  # MedNeXt uses constant LR
            },
            "mednext_custom": {
                "base_features": 32,
                "max_features": 320,
                "lr": 1e-3,
                "use_scheduler": False,
            },
            "monai_basic_unet3d": {
                "base_features": 32,
                "max_features": 512,
                "lr": 1e-4,
                "use_scheduler": True,
            },
            "monai_unet": {
                "base_features": 32,
                "max_features": 512,
                "lr": 1e-4,
                "use_scheduler": True,
            },
        }

        return defaults.get(self.architecture, defaults["monai_basic_unet3d"])

    def plan(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        deep_supervision: bool = False,
        use_mixed_precision: bool = True,
    ) -> AutoPlanResult:
        """
        Plan optimal hyperparameters.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output classes
            deep_supervision: Whether to use deep supervision
            use_mixed_precision: Whether to use mixed precision training

        Returns:
            AutoPlanResult with planned hyperparameters
        """
        result = AutoPlanResult()
        result.planning_notes.append(f"Architecture: {self.architecture}")

        # Step 1: Determine patch size
        patch_size = self._plan_patch_size()
        result.patch_size = patch_size
        result.planning_notes.append(f"Patch size: {patch_size}")

        # Step 2: Get model parameters
        result.base_features = self.arch_defaults["base_features"]
        result.max_features = self.arch_defaults["max_features"]

        # Step 3: Determine precision
        result.precision = "16-mixed" if use_mixed_precision else "32"

        # Step 4: Estimate memory and determine batch size
        accelerator = self.gpu_info.get(
            "accelerator", "cuda" if self.gpu_info.get("cuda_available") else "cpu"
        )
        if accelerator == "cpu":
            result.batch_size = 1
            result.precision = "32"  # CPU doesn't support mixed precision well
            result.warnings.append("No accelerator available, using CPU with batch_size=1")
            result.planning_notes.append("Training on CPU (slow!)")
        else:
            if accelerator == "mps":
                # Lightning's MPS path is most portable with full precision.
                result.precision = "32"
            gpu_memory_gb = self.gpu_info["available_memory_gb"][0]  # Use first GPU
            result.available_gpu_memory_gb = gpu_memory_gb

            # Calculate number of pooling stages (log2 of patch size / 4)
            num_pool_stages = int(np.log2(min(patch_size) / 4))

            # Suggest batch size
            patch_size_3d = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
            batch_size = suggest_batch_size(
                patch_size=patch_size_3d,
                in_channels=in_channels,
                out_channels=out_channels,
                available_gpu_memory_gb=gpu_memory_gb,
                base_features=result.base_features,
                num_pool_stages=num_pool_stages,
                deep_supervision=deep_supervision,
                mixed_precision=result.precision != "32",
            )
            result.batch_size = batch_size

            # Estimate actual memory usage
            result.estimated_gpu_memory_gb = estimate_gpu_memory_required(
                patch_size=patch_size_3d,
                batch_size=batch_size,
                in_channels=in_channels,
                out_channels=out_channels,
                base_features=result.base_features,
                num_pool_stages=num_pool_stages,
                deep_supervision=deep_supervision,
                mixed_precision=result.precision != "32",
            )
            result.gpu_memory_per_sample_gb = result.estimated_gpu_memory_gb / batch_size

            result.planning_notes.append(
                f"GPU: {self.gpu_info['gpu_names'][0]} ({gpu_memory_gb:.1f} GB available)"
            )
            result.planning_notes.append(
                f"Estimated memory: {result.estimated_gpu_memory_gb:.2f} GB "
                f"({result.estimated_gpu_memory_gb / gpu_memory_gb * 100:.1f}% of GPU)"
            )
            result.planning_notes.append(f"Batch size: {batch_size}")

            # Gradient accumulation if batch size is very small
            if batch_size == 1:
                result.accumulate_grad_batches = 4
                result.planning_notes.append(
                    "Using gradient accumulation (4 batches) for effective batch_size=4"
                )

        # Step 5: Determine num_workers
        num_gpus = self.gpu_info["num_gpus"] if accelerator != "cpu" else 0
        result.num_workers = get_optimal_num_workers(num_gpus)
        result.planning_notes.append(f"Num workers: {result.num_workers}")

        # Step 6: Learning rate
        result.lr = self.arch_defaults["lr"]
        result.planning_notes.append(f"Learning rate: {result.lr}")

        # Step 7: Apply manual overrides
        if self.manual_overrides:
            result.planning_notes.append("Manual overrides applied:")
            for key, value in self.manual_overrides.items():
                if hasattr(result, key):
                    old_value = getattr(result, key)
                    setattr(result, key, value)
                    result.planning_notes.append(f"  {key}: {old_value} -> {value}")

        return result

    def _plan_patch_size(self) -> List[int]:
        """
        Determine optimal patch size based on spacing and median shape.

        Strategy:
        1. Start with median shape
        2. Adjust based on target spacing (prefer isotropic)
        3. Ensure divisible by 2^n for pooling
        4. Consider GPU memory constraints
        """
        # Start with median shape
        patch_size = np.array(self.median_shape, dtype=np.int32)

        # If anisotropic spacing, adjust patch size to be more isotropic
        spacing_ratio: float = float(np.max(self.target_spacing) / np.min(self.target_spacing))
        if spacing_ratio > 3:
            # Anisotropic data (e.g., medical CT with thick slices)
            # Reduce patch size in high-resolution dimensions
            warnings.warn(
                f"Anisotropic spacing detected (ratio={spacing_ratio:.1f}). "
                f"Adjusting patch size for balanced receptive field.",
                stacklevel=2,
            )

            # Normalize spacing
            norm_spacing = np.array(self.target_spacing) / np.min(self.target_spacing)
            # Adjust patch size inversely proportional to spacing
            patch_size = (patch_size / np.sqrt(norm_spacing)).astype(np.int32)

        # Ensure patch size is reasonable (not too small, not too large)
        patch_size = np.clip(patch_size, 32, 256)

        # Make patch size divisible by 16 (for 4 pooling stages: 2^4 = 16)
        patch_size = ((patch_size + 15) // 16) * 16

        # If GPU memory is limited, may need to reduce patch size
        # (This is a simplified heuristic)
        accelerator = self.gpu_info.get(
            "accelerator", "cuda" if self.gpu_info.get("cuda_available") else "cpu"
        )
        if accelerator != "cpu":
            gpu_memory_gb = self.gpu_info["available_memory_gb"][0]
            if gpu_memory_gb < 8:
                # Very limited GPU, use smaller patches
                patch_size = np.minimum(patch_size, [64, 64, 64])
            elif gpu_memory_gb < 12:
                # Limited GPU, use medium patches
                patch_size = np.minimum(patch_size, [128, 128, 128])

        return patch_size.tolist()

    def print_plan(self, result: AutoPlanResult):
        """Print formatted planning results."""
        print("=" * 70)
        print("Automatic Configuration Planning Results")
        print("=" * 70)
        print()

        print("Data Configuration:")
        print(f"  Patch Size: {result.patch_size}")
        print(f"  Batch Size: {result.batch_size}")
        if result.accumulate_grad_batches > 1:
            effective_bs = result.batch_size * result.accumulate_grad_batches
            print(
                f"  Gradient Accumulation: {result.accumulate_grad_batches} "
                f"(effective batch_size={effective_bs})"
            )
        print(f"  Num Workers: {result.num_workers}")
        print()

        print("Model Configuration:")
        print(f"  Base Features: {result.base_features}")
        print(f"  Max Features: {result.max_features}")
        print()

        print("Training Configuration:")
        print(f"  Precision: {result.precision}")
        print(f"  Learning Rate: {result.lr}")
        print()

        if result.available_gpu_memory_gb > 0:
            print("GPU Memory:")
            print(f"  Available: {result.available_gpu_memory_gb:.2f} GB")
            print(
                f"  Estimated Usage: {result.estimated_gpu_memory_gb:.2f} GB "
                f"({result.estimated_gpu_memory_gb / result.available_gpu_memory_gb * 100:.1f}%)"
            )
            print(f"  Per Sample: {result.gpu_memory_per_sample_gb:.2f} GB")
            print()

        if result.warnings:
            print("Warnings:")
            for warning in result.warnings:
                print(f"  - {warning}")
            print()

        print("Planning Notes:")
        for note in result.planning_notes:
            print(f"  - {note}")
        print()

        print("=" * 70)
        print("Tip: You can manually override any of these values in your config!")
        print("=" * 70)


def auto_plan_config(
    config: DictConfig,
    print_results: bool = True,
) -> DictConfig:
    """
    Automatically plan hyperparameters and update config.

    This function will:
    1. Read dataset properties from config
    2. Query GPU capabilities
    3. Plan optimal hyperparameters
    4. Update config with planned values (respecting manual overrides)

    Args:
        config: OmegaConf config object
        print_results: Whether to print planning results

    Returns:
        Updated config with auto-planned parameters
    """
    # Extract relevant config values
    architecture = config.model.arch.type if hasattr(config.model, "arch") else "mednext"
    in_channels = config.model.in_channels if hasattr(config.model, "in_channels") else 1
    out_channels = config.model.out_channels if hasattr(config.model, "out_channels") else 2
    loss_cfg = getattr(config.model, "loss", None)
    deep_supervision = getattr(loss_cfg, "deep_supervision", False)

    # Get target spacing and median shape if provided
    target_spacing = None
    if hasattr(config, "data") and hasattr(config.data, "data_transform"):
        target_spacing = config.data.data_transform.target_spacing

    median_shape = None
    if hasattr(config, "data") and hasattr(config.data, "data_transform"):
        median_shape = config.data.data_transform.median_shape

    # Collect manual overrides (values explicitly set in config)
    manual_overrides = {}
    if hasattr(config, "data"):
        if (
            hasattr(config.data, "dataloader")
            and getattr(config.data.dataloader, "batch_size", None) is not None
        ):
            manual_overrides["batch_size"] = config.data.dataloader.batch_size
        if hasattr(config, "system") and getattr(config.system, "num_workers", None) is not None:
            manual_overrides["num_workers"] = config.system.num_workers
        if hasattr(config.data, "dataloader") and config.data.dataloader.patch_size is not None:
            manual_overrides["patch_size"] = config.data.dataloader.patch_size

    if hasattr(config, "optimization"):
        if getattr(config.optimization, "precision", None) is not None:
            manual_overrides["precision"] = config.optimization.precision
        if getattr(config.optimization, "accumulate_grad_batches", None) is not None:
            manual_overrides["accumulate_grad_batches"] = (
                config.optimization.accumulate_grad_batches
            )

        opt_cfg = getattr(config.optimization, "optimizer", None)
        if opt_cfg and getattr(opt_cfg, "lr", None) is not None:
            manual_overrides["lr"] = opt_cfg.lr

    # Create planner
    planner = AutoConfigPlanner(
        architecture=architecture,
        target_spacing=target_spacing,
        median_shape=median_shape,
        manual_overrides=manual_overrides,
    )

    # Plan
    use_mixed_precision = not (
        hasattr(config, "optimization") and getattr(config.optimization, "precision", None) == "32"
    )

    result = planner.plan(
        in_channels=in_channels,
        out_channels=out_channels,
        deep_supervision=deep_supervision,
        use_mixed_precision=use_mixed_precision,
    )

    # Update config with planned values (if not manually overridden)
    OmegaConf.set_struct(config, False)  # Allow adding new fields

    if "batch_size" not in manual_overrides and hasattr(config, "data"):
        config.data.dataloader.batch_size = result.batch_size
    if "num_workers" not in manual_overrides and hasattr(config, "system"):
        config.system.num_workers = result.num_workers
    if "patch_size" not in manual_overrides:
        config.data.dataloader.patch_size = result.patch_size

    if "precision" not in manual_overrides:
        config.optimization.precision = result.precision
    if "accumulate_grad_batches" not in manual_overrides:
        config.optimization.accumulate_grad_batches = result.accumulate_grad_batches

    if "lr" not in manual_overrides and hasattr(config, "optimization"):
        config.optimization.optimizer.lr = result.lr

    OmegaConf.set_struct(config, True)  # Re-enable struct mode

    # Print results
    if print_results:
        planner.print_plan(result)

    return config
