"""Demo / tutorial training data: ``random://`` volumes and tutorial auto-download."""

from __future__ import annotations

import logging
import os
import sys
from glob import glob
from pathlib import Path

import torch

from ...config import Config
from ...data.io import volume_exists

logger = logging.getLogger(__name__)


def _is_interactive_single_process() -> bool:
    """Return True only when safe to prompt a human on stdin (single-process TTY)."""
    if sys.stdin is None or not sys.stdin.isatty():
        return False
    if os.environ.get("SLURM_JOB_ID") is not None or os.environ.get("CI") is not None:
        return False
    for rank_var in ("RANK", "LOCAL_RANK", "SLURM_PROCID", "SLURM_LOCALID"):
        if rank_var in os.environ:
            return False
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return False
    return True


def _maybe_prepare_random_data(cfg: Config, mode: str) -> None:
    """Generate random train/val H5 data when config requests random://."""
    if mode != "train":
        return

    train_image = cfg.data.train.image
    if not isinstance(train_image, str) or not train_image.startswith("random://"):
        return

    import h5py
    import numpy as np

    seed = int(getattr(cfg.system, "seed", 42))
    rng = np.random.default_rng(seed)
    patch_size = tuple(int(v) for v in cfg.data.dataloader.patch_size)
    vol_shape = (
        max(64, patch_size[0] * 2),
        max(128, patch_size[1] * 2),
        max(128, patch_size[2] * 2),
    )

    data_root = Path("outputs") / "minimal" / "random_data"
    data_root.mkdir(parents=True, exist_ok=True)

    train_image_path = data_root / "train_image.h5"
    train_label_path = data_root / "train_label.h5"
    val_image_path = data_root / "val_image.h5"
    val_label_path = data_root / "val_label.h5"

    if not all(
        p.exists() for p in [train_image_path, train_label_path, val_image_path, val_label_path]
    ):

        def _write_pair(image_path: Path, label_path: Path) -> None:
            image = rng.random(vol_shape, dtype=np.float32)
            label = (rng.random(vol_shape) > 0.85).astype(np.uint8)
            with h5py.File(image_path, "w") as f:
                f.create_dataset("main", data=image, compression="gzip")
            with h5py.File(label_path, "w") as f:
                f.create_dataset("main", data=label, compression="gzip")

        logger.info("Generating random demo data...")
        _write_pair(train_image_path, train_label_path)
        _write_pair(val_image_path, val_label_path)
        logger.info(f"Random demo data saved to: {data_root}")
    else:
        logger.info(f"Using existing random demo data: {data_root}")

    cfg.data.train.image = str(train_image_path)
    cfg.data.train.label = str(train_label_path)
    cfg.data.val.image = str(val_image_path)
    cfg.data.val.label = str(val_label_path)


def _maybe_download_tutorial_data(cfg: Config, mode: str) -> None:
    """Offer to download a known tutorial dataset when the training image is missing."""
    # Auto-download tutorial data if missing
    if mode == "train" and cfg.data.train.image:
        from pathlib import Path as PathLib

        # Check if data exists (support glob patterns and lists)
        data_exists = False

        # Handle list of files
        if isinstance(cfg.data.train.image, list):
            # Check if at least one file in the list exists
            data_exists = any(
                PathLib(img).exists() or volume_exists(str(img)) for img in cfg.data.train.image
            )
        # Handle glob pattern
        elif "*" in cfg.data.train.image or "?" in cfg.data.train.image:
            # Glob pattern - check if any files match
            matched_files = glob(cfg.data.train.image)
            data_exists = len(matched_files) > 0
        # Handle single file path
        else:
            data_exists = PathLib(cfg.data.train.image).exists() or volume_exists(
                str(cfg.data.train.image)
            )

        if not data_exists:
            logger.warning(f"Training data not found: {cfg.data.train.image}")

            # Try to infer dataset name from path
            from ...data.download import DATASETS, download_dataset

            path_str = str(cfg.data.train.image).lower()
            dataset_name = None
            for name in DATASETS.keys():
                if name in path_str and not name.endswith("++"):  # Skip aliases
                    dataset_name = name
                    break

            if dataset_name:
                if not _is_interactive_single_process():
                    raise FileNotFoundError(
                        f"Training data not found: {cfg.data.train.image}. "
                        f"Non-interactive/distributed run cannot prompt for download; "
                        f"download manually with: pytc-download {dataset_name}"
                    )
                logger.info(f"Attempting to auto-download '{dataset_name}' dataset...")
                logger.info("You can disable auto-download by manually downloading data")

                # Prompt user only in single-process interactive TTY sessions
                try:
                    size_mb = DATASETS[dataset_name]["size_mb"]
                    prompt = f"   Download {dataset_name} dataset (~{size_mb} MB)? [Y/n]: "
                    response = input(prompt).strip().lower()
                    if response in ["", "y", "yes"]:
                        if download_dataset(dataset_name, base_dir=PathLib.cwd()):
                            logger.info("Data downloaded successfully!")
                        else:
                            logger.warning("Download failed. Please download manually:")
                            logger.warning(f"wget {DATASETS[dataset_name]['url']}")
                            raise FileNotFoundError(
                                f"Training data not found: {cfg.data.train.image}"
                            )
                    else:
                        logger.warning("Download cancelled. Please download manually.")
                        raise FileNotFoundError(f"Training data not found: {cfg.data.train.image}")
                except (KeyboardInterrupt, EOFError) as err:
                    logger.warning("Download cancelled by user")
                    raise FileNotFoundError(
                        f"Training data not found: {cfg.data.train.image}"
                    ) from err
            else:
                logger.info("Available datasets:")
                from ...data.download import list_datasets

                list_datasets()
                raise FileNotFoundError(f"Training data not found: {cfg.data.train.image}")
