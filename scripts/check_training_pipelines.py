#!/usr/bin/env python3
"""Run one training step of every tutorial on synthetic data.

Random transforms import their dependencies when they fire, so an incomplete
environment can pass import checks and fail hours into training. This check forces
every enabled transform to fire on the label types found in real files, runs the
model, loss and backward pass, and tries each augmentation on its own. The training
image runs it at build time.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from connectomics.config import load_config  # noqa: E402
from connectomics.config.pipeline.stage_resolver import resolve_default_profiles  # noqa: E402
from connectomics.data.augmentation.build import build_train_transforms  # noqa: E402
from connectomics.data.augmentation.build_augmentations import _build_augmentations  # noqa: E402
from connectomics.data.augmentation.native_adapter import (  # noqa: E402
    build_native_gpu_pipeline,
    is_native_augmentation_backend,
)
from connectomics.training.lightning.model import ConnectomicsModule  # noqa: E402
from connectomics.training.lightning.patch_geometry import _read_patch_size  # noqa: E402
from connectomics.utils.transforms import Compose  # noqa: E402
from scripts.validate_tutorial_configs import WORKFLOW_ROOTS  # noqa: E402


def fire_always(aug: Any) -> None:
    """Make every enabled augmentation and each of its random branches run."""
    aug.defect_mutex = False
    for field in dataclasses.fields(aug):
        block = getattr(aug, field.name)
        if not getattr(block, "enabled", False):
            continue
        for option in dataclasses.fields(block):
            value = getattr(block, option.name)
            if (option.name == "prob" or option.name.endswith("_prob")) and value:
                setattr(block, option.name, 1.0)
        if getattr(block, "rotate_ratio", 0):
            block.rotate_ratio = 1.0


# Support for integer types differs between operators and PyTorch versions.
LABEL_TYPES = ("uint8", "uint16", "uint32", "uint64", "int32", "int64")
MAX_PATCH = 64
STEP_PATCH = 32


def synthetic_sample(
    shape: tuple[int, ...], keys: list[str], channels: int = 1, dtype: str = "uint16"
) -> dict[str, np.ndarray]:
    """Tubes along the first axis on a textured background."""
    rng = np.random.default_rng(0)
    grid = np.indices(shape[-2:]) // 16
    label = (grid[0] * 64 + grid[1] + 1).astype(np.int32)
    label[(np.indices(shape[-2:]) % 16 < 2).any(axis=0)] = 0
    label = np.unique(label, return_inverse=True)[1].reshape(label.shape)
    label = np.broadcast_to(label, shape).astype(dtype)
    image = rng.integers(0, 256, shape).astype(np.float32) * 0.25 + 128 * (label > 0)
    sample = {"image": np.repeat(image[None].astype(np.float32), channels, axis=0)}
    for key in keys:
        if key != "image":
            sample[key] = label[None].copy()
    return sample


def run(transform: Any, sample: dict, rounds: int = 2) -> None:
    for seed in range(rounds):
        np.random.seed(seed)
        torch.manual_seed(seed)
        transform.set_random_state(seed=seed)
        transform(copy.deepcopy(sample))


def tutorial_configs() -> list[Path]:
    found = []
    for path in sorted((ROOT / "tutorials").rglob("*.yaml")):
        raw = yaml.safe_load(path.read_text())
        if isinstance(raw, dict) and not WORKFLOW_ROOTS.intersection(raw):
            found.append(path)
    return found


def training_step(cfg: Any, batch: dict[str, torch.Tensor]) -> None:
    """Run the model, loss and backward pass, uncompiled and from random weights."""
    cfg.model.compile = False
    cfg.model.mednext_depthwise_impl = "native"
    cfg.model.external_weights_path = None
    module = ConnectomicsModule(cfg)
    module.train()
    loss = module.training_step(batch, 0)
    if not torch.isfinite(loss):
        raise ValueError(f"loss is {loss.item()}")
    loss.backward()


def as_batch(sample: dict[str, Any], native: bool) -> dict[str, torch.Tensor]:
    tensors = {key: torch.as_tensor(value) for key, value in sample.items()}
    if not native:  # The native backend crops after augmenting.
        crop = (slice(None), *[slice(0, STEP_PATCH)] * (tensors["image"].ndim - 1))
        tensors = {key: value[crop] for key, value in tensors.items()}
    return {key: torch.stack([value] * 2) for key, value in tensors.items()}


def check_recipe(path: Path, seen: dict[str, Exception | None]) -> str:
    cfg = resolve_default_profiles(load_config(str(path)), mode="train")
    if not cfg.data.train.image or not cfg.data.train.label:
        return "no training data"
    native = is_native_augmentation_backend(cfg)
    if not cfg.data.data_transform.resize:
        limit = STEP_PATCH if native else MAX_PATCH
        size = cfg.data.dataloader.patch_size or cfg.model.input_size
        cfg.data.dataloader.patch_size = [min(int(n), limit) for n in size]
    patch = _read_patch_size(cfg)
    identity = repr((cfg.data.augmentation, cfg.data.label_transform, cfg.data.image_transform))
    identity += repr((patch, cfg.data.train.do_2d, cfg.model))
    if identity in seen:
        earlier = seen[identity]
        if earlier is not None:
            raise earlier
        return "ok (shared pipeline)"
    fire_always(cfg.data.augmentation)
    keys = ["image", "label"]
    keys += [key for key in ("label_aux", "mask") if getattr(cfg.data.train, key) is not None]
    try:
        if native:
            pipeline = build_native_gpu_pipeline(cfg)
            transform: Any = pipeline.cpu_sample_transform
            patch = pipeline.expanded_patch_size()
        else:
            transform = build_train_transforms(cfg, keys=keys, skip_loading=True)
            transform.set_random_state(seed=0)
        sample = transform(synthetic_sample(patch, keys, cfg.model.in_channels))
        if cfg.model.loss.losses:  # Base configs leave the loss to the recipes.
            training_step(cfg, as_batch(sample, native))
    except Exception as exc:
        seen[identity] = exc
        raise
    seen[identity] = None
    return "ok"


def check_augmentation(name: str, dtype: str) -> None:
    from connectomics.config.schema.data import AugmentationConfig

    aug = AugmentationConfig()
    block = getattr(aug, name)
    block.enabled = True
    for option in dataclasses.fields(block):
        if option.name == "prob" or option.name.endswith("_prob"):
            setattr(block, option.name, 1.0)
    if hasattr(block, "rotate_ratio"):
        block.rotate_ratio = 1.0
    if name == "label_appearance":
        block.voxel_size_zyx_nm = [30.0, 6.0, 6.0]
    keys = ["image", "label"]
    sample = synthetic_sample((16, 64, 64), keys, 2 if name == "view_dropout" else 1, dtype)
    run(Compose(_build_augmentations(aug, keys)), sample, 4)


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    index, count = parser.parse_args().shard
    from connectomics.config.schema.data import AugmentationConfig

    failures: list[str] = []
    seen: dict[str, Exception | None] = {}
    names = [f.name for f in dataclasses.fields(AugmentationConfig())]
    # The builder rejects mixup by design.
    names = [
        n for n in names if n != "mixup" and hasattr(getattr(AugmentationConfig(), n), "enabled")
    ]
    jobs: list[tuple[str, Any]] = [
        (f"augmentation {n} on {t} labels", (n, t)) for n in names for t in LABEL_TYPES
    ][index::count]
    jobs += [(str(p.relative_to(ROOT)), p) for p in tutorial_configs()[index::count]]
    for title, job in jobs:
        start = time.monotonic()
        try:
            status = None
            if isinstance(job, Path):
                status = check_recipe(job, seen)
            else:
                check_augmentation(*job)
            print(f"{status or 'ok'}: {title} ({time.monotonic() - start:.1f} s)", flush=True)
        except Exception as exc:  # noqa: BLE001 - report every broken pipeline
            failures.append(title)
            print(f"FAILED: {title}: {type(exc).__name__}: {str(exc)[:240]}")
    print(f"{len(jobs) - len(failures)} of {len(jobs)} pipelines passed")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
