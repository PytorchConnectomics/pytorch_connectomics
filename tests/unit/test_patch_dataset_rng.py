"""Regression tests for MONAI Compose RNG preservation and per-worker seeding."""

from __future__ import annotations

import pickle
from typing import Any

import h5py
import numpy as np
import pytest
import torch
from monai.data import Dataset as MonaiDataset
from monai.transforms import Compose, MapTransform, OneOf, RandomizableTransform
from monai.utils import set_determinism
from torch.utils.data import ConcatDataset, DataLoader, Subset

from connectomics.config import Config
from connectomics.data.datasets.base import PatchDataset
from connectomics.training.lightning.data import (
    _IterNumDataset,
    _seed_dataloader_worker,
    _seed_dataset_transforms,
    _seed_monai_transform_tree,
)
from connectomics.training.lightning.data_factory import create_datamodule


class _RecordRandomDrawd(RandomizableTransform, MapTransform):
    """Top-level pickleable Randomizable transform recording draws from ``self.R``."""

    def __init__(self, keys: list[str] | tuple[str, ...], prob: float = 1.0) -> None:
        MapTransform.__init__(self, keys)
        RandomizableTransform.__init__(self, prob=prob)
        self._draw = 0.0

    def randomize(self, data: Any = None) -> None:
        super().randomize(data)
        self._draw = float(self.R.random())

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        d = dict(data)
        self.randomize(None)
        worker_info = torch.utils.data.get_worker_info()
        d["draw"] = np.float64(self._draw)
        d["worker_id"] = np.int64(-1 if worker_info is None else worker_info.id)
        return d


class _NonRandomizableWrapper:
    """Custom non-Randomizable wrapper holding a nested transform."""

    def __init__(self, transform: Any) -> None:
        self.transform = transform


class _ConstantPatchDataset(PatchDataset):
    """Top-level pickleable PatchDataset returning a constant crop."""

    def __init__(self, transforms: Compose | None, iter_num: int = 8) -> None:
        super().__init__(
            patch_size=(4, 4, 4),
            iter_num=iter_num,
            transforms=transforms,
            mode="train",
        )
        self.volume_sizes = [(8, 8, 8)]

    def _crop_volumes(self, vol_idx: int, pos: tuple[int, ...]) -> dict[str, Any]:
        return {"image": np.zeros((1, 4, 4, 4), dtype=np.float32)}

    def _has_labels(self, vol_idx: int) -> bool:
        return False


def test_patch_dataset_getitem_preserves_monai_compose_rng_state():
    """PatchDataset.__getitem__ must not call bool(Compose), which resets RNG state."""
    try:
        set_determinism(seed=1234)

        # Confirm MONAI Compose.__len__ / bool(Compose) really resets RNG under determinism.
        probe = Compose([_RecordRandomDrawd(keys=["image"])])
        probe.set_random_state(seed=777)
        first_before_bool = float(
            probe({"image": np.zeros((1, 4, 4, 4), dtype=np.float32)})["draw"]
        )
        _ = bool(probe)
        after_bool = float(probe({"image": np.zeros((1, 4, 4, 4), dtype=np.float32)})["draw"])
        _ = bool(probe)
        after_second_bool = float(
            probe({"image": np.zeros((1, 4, 4, 4), dtype=np.float32)})["draw"]
        )
        assert after_bool == after_second_bool
        assert after_bool != first_before_bool

        # PatchDataset.__getitem__ must preserve the seeded RNG stream without wiping it.
        reference = Compose([_RecordRandomDrawd(keys=["image"])])
        reference.set_random_state(seed=777)
        expected_draws = [
            float(reference({"image": np.zeros((1, 4, 4, 4), dtype=np.float32)})["draw"])
            for _ in range(5)
        ]

        transforms = Compose([_RecordRandomDrawd(keys=["image"])])
        transforms.set_random_state(seed=777)
        dataset = _ConstantPatchDataset(transforms=transforms, iter_num=5)

        actual_draws = [float(dataset[i]["draw"]) for i in range(5)]
        assert actual_draws == expected_draws
        assert len(set(actual_draws)) == 5
    finally:
        set_determinism(seed=None)


def test_patch_dataset_handles_none_and_empty_compose():
    ds_none = _ConstantPatchDataset(transforms=None, iter_num=2)
    sample_none = ds_none[0]
    assert sample_none["image"].shape == (1, 4, 4, 4)

    ds_empty = _ConstantPatchDataset(transforms=Compose([]), iter_num=2)
    sample_empty = ds_empty[0]
    assert sample_empty["image"].shape == (1, 4, 4, 4)


def test_seed_monai_transform_tree_nested_containers_and_wrappers():
    t1 = _RecordRandomDrawd(keys=["image"])
    t2 = _RecordRandomDrawd(keys=["image"])
    t3 = _RecordRandomDrawd(keys=["image"])
    wrapped = _NonRandomizableWrapper(t3)
    # Attach a cycle to verify visited guard prevents infinite recursion.
    wrapped.transforms = wrapped  # type: ignore[attr-defined]
    tree = Compose([t1, OneOf([t2]), wrapped])

    seeded = _seed_monai_transform_tree(tree, 12345)
    assert seeded == 5  # Compose + t1 + OneOf + t2 + t3

    draws_a = (t1.R.random(), t2.R.random(), t3.R.random())
    _seed_monai_transform_tree(tree, 12345)
    draws_b = (t1.R.random(), t2.R.random(), t3.R.random())
    assert draws_a == draws_b

    _seed_monai_transform_tree(tree, 54321)
    draws_c = (t1.R.random(), t2.R.random(), t3.R.random())
    assert draws_c != draws_a


def test_seed_dataset_transforms_walks_nested_dataset_wrappers():
    leaf_a = _RecordRandomDrawd(keys=["image"])
    leaf_b = _RecordRandomDrawd(keys=["image"])
    monai_ds = MonaiDataset(data=[{"image": np.zeros((1, 2, 2, 2))}], transform=Compose([leaf_a]))
    patch_ds = _ConstantPatchDataset(transforms=Compose([leaf_b]), iter_num=2)
    wrapped = ConcatDataset([_IterNumDataset(monai_ds, 2), Subset(patch_ds, [0, 1])])

    seeded = _seed_dataset_transforms(wrapped, 99)
    assert seeded == 4  # 2 Compose + 2 leaves

    pair_1 = (leaf_a.R.random(), leaf_b.R.random())
    _seed_dataset_transforms(wrapped, 99)
    pair_2 = (leaf_a.R.random(), leaf_b.R.random())
    assert pair_1 == pair_2


@pytest.mark.parametrize("pl_seed_workers", ["0", "1"])
def test_dataloader_worker_init_fn_independent_and_reproducible(monkeypatch, pl_seed_workers):
    """Multi-worker DataLoader produces distinct per-worker streams and reproduces under fixed seed."""
    assert pickle.loads(pickle.dumps(_seed_dataloader_worker)) is _seed_dataloader_worker
    monkeypatch.setenv("PL_SEED_WORKERS", pl_seed_workers)

    def _collect_per_worker_draws(seed: int) -> dict[int, list[float]]:
        transforms = Compose([_RecordRandomDrawd(keys=["image"])])
        transforms.set_random_state(seed=42)
        dataset = _ConstantPatchDataset(transforms=transforms, iter_num=16)
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=2,
            worker_init_fn=_seed_dataloader_worker,
            generator=generator,
        )
        per_worker: dict[int, list[float]] = {0: [], 1: []}
        for batch in loader:
            wid = int(batch["worker_id"][0].item())
            draw = float(batch["draw"][0].item())
            per_worker[wid].append(draw)
        return per_worker

    run1 = _collect_per_worker_draws(2026)
    run2 = _collect_per_worker_draws(2026)

    assert len(run1[0]) == 8
    assert len(run1[1]) == 8
    # Consecutive draws within each worker advance rather than repeating.
    assert len(set(run1[0])) == 8
    assert len(set(run1[1])) == 8
    # Worker 0 and Worker 1 have distinct RNG streams (not duplicated from parent fork).
    assert run1[0] != run1[1]
    assert set(run1[0]).isdisjoint(set(run1[1]))
    # Same generator seed reproduces both worker streams identically.
    assert run1 == run2


def test_create_datamodule_wires_worker_init_fn_across_backends(tmp_path):
    """Preloaded, lazy H5, and standard train/val DataLoaders wire _seed_dataloader_worker."""
    img_path = tmp_path / "train_image.h5"
    lbl_path = tmp_path / "train_label.h5"
    with h5py.File(img_path, "w") as f:
        f.create_dataset("main", data=np.zeros((8, 8, 8), dtype=np.float32))
    with h5py.File(lbl_path, "w") as f:
        f.create_dataset("main", data=np.ones((8, 8, 8), dtype=np.uint8))

    for backend in ("preloaded", "lazy_h5", "standard"):
        cfg = Config()
        cfg.system.num_workers = 0
        cfg.data.dataloader.batch_size = 1
        cfg.data.dataloader.patch_size = [4, 4, 4]
        cfg.data.dataloader.persistent_workers = False
        cfg.data.dataloader.use_preloaded_cache_train = backend == "preloaded"
        cfg.data.dataloader.use_preloaded_cache_val = backend == "preloaded"
        cfg.data.dataloader.use_lazy_h5 = backend == "lazy_h5"
        cfg.data.dataloader.use_lazy_zarr = False
        cfg.data.dataloader.use_cache = False
        cfg.data.train.image = str(img_path)
        cfg.data.train.label = str(lbl_path)
        cfg.data.val.image = str(img_path)
        cfg.data.val.label = str(lbl_path)
        cfg.optimization.n_steps_per_epoch = 2
        cfg.optimization.val_steps_per_epoch = 2

        dm = create_datamodule(cfg, mode="train")
        assert dm.train_dataloader().worker_init_fn is _seed_dataloader_worker
        assert dm.val_dataloader().worker_init_fn is _seed_dataloader_worker
