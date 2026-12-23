"""PR-04 regression tests: keep_input_on_cpu, worker RNG seeding, and train/val split leakage."""

from __future__ import annotations

import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import h5py
import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from connectomics.config import Config
from connectomics.data.datasets.dataset_volume_cached import CachedVolumeDataset
from connectomics.data.datasets.dataset_volume_h5_lazy import LazyH5VolumeDataset
from connectomics.data.datasets.dataset_volume_zarr_lazy import LazyZarrVolumeDataset
from connectomics.data.datasets.split import (
    pad_volume_to_size,
    split_volume_by_ranges,
)
from connectomics.runtime.preflight import validate_runtime_coherence
from connectomics.training.lightning.data import (
    ConnectomicsDataModule,
    _IterNumDataset,
    connectomics_worker_init_fn,
)
from connectomics.training.lightning.data_factory import create_datamodule
from connectomics.training.lightning.model import ConnectomicsModule
from connectomics.utils.transforms import Compose, MapTransform, RandomizableTransform

# (persistent_workers, start_method). None is the platform default: fork on Linux, spawn on macOS.
# Persistent workers must see a new epoch under both.
WORKER_MODES = [(False, None), (True, None), (True, "spawn")]

# ---------------------------------------------------------------------------
# Helpers (module-level so DataLoader worker pickling/forking works cleanly)
# ---------------------------------------------------------------------------


def _encode_coord_volume(shape: tuple[int, int, int]) -> np.ndarray:
    """Encode exact 1-based (z, y, x) coordinates into every voxel (0 reserved for padding)."""
    d, h, w = shape
    zz: np.ndarray
    yy: np.ndarray
    xx: np.ndarray
    zz, yy, xx = np.meshgrid(
        np.arange(1, d + 1, dtype=np.int32),
        np.arange(1, h + 1, dtype=np.int32),
        np.arange(1, w + 1, dtype=np.int32),
        indexing="ij",
    )
    return zz * 10000 + yy * 100 + xx


def _decode_z_coords(values: np.ndarray) -> np.ndarray:
    """Decode 0-based z indices from non-zero encoded voxel values."""
    arr = np.rint(values).astype(np.int64)
    return (arr // 10000) - 1


def _decode_y_coords(values: np.ndarray) -> np.ndarray:
    """Decode 0-based y indices from non-zero encoded voxel values."""
    arr = np.rint(values).astype(np.int64)
    return ((arr % 10000) // 100) - 1


def _write_h5_volume(path: Path, data: np.ndarray) -> str:
    with h5py.File(path, "w") as f:
        f.create_dataset("main", data=data)
    return str(path)


def _write_zarr_volume(path: Path, data: np.ndarray) -> str:
    zarr = pytest.importorskip("zarr")
    arr = zarr.open(str(path), mode="w", shape=data.shape, dtype=data.dtype, chunks=(8, 8, 8))
    arr[:] = data
    return str(path)


class _RecordWorkerRngd(MapTransform, RandomizableTransform):
    """Randomizable transform recording worker RNG draws and thread limits."""

    def __init__(self, keys=("image",)):
        MapTransform.__init__(self, keys)
        RandomizableTransform.__init__(self, prob=1.0)
        self._transform_draw = 0

    def randomize(self, data: Any = None) -> None:
        self._transform_draw = int(self.R.randint(0, 2**31 - 1))

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        self.randomize(d)
        worker_info = torch.utils.data.get_worker_info()
        worker_id = -1 if worker_info is None else int(worker_info.id)
        d["worker_id"] = torch.tensor(worker_id, dtype=torch.int64)
        d["transform_draw"] = torch.tensor(self._transform_draw, dtype=torch.int64)
        d["py_draw"] = torch.tensor(random.randint(0, 2**31 - 1), dtype=torch.int64)
        d["np_draw"] = torch.tensor(int(np.random.randint(0, 2**31 - 1)), dtype=torch.int64)
        d["omp_threads"] = torch.tensor(int(os.environ.get("OMP_NUM_THREADS", "0")))
        d["mkl_threads"] = torch.tensor(int(os.environ.get("MKL_NUM_THREADS", "0")))
        d["openblas_threads"] = torch.tensor(int(os.environ.get("OPENBLAS_NUM_THREADS", "0")))
        d["torch_threads"] = torch.tensor(int(torch.get_num_threads()))
        if not isinstance(d["image"], torch.Tensor):
            d["image"] = torch.as_tensor(d["image"], dtype=torch.float32)
        return d


# ---------------------------------------------------------------------------
# 1. keep_input_on_cpu=True double bug tests
# ---------------------------------------------------------------------------


def _make_tiny_module(cfg: Config) -> ConnectomicsModule:
    cfg.model.loss.losses = [
        {
            "function": "BCEWithLogitsLoss",
            "weight": 1.0,
            "pred_slice": "0:1",
            "target_slice": "0:1",
        }
    ]
    model = torch.nn.Conv3d(1, 1, kernel_size=1)
    return ConnectomicsModule(cfg, model=model)


def test_keep_input_on_cpu_reads_canonical_window_and_skips_device_transfer(monkeypatch):
    cfg = Config()
    cfg.inference.window.keep_input_on_cpu = True

    module = _make_tiny_module(cfg)
    module._trainer = SimpleNamespace(testing=True, predicting=False)

    seen_batches: List[Dict[str, Any]] = []

    def fake_super_transfer(self, batch, device, dataloader_idx):
        seen_batches.append(dict(batch))
        moved = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                moved[k] = v.clone() + 10.0  # Sentinel proving transfer touched non-preserved keys
            else:
                moved[k] = v
        return moved

    monkeypatch.setattr(pl.LightningModule, "transfer_batch_to_device", fake_super_transfer)

    cpu_image = torch.zeros((1, 1, 8, 8, 8))
    cpu_label = torch.ones((1, 1, 8, 8, 8))
    cpu_mask = torch.full((1, 1, 8, 8, 8), 2.0)
    extra_tensor = torch.tensor([5.0])
    batch = {
        "image": cpu_image,
        "label": cpu_label,
        "mask": cpu_mask,
        "extra": extra_tensor,
        "filename": ["vol0.h5"],
    }

    result = module.transfer_batch_to_device(batch, torch.device("cpu"), 0)

    assert len(seen_batches) == 1
    assert "image" not in seen_batches[0]
    assert "label" not in seen_batches[0]
    assert "mask" not in seen_batches[0]
    assert "extra" in seen_batches[0]
    assert seen_batches[0]["filename"] == ["vol0.h5"]

    # Preserved keys are reattached verbatim on CPU without being transferred.
    assert result["image"] is cpu_image
    assert result["label"] is cpu_label
    assert result["mask"] is cpu_mask
    assert torch.equal(result["extra"], torch.tensor([15.0]))
    assert result["filename"] == ["vol0.h5"]
    # Input dict is never mutated.
    assert set(batch.keys()) == {"image", "label", "mask", "extra", "filename"}


def test_keep_input_on_cpu_preserves_list_batches_and_disabled_mode_moves_all(monkeypatch):
    cfg = Config()
    cfg.inference.window.keep_input_on_cpu = True
    module = _make_tiny_module(cfg)
    module._trainer = SimpleNamespace(testing=False, predicting=True)

    seen_keys: List[set[str]] = []

    def fake_super_transfer(self, batch, device, dataloader_idx):
        seen_keys.append(set(batch.keys()))
        return dict(batch)

    monkeypatch.setattr(pl.LightningModule, "transfer_batch_to_device", fake_super_transfer)

    imgs = [torch.zeros((1, 4, 4, 4)), torch.ones((1, 4, 4, 4))]
    lbls = [torch.zeros((1, 4, 4, 4)), None]
    out = module.transfer_batch_to_device(
        {"image": imgs, "label": lbls, "filename": ["a.h5", "b.h5"]},
        torch.device("cpu"),
        0,
    )
    assert seen_keys[-1] == {"filename"}
    assert out["image"][0] is imgs[0] and out["image"][1] is imgs[1]
    assert out["label"][0] is lbls[0] and out["label"][1] is None

    # When disabled, image/label are passed through normally.
    cfg.inference.window.keep_input_on_cpu = False
    module.transfer_batch_to_device(
        {"image": imgs[0], "label": lbls[0], "filename": ["a.h5"]},
        torch.device("cpu"),
        0,
    )
    assert seen_keys[-1] == {"image", "label", "filename"}


# ---------------------------------------------------------------------------
# 2. Worker RNG seeding (2-epoch x 2-run) & validation reseeding tests
# ---------------------------------------------------------------------------


def _collect_epoch_records(loader: DataLoader) -> Dict[str, List[int]]:
    records: Dict[str, List[int]] = {
        "worker_id": [],
        "transform_draw": [],
        "py_draw": [],
        "np_draw": [],
        "patch_sig": [],
        "omp_threads": [],
        "mkl_threads": [],
        "openblas_threads": [],
        "torch_threads": [],
    }
    for batch in loader:
        for i in range(len(batch["worker_id"])):
            records["worker_id"].append(int(batch["worker_id"][i]))
            records["transform_draw"].append(int(batch["transform_draw"][i]))
            records["py_draw"].append(int(batch["py_draw"][i]))
            records["np_draw"].append(int(batch["np_draw"][i]))
            records["patch_sig"].append(int(torch.round(batch["image"][i, 0, 0, 0, 0]).item()))
            records["omp_threads"].append(int(batch["omp_threads"][i]))
            records["mkl_threads"].append(int(batch["mkl_threads"][i]))
            records["openblas_threads"].append(int(batch["openblas_threads"][i]))
            records["torch_threads"].append(int(batch["torch_threads"][i]))
    return records


@pytest.mark.parametrize("persistent_workers", [False, True])
def test_worker_seeding_two_epochs_two_runs(tmp_path, persistent_workers):
    vol = _encode_coord_volume((24, 24, 24)).astype(np.float32)
    img_path = _write_h5_volume(tmp_path / "img.h5", vol)

    def _run_two_epochs(base_seed: int):
        pl.seed_everything(base_seed, workers=False)
        ds = CachedVolumeDataset(
            image_paths=[img_path],
            patch_size=(8, 8, 8),
            iter_num=12,
            transforms=Compose([_RecordWorkerRngd(keys=["image"])]),
            mode="train",
            foreground_threshold=0.0,
        )
        loader = DataLoader(
            ds,
            batch_size=2,
            shuffle=False,
            num_workers=2,
            persistent_workers=persistent_workers,
            worker_init_fn=connectomics_worker_init_fn,
        )
        ep0 = _collect_epoch_records(loader)
        ep1 = _collect_epoch_records(loader)
        return ep0, ep1

    run_a_ep0, run_a_ep1 = _run_two_epochs(base_seed=2026)
    run_b_ep0, run_b_ep1 = _run_two_epochs(base_seed=2026)

    # Both workers executed and pinned BLAS/OMP/Torch threads to 1.
    assert set(run_a_ep0["worker_id"]) == {0, 1}
    assert all(v == 1 for v in run_a_ep0["omp_threads"])
    assert all(v == 1 for v in run_a_ep0["mkl_threads"])
    assert all(v == 1 for v in run_a_ep0["openblas_threads"])
    assert all(v == 1 for v in run_a_ep0["torch_threads"])

    # Worker 0 != Worker 1 across R, Python random, NumPy random, and crop locations.
    w0_transform = [
        d for w, d in zip(run_a_ep0["worker_id"], run_a_ep0["transform_draw"]) if w == 0
    ]
    w1_transform = [
        d for w, d in zip(run_a_ep0["worker_id"], run_a_ep0["transform_draw"]) if w == 1
    ]
    w0_py = [d for w, d in zip(run_a_ep0["worker_id"], run_a_ep0["py_draw"]) if w == 0]
    w1_py = [d for w, d in zip(run_a_ep0["worker_id"], run_a_ep0["py_draw"]) if w == 1]
    w0_np = [d for w, d in zip(run_a_ep0["worker_id"], run_a_ep0["np_draw"]) if w == 0]
    w1_np = [d for w, d in zip(run_a_ep0["worker_id"], run_a_ep0["np_draw"]) if w == 1]
    w0_patch = [d for w, d in zip(run_a_ep0["worker_id"], run_a_ep0["patch_sig"]) if w == 0]
    w1_patch = [d for w, d in zip(run_a_ep0["worker_id"], run_a_ep0["patch_sig"]) if w == 1]

    assert w0_transform != w1_transform
    assert w0_py != w1_py
    assert w0_np != w1_np
    assert w0_patch != w1_patch

    # Epoch 0 != Epoch 1 under both persistent_workers=False and persistent_workers=True.
    assert run_a_ep0["transform_draw"] != run_a_ep1["transform_draw"]
    assert run_a_ep0["py_draw"] != run_a_ep1["py_draw"]
    assert run_a_ep0["np_draw"] != run_a_ep1["np_draw"]
    assert run_a_ep0["patch_sig"] != run_a_ep1["patch_sig"]

    # Run A == Run B bit-for-bit across both epochs for the same base_seed.
    assert run_a_ep0 == run_b_ep0
    assert run_a_ep1 == run_b_ep1


@pytest.mark.parametrize("persistent_workers,start_method", WORKER_MODES)
def test_validation_reseeding_patch_dataset_across_epochs(
    tmp_path, persistent_workers, start_method
):
    vol = _encode_coord_volume((24, 24, 24)).astype(np.float32)
    img_path = _write_h5_volume(tmp_path / "val_img.h5", vol)

    def _run_val_epochs(base_seed: int):
        ds = CachedVolumeDataset(
            image_paths=[img_path],
            patch_size=(8, 8, 8),
            iter_num=10,
            transforms=Compose([_RecordWorkerRngd(keys=["image"])]),
            mode="train",  # Mirrors val_random_sampling=True from data_factory
            foreground_threshold=0.0,
        )
        loader = DataLoader(
            ds,
            batch_size=2,
            shuffle=False,
            num_workers=2,
            persistent_workers=persistent_workers,
            worker_init_fn=connectomics_worker_init_fn,
            multiprocessing_context=start_method,
        )
        ds.set_epoch(0, base_seed=base_seed)
        ep0 = _collect_epoch_records(loader)
        ds.set_epoch(1, base_seed=base_seed)
        ep1 = _collect_epoch_records(loader)
        # Re-selecting epoch 0 on the same (possibly persistent) loader reproduces ep0 exactly.
        ds.set_epoch(0, base_seed=base_seed)
        ep0_repeat = _collect_epoch_records(loader)
        return ep0, ep1, ep0_repeat

    a0, a1, a0_rep = _run_val_epochs(base_seed=777)
    b0, b1, _ = _run_val_epochs(base_seed=777)

    assert a0["patch_sig"] != a1["patch_sig"]
    assert a0["transform_draw"] != a1["transform_draw"]
    assert a0["patch_sig"] == a0_rep["patch_sig"]
    assert a0["transform_draw"] == a0_rep["transform_draw"]
    assert a0["patch_sig"] == b0["patch_sig"]
    assert a0["transform_draw"] == b0["transform_draw"]
    assert a1["patch_sig"] == b1["patch_sig"]
    assert a1["transform_draw"] == b1["transform_draw"]


@pytest.mark.parametrize("persistent_workers,start_method", WORKER_MODES)
def test_validation_reseeding_iter_num_dataset_across_epochs(
    tmp_path, persistent_workers, start_method
):
    from connectomics.utils.transforms import Dataset as RecordDataset
    from connectomics.utils.transforms import RandSpatialCropd

    vol = _encode_coord_volume((24, 24, 24)).astype(np.float32)[None, ...]

    def _run_val_epochs(base_seed: int):
        base_ds = RecordDataset(
            data=[{"image": vol.copy()}],
            transform=Compose(
                [
                    RandSpatialCropd(
                        keys=["image"],
                        roi_size=(8, 8, 8),
                        random_center=True,
                        random_size=False,
                    ),
                    _RecordWorkerRngd(keys=["image"]),
                ]
            ),
        )
        ds = _IterNumDataset(base_ds, iter_num=10)
        loader = DataLoader(
            ds,
            batch_size=2,
            shuffle=False,
            num_workers=2,
            persistent_workers=persistent_workers,
            worker_init_fn=connectomics_worker_init_fn,
            multiprocessing_context=start_method,
        )
        ds.set_epoch(0, base_seed=base_seed)
        ep0 = _collect_epoch_records(loader)
        ds.set_epoch(1, base_seed=base_seed)
        ep1 = _collect_epoch_records(loader)
        return ep0, ep1

    a0, a1 = _run_val_epochs(base_seed=909)
    b0, b1 = _run_val_epochs(base_seed=909)

    assert a0["patch_sig"] != a1["patch_sig"]
    assert a0["transform_draw"] != a1["transform_draw"]
    assert a0["patch_sig"] == b0["patch_sig"]
    assert a0["transform_draw"] == b0["transform_draw"]
    assert a1["patch_sig"] == b1["patch_sig"]
    assert a1["transform_draw"] == b1["transform_draw"]


# ---------------------------------------------------------------------------
# 3. Train/Val split voxel-coordinate leakage tests (all backends)
# ---------------------------------------------------------------------------


def _build_split_cfg(
    *,
    image_path: str,
    label_path: str,
    label_aux_path: str,
    backend: str,
    split_pad_mode: str,
    split_axis: int = 0,
    train_range: List[float] | None = None,
    val_range: List[float] | None = None,
) -> Config:
    cfg = Config()
    cfg.system.num_gpus = 0
    cfg.system.num_workers = 0
    cfg.data.train.image = image_path
    cfg.data.train.label = label_path
    cfg.data.train.label_aux = label_aux_path
    cfg.data.val.image = None
    cfg.data.val.label = None
    cfg.data.val.label_aux = None

    cfg.data.split_enabled = True
    cfg.data.split_axis = split_axis
    cfg.data.split_train_range = train_range or [0.1, 0.5]  # z in [4, 20) on D=40
    cfg.data.split_val_range = val_range or [0.6, 0.75]  # z in [24, 30) on D=40 (< patch_size=12)
    cfg.data.split_pad_val = True
    cfg.data.split_pad_mode = split_pad_mode

    cfg.data.dataloader.patch_size = [12, 12, 12]
    cfg.model.input_size = [12, 12, 12]
    cfg.data.dataloader.batch_size = 2
    cfg.data.dataloader.persistent_workers = False
    cfg.data.dataloader.use_cache = False
    cfg.data.dataloader.use_preloaded_cache_train = False
    cfg.data.dataloader.use_preloaded_cache_val = False
    cfg.data.dataloader.use_lazy_h5 = False
    cfg.data.dataloader.use_lazy_zarr = False
    cfg.data.dataloader.cached_sampling_foreground_threshold = 0.0
    cfg.data.dataloader.val_random_sampling = True

    if backend == "cached":
        cfg.data.dataloader.use_preloaded_cache_train = True
        cfg.data.dataloader.use_preloaded_cache_val = True
    elif backend == "cached_mixed":
        cfg.data.dataloader.use_preloaded_cache_train = True
        cfg.data.dataloader.use_preloaded_cache_val = False
    elif backend == "lazy_h5":
        cfg.data.dataloader.use_lazy_h5 = True
    elif backend == "lazy_zarr":
        cfg.data.dataloader.use_lazy_zarr = True
    elif backend == "standard":
        pass
    elif backend == "standard_cache":
        cfg.data.dataloader.use_cache = True
    else:
        raise ValueError(f"Unknown backend {backend}")

    cfg.data.image_transform.normalize = "none"
    cfg.data.label_transform.normalize = False
    cfg.data.label_transform.targets = []
    cfg.data.data_transform.pad_size = [0, 0, 0]
    cfg.optimization.n_steps_per_epoch = 4
    cfg.optimization.val_steps_per_epoch = 4
    return cfg


@pytest.mark.parametrize(
    "backend",
    ["cached", "cached_mixed", "lazy_h5", "lazy_zarr", "standard", "standard_cache"],
)
@pytest.mark.parametrize("split_pad_mode", ["reflect", "replicate", "constant"])
def test_volumetric_split_zero_leakage_across_all_backends(tmp_path, backend, split_pad_mode):
    shape = (40, 20, 20)
    coords = _encode_coord_volume(shape)
    img_arr = coords.astype(np.float32)
    lbl_arr = coords.astype(np.int32)
    aux_arr = coords.astype(np.float32)

    if backend == "lazy_zarr":
        img_path = _write_zarr_volume(tmp_path / "img.zarr", img_arr)
        lbl_path = _write_zarr_volume(tmp_path / "lbl.zarr", lbl_arr)
        aux_path = _write_zarr_volume(tmp_path / "aux.zarr", aux_arr)
    else:
        img_path = _write_h5_volume(tmp_path / "img.h5", img_arr)
        lbl_path = _write_h5_volume(tmp_path / "lbl.h5", lbl_arr)
        aux_path = _write_h5_volume(tmp_path / "aux.h5", aux_arr)

    cfg = _build_split_cfg(
        image_path=img_path,
        label_path=lbl_path,
        label_aux_path=aux_path,
        backend=backend,
        split_pad_mode=split_pad_mode,
    )
    validate_runtime_coherence(cfg)
    dm = create_datamodule(cfg, mode="train")

    # Verify train crops draw strictly from z in [4, 20) across image, label, and label_aux.
    train_batches = list(dm.train_dataloader())
    assert len(train_batches) > 0
    for batch in train_batches:
        for key in ("image", "label", "label_aux"):
            arr = batch[key].numpy()
            assert arr.shape[-3:] == (12, 12, 12)
            assert np.all(arr > 0), f"Unexpected zero padding in train {key} for {backend}"
            zs = _decode_z_coords(arr)
            assert int(zs.min()) >= 4, f"Train {key} leaked below start (min z={zs.min()})"
            assert int(zs.max()) < 20, f"Train {key} leaked past end (max z={zs.max()})"
        # Spatial alignment across image, label, and label_aux.
        np.testing.assert_allclose(batch["image"].numpy(), batch["label"].numpy(), atol=0.0)
        np.testing.assert_allclose(batch["image"].numpy(), batch["label_aux"].numpy(), atol=0.0)

    # Verify val crops draw strictly from z in [24, 30) (6 slices padded symmetrically to 12).
    val_batches = list(dm.val_dataloader())
    assert len(val_batches) > 0
    for batch in val_batches:
        for key in ("image", "label", "label_aux"):
            arr = batch[key].numpy()
            assert arr.shape[-3:] == (12, 12, 12)

            # Central 6 slices [3:9] must be the exact real validation z coordinates [24..29].
            center = arr[:, :, 3:9, :, :]
            assert np.all(center > 0)
            center_z = _decode_z_coords(center)
            expected_z = np.arange(24, 30, dtype=np.int64)[None, None, :, None, None]
            np.testing.assert_array_equal(center_z, np.broadcast_to(expected_z, center_z.shape))

            # Border slices [0:3] and [9:12] must draw only from val region or exact 0.
            border_lo = arr[:, :, :3, :, :]
            border_hi = arr[:, :, 9:, :, :]
            if split_pad_mode == "constant":
                assert np.all(border_lo == 0)
                assert np.all(border_hi == 0)
            else:
                assert np.all(border_lo > 0)
                assert np.all(border_hi > 0)
                lo_z = _decode_z_coords(border_lo)
                hi_z = _decode_z_coords(border_hi)
                assert int(lo_z.min()) >= 24 and int(lo_z.max()) < 30
                assert int(hi_z.min()) >= 24 and int(hi_z.max()) < 30
                if split_pad_mode == "replicate":
                    assert np.all(lo_z == 24)
                    assert np.all(hi_z == 29)
                elif split_pad_mode == "reflect":
                    np.testing.assert_array_equal(
                        lo_z[0, 0, :, 0, 0], np.array([27, 26, 25], dtype=np.int64)
                    )
                    np.testing.assert_array_equal(
                        hi_z[0, 0, :, 0, 0], np.array([28, 27, 26], dtype=np.int64)
                    )

        np.testing.assert_allclose(batch["image"].numpy(), batch["label"].numpy(), atol=0.0)
        np.testing.assert_allclose(batch["image"].numpy(), batch["label_aux"].numpy(), atol=0.0)


def test_volumetric_split_along_y_axis_honors_non_z_ranges(tmp_path):
    shape = (16, 40, 16)
    coords = _encode_coord_volume(shape).astype(np.float32)
    img_path = _write_h5_volume(tmp_path / "img_y.h5", coords)
    lbl_path = _write_h5_volume(tmp_path / "lbl_y.h5", coords.astype(np.int32))
    aux_path = _write_h5_volume(tmp_path / "aux_y.h5", coords)

    cfg = _build_split_cfg(
        image_path=img_path,
        label_path=lbl_path,
        label_aux_path=aux_path,
        backend="lazy_h5",
        split_pad_mode="constant",
        split_axis=1,
        train_range=[0.1, 0.5],  # y in [4, 20)
        val_range=[0.6, 0.75],  # y in [24, 30)
    )
    dm = create_datamodule(cfg, mode="train")

    for batch in dm.train_dataloader():
        ys = _decode_y_coords(batch["image"].numpy())
        assert int(ys.min()) >= 4 and int(ys.max()) < 20

    for batch in dm.val_dataloader():
        arr = batch["image"].numpy()
        nonzero = arr[arr > 0]
        ys = _decode_y_coords(nonzero)
        assert int(ys.min()) >= 24 and int(ys.max()) < 30
        assert np.all(arr[:, :, :, :3, :] == 0)
        assert np.all(arr[:, :, :, 9:, :] == 0)


def test_split_volume_by_ranges_and_pad_volume_small_tensor_reflect():
    t_slices, v_slices = split_volume_by_ranges((100, 32, 32), (0.1, 0.5), (0.6, 0.7), axis=0)
    assert t_slices == (slice(10, 50), slice(None), slice(None))
    assert v_slices == (slice(60, 70), slice(None), slice(None))

    with pytest.raises(ValueError, match="Overlapping"):
        split_volume_by_ranges((100, 32, 32), (0.0, 0.6), (0.5, 0.9), axis=0)

    # Small val slice (4 < patch_size/2=8) with reflect padding must match numpy on torch tensors.
    np_small = np.arange(1, 4 * 6 * 6 + 1, dtype=np.float32).reshape(1, 4, 6, 6)
    torch_small = torch.from_numpy(np_small.copy())
    np_padded = pad_volume_to_size(np_small, (16, 6, 6), mode="reflect")
    torch_padded = pad_volume_to_size(torch_small, (16, 6, 6), mode="reflect")
    assert tuple(torch_padded.shape) == (1, 16, 6, 6)
    np.testing.assert_allclose(torch_padded.numpy(), np_padded)


@pytest.mark.parametrize("bad_dataset_type", ["filename", "tile"])
def test_split_enabled_rejects_unsupported_backends_in_preflight_and_factory(bad_dataset_type):
    cfg = Config()
    cfg.data.split_enabled = True
    cfg.data.train.dataset_type = bad_dataset_type
    cfg.data.train.image = None
    cfg.data.val.image = None

    with pytest.raises(ValueError, match="split_enabled=True is not supported"):
        validate_runtime_coherence(cfg)

    with pytest.raises(ValueError, match="split_enabled=True is not supported"):
        create_datamodule(cfg, mode="train")


def test_split_enabled_rejects_overlapping_ranges_and_volume_crop(tmp_path):
    vol = np.zeros((20, 16, 16), dtype=np.float32)
    img_path = _write_h5_volume(tmp_path / "img.h5", vol)

    cfg = Config()
    cfg.data.split_enabled = True
    cfg.data.train.image = img_path
    cfg.data.split_train_range = [0.0, 0.7]
    cfg.data.split_val_range = [0.6, 1.0]
    with pytest.raises(ValueError, match="overlaps"):
        validate_runtime_coherence(cfg)

    cfg_crop = Config()
    cfg_crop.data.split_enabled = True
    cfg_crop.data.train.image = img_path
    cfg_crop.data.dataloader.patch_size = [8, 8, 8]
    cfg_crop.model.input_size = [8, 8, 8]
    cfg_crop.data.train.crop = [0, 10, 0, 10, 0, 10]
    with pytest.raises(ValueError, match="cannot be combined with data.train.crop"):
        validate_runtime_coherence(cfg_crop)


# ---------------------------------------------------------------------------
# 4. Preload bug, persistent_workers flag, headless input(), startup logging
# ---------------------------------------------------------------------------


def test_val_preload_flag_independent_of_train_preload(tmp_path):
    vol = np.zeros((16, 16, 16), dtype=np.float32)
    train_img = _write_h5_volume(tmp_path / "train.h5", vol)
    val_img = _write_h5_volume(tmp_path / "val.h5", vol)

    cfg = Config()
    cfg.system.num_gpus = 0
    cfg.system.num_workers = 0
    cfg.data.train.image = train_img
    cfg.data.val.image = val_img
    cfg.data.dataloader.patch_size = [8, 8, 8]
    cfg.model.input_size = [8, 8, 8]
    cfg.data.dataloader.batch_size = 1
    cfg.data.dataloader.use_preloaded_cache_train = True
    cfg.data.dataloader.use_preloaded_cache_val = False
    cfg.data.image_transform.normalize = "none"
    cfg.optimization.n_steps_per_epoch = 2
    cfg.optimization.val_steps_per_epoch = 2

    dm = create_datamodule(cfg, mode="train")
    assert isinstance(dm.train_dataloader().dataset, CachedVolumeDataset)
    assert isinstance(dm.val_dataloader().dataset, _IterNumDataset)
    assert not isinstance(dm.val_dataloader().dataset, CachedVolumeDataset)


@pytest.mark.parametrize("backend", ["cached", "lazy_h5", "lazy_zarr", "standard"])
@pytest.mark.parametrize("persistent_workers", [False, True])
def test_factory_respects_persistent_workers_and_wires_worker_init_fn(
    tmp_path, backend, persistent_workers
):
    vol = np.zeros((16, 16, 16), dtype=np.float32)
    if backend == "lazy_zarr":
        img_path = _write_zarr_volume(tmp_path / "img.zarr", vol)
    else:
        img_path = _write_h5_volume(tmp_path / "img.h5", vol)

    cfg = Config()
    cfg.system.num_gpus = 0
    cfg.system.num_workers = 2
    cfg.data.train.image = img_path
    cfg.data.val.image = img_path
    cfg.data.dataloader.patch_size = [8, 8, 8]
    cfg.model.input_size = [8, 8, 8]
    cfg.data.dataloader.batch_size = 1
    cfg.data.dataloader.persistent_workers = persistent_workers
    cfg.data.dataloader.use_preloaded_cache_train = backend == "cached"
    cfg.data.dataloader.use_preloaded_cache_val = backend == "cached"
    cfg.data.dataloader.use_lazy_h5 = backend == "lazy_h5"
    cfg.data.dataloader.use_lazy_zarr = backend == "lazy_zarr"
    cfg.data.image_transform.normalize = "none"
    cfg.optimization.n_steps_per_epoch = 2
    cfg.optimization.val_steps_per_epoch = 2

    dm = create_datamodule(cfg, mode="train")
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    assert train_loader.persistent_workers is persistent_workers
    assert val_loader.persistent_workers is persistent_workers
    assert train_loader.worker_init_fn is connectomics_worker_init_fn
    assert val_loader.worker_init_fn is connectomics_worker_init_fn

    if backend == "lazy_h5":
        assert isinstance(train_loader.dataset, LazyH5VolumeDataset)
    elif backend == "lazy_zarr":
        assert isinstance(train_loader.dataset, LazyZarrVolumeDataset)


def test_missing_known_dataset_never_blocks_on_input_in_headless_or_ddp(monkeypatch, tmp_path):
    def _forbid_input(*args, **kwargs):
        pytest.fail("input() must not be called in headless or distributed runs")

    monkeypatch.setattr("builtins.input", _forbid_input)
    monkeypatch.setenv("RANK", "0")

    cfg = Config()
    cfg.data.train.image = str(tmp_path / "datasets" / "lucchi" / "img" / "train_im.tif")
    cfg.data.dataloader.patch_size = [8, 8, 8]

    with pytest.raises(FileNotFoundError, match="pytc-download"):
        create_datamodule(cfg, mode="train")


def test_create_datamodule_does_not_build_throwaway_dataloaders(monkeypatch, tmp_path):
    vol = np.zeros((16, 16, 16), dtype=np.float32)
    img_path = _write_h5_volume(tmp_path / "img.h5", vol)

    calls = {"train": 0, "val": 0, "test": 0}
    orig_train = ConnectomicsDataModule.train_dataloader
    orig_val = ConnectomicsDataModule.val_dataloader
    orig_test = ConnectomicsDataModule.test_dataloader

    def spy_train(self):
        calls["train"] += 1
        return orig_train(self)

    def spy_val(self):
        calls["val"] += 1
        return orig_val(self)

    def spy_test(self):
        calls["test"] += 1
        return orig_test(self)

    monkeypatch.setattr(ConnectomicsDataModule, "train_dataloader", spy_train)
    monkeypatch.setattr(ConnectomicsDataModule, "val_dataloader", spy_val)
    monkeypatch.setattr(ConnectomicsDataModule, "test_dataloader", spy_test)

    cfg = Config()
    cfg.system.num_gpus = 0
    cfg.system.num_workers = 0
    cfg.data.train.image = img_path
    cfg.data.val.image = img_path
    cfg.data.test.image = img_path
    cfg.data.dataloader.patch_size = [8, 8, 8]
    cfg.model.input_size = [8, 8, 8]
    cfg.data.dataloader.use_preloaded_cache_train = False
    cfg.data.dataloader.use_preloaded_cache_val = False
    cfg.data.image_transform.normalize = "none"
    cfg.optimization.n_steps_per_epoch = 2
    cfg.optimization.val_steps_per_epoch = 2

    create_datamodule(cfg, mode="train")
    create_datamodule(cfg, mode="test")

    assert calls == {"train": 0, "val": 0, "test": 0}
