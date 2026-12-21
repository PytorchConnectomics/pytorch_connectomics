"""Inference does each piece of work once: network forwards, chunk reads, log scans."""

from __future__ import annotations

import logging

import h5py
import numpy as np
import pytest
import torch
import zarr

from connectomics.config import Config
from connectomics.config.schema.model import ModelHeadConfig
from connectomics.inference import InferenceManager, lazy_readers
from connectomics.inference import lazy as lazy_module
from connectomics.inference import output as output_module
from connectomics.inference.lazy import lazy_predict_volume
from connectomics.inference.lazy_readers import LazyVolumeAccessor

HEADS = ["aff", "sdt"]


class _CountingHeads:
    """Two-head fake network that counts its forward passes."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self.calls += 1
        aff = torch.cat([0.5 * x, x - 1.0, 0.25 * x.flip(-1)], dim=1)
        sdt = 2.0 * x + x.mean(dim=(2, 3, 4), keepdim=True)
        return {"aff": aff, "sdt": sdt}


def _two_head_cfg(*, tta: bool) -> Config:
    cfg = Config()
    cfg.data.image_transform.normalize = "none"
    cfg.system.num_workers = 0
    cfg.data.dataloader.patch_size = [4, 4, 4]
    cfg.model.output_size = [4, 4, 4]
    cfg.model.heads = {
        "aff": ModelHeadConfig(out_channels=3),
        "sdt": ModelHeadConfig(out_channels=1),
    }
    cfg.inference.model.head = "aff,sdt"
    cfg.inference.model.channel_activations = [
        {"channels": "0:3", "activation": "sigmoid"},
        {"channels": "3:4", "activation": "tanh"},
    ]
    cfg.inference.window.window_size = [4, 4, 4]
    cfg.inference.window.sw_batch_size = 3
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "bump"
    cfg.inference.test_time_augmentation.enabled = tta
    cfg.inference.test_time_augmentation.flip_axes = "all"
    return cfg


def _write_zarr(path, volume: np.ndarray, chunks) -> str:
    array = zarr.open(str(path), mode="w", shape=volume.shape, chunks=chunks, dtype=volume.dtype)
    array[:] = volume
    return str(path)


@pytest.mark.parametrize("tta", [False, True])
def test_lazy_multi_head_runs_the_network_once_per_window_batch(tmp_path, tta):
    cfg = _two_head_cfg(tta=tta)
    volume = np.random.default_rng(0).random((8, 10, 12), dtype=np.float32)
    image_path = _write_zarr(tmp_path / "image.zarr", volume, chunks=(4, 4, 4))
    mask = (np.random.default_rng(1).random(volume.shape) > 0.3).astype(np.uint8)
    mask_path = _write_zarr(tmp_path / "mask.zarr", mask, chunks=(4, 4, 4))

    expected = {}
    single_head_calls = set()
    for head in HEADS:
        network = _CountingHeads()
        expected[head] = lazy_predict_volume(
            cfg, network, image_path, mask_path=mask_path, requested_head=head
        )
        single_head_calls.add(network.calls)
    assert len(single_head_calls) == 1

    network = _CountingHeads()
    predictions = lazy_module.lazy_predict_volume_heads(
        cfg, network, image_path, heads=HEADS, mask_path=mask_path
    )

    assert network.calls == single_head_calls.pop()
    assert list(predictions) == HEADS
    for head in HEADS:
        assert predictions[head].dtype == expected[head].dtype
        assert torch.equal(predictions[head], expected[head])
    assert predictions["aff"].shape[1] == 3
    assert predictions["sdt"].shape[1] == 1


def test_direct_multi_head_prediction_shares_one_forward_per_tta_view():
    cfg = _two_head_cfg(tta=True)
    # do_2d disables the whole-volume sliding inferer, so each view is one forward.
    cfg.data.train.do_2d = True
    manager = InferenceManager(cfg=cfg, model=torch.nn.Identity(), forward_fn=_CountingHeads())
    assert manager.sliding_inferer is None
    images = torch.rand(2, 1, 4, 6, 6, generator=torch.Generator().manual_seed(0))

    expected = {}
    for head in HEADS:
        manager.tta.forward_fn = _CountingHeads()
        expected[head] = manager.predict_with_tta(images, requested_head=head)
        single_head_calls = manager.tta.forward_fn.calls

    network = _CountingHeads()
    manager.tta.forward_fn = network
    predictions = manager.predict_named_heads_with_tta(images, HEADS)

    assert network.calls == single_head_calls
    assert manager.tta.forward_fn is network
    for head in HEADS:
        assert torch.equal(predictions[head], expected[head])


def test_predict_heads_rejects_a_repeated_head():
    cfg = _two_head_cfg(tta=False)
    cfg.data.train.do_2d = True
    manager = InferenceManager(cfg=cfg, model=torch.nn.Identity(), forward_fn=_CountingHeads())
    with pytest.raises(ValueError, match="distinct"):
        manager.predict_named_heads_with_tta(torch.rand(1, 1, 4, 6, 6), ["aff", "aff"])


class _CountingDataset:
    """Storage array proxy that counts reads and the voxels they return."""

    def __init__(self, dataset):
        self._dataset = dataset
        self.shape = dataset.shape
        self.dtype = dataset.dtype
        self.chunks = dataset.chunks
        self.reads = 0
        self.voxels = 0

    def __getitem__(self, index):
        data = np.asarray(self._dataset[index])
        self.reads += 1
        self.voxels += data.size
        return data


def _count_storage_reads(monkeypatch) -> list[_CountingDataset]:
    opened: list[_CountingDataset] = []
    zarr_open = zarr.open

    def _open_counting(*args, **kwargs):
        opened.append(_CountingDataset(zarr_open(*args, **kwargs)))
        return opened[-1]

    monkeypatch.setattr(zarr, "open", _open_counting)
    return opened


def test_lazy_overlapping_windows_read_each_storage_chunk_once(tmp_path, monkeypatch):
    cfg = _two_head_cfg(tta=False)
    cfg.model.heads = {}
    cfg.inference.model.head = None
    cfg.inference.model.channel_activations = None
    volume = np.random.default_rng(0).integers(0, 255, (12, 12, 16), dtype=np.uint8)
    image_path = _write_zarr(tmp_path / "image.zarr", volume, chunks=(4, 4, 4))

    def _forward(x: torch.Tensor) -> torch.Tensor:
        return x * 0.01

    opened = _count_storage_reads(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(lazy_readers, "_CHUNK_CACHE_BYTES", 0, raising=False)
        expected = lazy_predict_volume(cfg, _forward, image_path)
    uncached = opened.pop()
    assert uncached.voxels > 4 * volume.size

    result = lazy_predict_volume(cfg, _forward, image_path)
    cached = opened.pop()

    assert torch.equal(result, expected)
    assert cached.voxels == volume.size
    assert cached.reads == volume.size // (4 * 4 * 4)


def _read_all_patches(accessor: LazyVolumeAccessor, patch, stride) -> list[np.ndarray]:
    shape = accessor.padded_spatial_shape
    patches = []
    for z in range(-2, shape[0], stride):
        for y in range(-2, shape[1], stride):
            for x in range(-2, shape[2], stride):
                patches.append(
                    accessor.read_patch(
                        (z, y, x), patch, outer_pad_mode="reflect", outer_pad_value=0.0
                    )
                )
    return patches


@pytest.mark.parametrize(
    "fmt,shape,chunks,kwargs",
    [
        ("zarr", (9, 10, 11), (4, 3, 5), {}),
        ("zarr", (2, 9, 10, 11), (1, 4, 3, 5), {}),
        ("zarr", (9, 10, 11, 2), (4, 3, 5, 2), {"transpose_axes": (2, 0, 1)}),
        ("h5", (9, 10, 11), (4, 3, 5), {"scale_factors": (1.0, 2.0, 2.0)}),
        ("h5", (9, 10, 11), None, {}),
        ("zarr", (9, 10, 11), (4, 3, 5), {"normalize_mode": "normal"}),
    ],
)
def test_chunk_cached_patches_are_bit_identical(tmp_path, monkeypatch, fmt, shape, chunks, kwargs):
    volume = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    if fmt == "zarr":
        path = _write_zarr(tmp_path / "volume.zarr", volume, chunks=chunks)
    else:
        path = str(tmp_path / "volume.h5")
        with h5py.File(path, "w") as handle:
            handle.create_dataset("main", data=volume, chunks=chunks)
    accessor_kwargs = dict(
        kind="image",
        context_pad=((1, 2), (0, 3), (2, 0)),
        context_pad_mode="reflect",
        **kwargs,
    )

    monkeypatch.setattr(lazy_readers, "_CHUNK_CACHE_BYTES", 0, raising=False)
    with LazyVolumeAccessor(path, **accessor_kwargs) as accessor:
        expected = _read_all_patches(accessor, (5, 6, 4), 3)
    # The small budget holds about half of the volume, so chunks are evicted and re-read.
    for budget in (volume.nbytes // 2 + 110, 1 << 20):
        monkeypatch.setattr(lazy_readers, "_CHUNK_CACHE_BYTES", budget, raising=False)
        with LazyVolumeAccessor(path, **accessor_kwargs) as accessor:
            patches = _read_all_patches(accessor, (5, 6, 4), 3)
            cache = accessor._chunk_cache
            if chunks is None:
                assert cache is None
            else:
                assert 0 < cache.nbytes <= budget
        assert len(patches) == len(expected)
        for patch, reference in zip(patches, expected):
            assert patch.dtype == reference.dtype
            assert patch.flags.c_contiguous == reference.flags.c_contiguous
            assert np.array_equal(patch, reference)


def test_intensity_scaling_scans_the_volume_only_for_debug_logs(caplog):
    class _Scanned(np.ndarray):
        scans = 0

        def min(self, *args, **kwargs):
            type(self).scans += 1
            return super().min(*args, **kwargs)

        def max(self, *args, **kwargs):
            type(self).scans += 1
            return super().max(*args, **kwargs)

    def _scale(level: int) -> np.ndarray:
        _Scanned.scans = 0
        data = np.linspace(0.0, 1.0, 24, dtype=np.float32).reshape(2, 3, 4).view(_Scanned)
        with caplog.at_level(level, logger=output_module.logger.name):
            return np.asarray(
                output_module._apply_intensity_transform(
                    data, intensity_scale=255.0, intensity_dtype="uint8", config_name="test"
                )
            )

    at_info = _scale(logging.INFO)
    assert _Scanned.scans == 0
    assert "Scaled predictions by 255.0" in caplog.text
    at_debug = _scale(logging.DEBUG)
    assert _Scanned.scans == 2
    assert np.array_equal(at_info, at_debug)
