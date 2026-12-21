from __future__ import annotations

import json

import imageio.v2 as imageio
import numpy as np
import pytest
import torch
import zarr

from connectomics.config import Config
from connectomics.data.augmentation.build import build_test_transforms
from connectomics.data.io import write_hdf5
from connectomics.inference import InferenceManager
from connectomics.inference.lazy import (
    _build_intersecting_window_slices,
    _build_window_slices,
    lazy_predict_region,
    lazy_predict_volume,
)
from connectomics.inference.lazy_readers import LazyVolumeAccessor, load_lazy_volume
from connectomics.inference.window import build_sliding_importance_map


def _identity_forward(x: torch.Tensor) -> torch.Tensor:
    return x


def _patch_mean_forward(x: torch.Tensor) -> torch.Tensor:
    return x + x.mean(dim=(2, 3, 4), keepdim=True)


def _target_context_forward(x: torch.Tensor) -> torch.Tensor:
    shifted = torch.zeros_like(x)
    shifted[..., 1:, :, :] = x[..., :-1, :, :]
    return x + shifted


def _make_cfg() -> Config:
    cfg = Config()
    cfg.data.image_transform.normalize = "none"
    cfg.inference.test_time_augmentation.enabled = False
    cfg.system.num_workers = 0
    return cfg


def _run_eager_prediction(cfg: Config, image_path: str) -> torch.Tensor:
    transforms = build_test_transforms(cfg, keys=["image"], mode="test")
    batch = transforms({"image": image_path})
    image = batch["image"].unsqueeze(0)
    manager = InferenceManager(cfg=cfg, model=torch.nn.Identity(), forward_fn=_identity_forward)
    return manager.predict_with_tta(image)


def test_lazy_sliding_window_matches_eager_inference(tmp_path):
    cfg = _make_cfg()
    cfg.data.dataloader.patch_size = [2, 3, 3]
    cfg.model.output_size = [2, 3, 3]
    cfg.inference.window.window_size = [2, 3, 3]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "bump"

    image_path = tmp_path / "lazy_eager_match.h5"
    volume = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    write_hdf5(str(image_path), volume, dataset="main")

    eager = _run_eager_prediction(cfg, str(image_path))
    lazy = lazy_predict_volume(cfg, _identity_forward, str(image_path), device="cpu")

    assert lazy.shape == eager.shape
    assert torch.allclose(lazy, eager, atol=1.0e-5)


def test_distance_transform_blending_matches_banis_weight_map():
    importance = build_sliding_importance_map(
        (5, 5, 5),
        mode="distance_transform",
        device="cpu",
        dtype=torch.float32,
    )

    assert importance[0, 0, 0] == 1
    assert importance[1, 1, 1] == 2
    assert importance[2, 2, 2] == 3
    assert torch.equal(importance[0], torch.ones(5, 5))


def test_lazy_model_output_dtype_controls_accumulators(tmp_path):
    cfg = _make_cfg()
    cfg.data.dataloader.patch_size = [2, 2, 2]
    cfg.model.output_size = [2, 2, 2]
    cfg.inference.model.output_dtype = "float16"
    cfg.inference.window.window_size = [2, 2, 2]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "constant"

    image_path = tmp_path / "lazy_output_dtype.h5"
    volume = np.linspace(0.0, 1.0, num=3 * 3 * 3, dtype=np.float32).reshape(3, 3, 3)
    write_hdf5(str(image_path), volume, dataset="main")

    lazy = lazy_predict_volume(cfg, _identity_forward, str(image_path), device="cpu")

    assert lazy.dtype == torch.float16
    # atol is ~2 fp16 ULP: identity forward should reproduce the input, but the
    # fp16 accumulator rounds each multi-window weighted average (fp16 ULP near
    # 1.0 is ~1e-3). Loose enough for that rounding, tight enough that a real
    # boundary bias (which would be >1e-2) still fails.
    assert torch.allclose(
        lazy.float(),
        torch.from_numpy(volume).unsqueeze(0).unsqueeze(0),
        atol=2.0e-3,
    )


def test_lazy_tile_accessor_reads_cross_tile_patch_and_infers_missing_json(tmp_path):
    volume = np.arange(2 * 4 * 6, dtype=np.uint8).reshape(2, 4, 6)
    tile_root = tmp_path / "im_align_10nm"
    for z in range(volume.shape[0]):
        section_dir = tile_root / f"{z:04d}"
        section_dir.mkdir(parents=True)
        for row in range(2):
            for col in range(2):
                y0 = row * 2
                x0 = col * 3
                imageio.imwrite(
                    section_dir / f"{row}_{col}.png", volume[z, y0 : y0 + 2, x0 : x0 + 3]
                )

    missing_json_path = tmp_path / "im_align_10nm.json"
    with LazyVolumeAccessor(
        str(missing_json_path),
        kind="image",
        normalize_mode="none",
    ) as accessor:
        patch = accessor.read_patch(
            (0, 1, 2),
            (2, 2, 3),
            outer_pad_mode="constant",
            outer_pad_value=0.0,
        )

    expected = volume[0:2, 1:3, 2:5].astype(np.float32)
    assert patch.shape == (1, 2, 2, 3)
    assert np.array_equal(patch[0], expected)

    metadata_path = tmp_path / "explicit_tiles.json"
    metadata = {
        "image": [f"im_align_10nm/{z:04d}/{{row}}_{{column}}.png" for z in range(2)],
        "depth": 2,
        "height": 4,
        "width": 6,
        "tile_size": [2, 3],
        "dtype": "uint8",
        "tile_st": [0, 0],
        "tile_ratio": 1.0,
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    cfg = _make_cfg()
    loaded = load_lazy_volume(cfg, str(metadata_path), kind="image", mode="test")

    assert np.array_equal(loaded, volume[np.newaxis].astype(np.float32))


def test_lazy_region_matches_full_volume_global_window_grid(tmp_path):
    cfg = _make_cfg()
    cfg.data.dataloader.patch_size = [3, 3, 3]
    cfg.model.output_size = [3, 3, 3]
    cfg.inference.window.window_size = [3, 3, 3]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "constant"
    cfg.inference.window.snap_to_edge = True

    image_path = tmp_path / "lazy_region_global_grid.h5"
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    write_hdf5(str(image_path), volume, dataset="main")

    full = lazy_predict_volume(cfg, _patch_mean_forward, str(image_path), device="cpu")
    region = lazy_predict_region(
        cfg,
        _patch_mean_forward,
        str(image_path),
        region_start=(1, 1, 2),
        region_stop=(5, 6, 7),
        device="cpu",
    )

    assert torch.allclose(region, full[..., 1:5, 1:6, 2:7], atol=1.0e-5)


def test_lazy_region_window_builder_only_enumerates_intersecting_global_grid_windows():
    image_size = (17, 19, 23)
    roi_size = (5, 6, 7)
    overlap = (0.5, 0.25, 0.5)
    region_start = (8, 8, 10)
    region_stop = (9, 10, 11)

    for snap_to_edge in (False, True):
        full_grid = _build_window_slices(
            image_size,
            roi_size,
            overlap,
            snap_to_edge=snap_to_edge,
        )
        expected = [
            patch
            for patch in full_grid
            if all(
                int(patch[axis].start) < region_stop[axis]
                and int(patch[axis].stop) > region_start[axis]
                for axis in range(3)
            )
        ]

        region_grid = _build_intersecting_window_slices(
            image_size,
            roi_size,
            overlap,
            region_start=region_start,
            region_stop=region_stop,
            snap_to_edge=snap_to_edge,
        )

        assert region_grid == expected
        assert len(region_grid) < len(full_grid)


def test_face_windows_switch_controls_the_boundary_windows():
    image_size, roi_size, overlap = (512, 1024, 1024), (128, 128, 128), (0.5, 0.5, 0.5)
    with_faces = _build_window_slices(image_size, roi_size, overlap, snap_to_edge=True)
    plain = _build_window_slices(
        image_size, roi_size, overlap, snap_to_edge=True, face_windows=False
    )
    assert len(with_faces) == 9 * 17 * 17
    assert len(plain) == 7 * 15 * 15
    # The plain grid stays inside the volume and still covers it.
    assert min(patch[0].start for patch in plain) == 0
    assert max(patch[0].stop for patch in plain) == 512
    assert min(patch[0].start for patch in with_faces) == -64


def test_lazy_region_keeps_sub_roi_edge_shape(tmp_path):
    cfg = _make_cfg()
    cfg.data.dataloader.patch_size = [3, 3, 3]
    cfg.model.output_size = [3, 3, 3]
    cfg.inference.window.window_size = [3, 3, 3]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "constant"
    cfg.inference.window.snap_to_edge = True

    image_path = tmp_path / "lazy_region_sub_roi_edge.h5"
    volume = np.arange(5 * 5 * 5, dtype=np.float32).reshape(5, 5, 5)
    write_hdf5(str(image_path), volume, dataset="main")

    full = lazy_predict_volume(cfg, _patch_mean_forward, str(image_path), device="cpu")
    region = lazy_predict_region(
        cfg,
        _patch_mean_forward,
        str(image_path),
        region_start=(4, 3, 2),
        region_stop=(5, 5, 5),
        device="cpu",
    )

    assert region.shape == (1, 1, 1, 2, 3)
    assert torch.allclose(region, full[..., 4:5, 3:5, 2:5], atol=1.0e-5)


def test_lazy_region_honors_target_context(tmp_path):
    cfg = _make_cfg()
    cfg.data.dataloader.patch_size = [3, 3, 3]
    cfg.model.output_size = [3, 3, 3]
    cfg.inference.window.window_size = [3, 3, 3]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "constant"
    cfg.inference.window.target_context = [1, 1, 1]

    image_path = tmp_path / "lazy_region_target_context.h5"
    volume = np.arange(6 * 6 * 6, dtype=np.float32).reshape(6, 6, 6)
    write_hdf5(str(image_path), volume, dataset="main")

    full = lazy_predict_volume(cfg, _target_context_forward, str(image_path), device="cpu")
    region = lazy_predict_region(
        cfg,
        _target_context_forward,
        str(image_path),
        region_start=(1, 1, 1),
        region_stop=(5, 5, 5),
        device="cpu",
    )

    assert torch.allclose(region, full[..., 1:5, 1:5, 1:5], atol=1.0e-5)


def test_lazy_sliding_window_matches_eager_with_x2_resize(tmp_path):
    cfg = _make_cfg()
    cfg.data.dataloader.patch_size = [2, 2, 2]
    cfg.data.data_transform.resize = [4, 4, 4]
    cfg.model.output_size = [4, 4, 4]
    cfg.inference.window.window_size = [4, 4, 4]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "bump"

    image_path = tmp_path / "lazy_resize_match.h5"
    volume = np.linspace(0.0, 1.0, num=4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4)
    write_hdf5(str(image_path), volume, dataset="main")

    eager = _run_eager_prediction(cfg, str(image_path))
    lazy = lazy_predict_volume(cfg, _identity_forward, str(image_path), device="cpu")

    assert lazy.shape == eager.shape
    assert torch.allclose(lazy, eager, atol=1.0e-5)


def test_aligned_u8_fixed_model_range_before_resize_in_train_eager_and_lazy_paths(tmp_path):
    """All consumers resize decoded values on the fixed [0, 1] model scale."""
    from connectomics.data.augmentation.build import build_train_transforms
    from connectomics.data.normalization import decode_aligned

    cfg = _make_cfg()
    cfg.data.image_transform.normalize = "aligned-u8"
    cfg.data.dataloader.patch_size = [2, 2, 2]
    cfg.data.data_transform.resize = [4, 4, 4]
    cfg.model.output_size = [4, 4, 4]
    cfg.inference.window.window_size = [4, 4, 4]
    cfg.inference.window.overlap = 0.5
    cfg.inference.window.blending = "bump"

    image_path = tmp_path / "aligned_codes.h5"
    codes = np.array([0, 255, 40, 200], dtype=np.uint8)[np.indices((4, 4, 4)).sum(0) % 4]
    write_hdf5(str(image_path), codes, dataset="main")

    # Independent model-scale reference: decode r, divide by the declared 32,
    # then use the same trilinear resize as the pipeline.
    decoded = torch.from_numpy(decode_aligned(codes) / 32.0)[None, None]
    expected = torch.nn.functional.interpolate(
        decoded, size=(8, 8, 8), mode="trilinear", align_corners=True
    )[0]

    eager = build_test_transforms(cfg, keys=["image"], mode="test")({"image": str(image_path)})
    eager_image = torch.as_tensor(eager["image"])
    assert eager_image.dtype == torch.float32
    assert eager_image.min() == 0.0
    assert eager_image.max() == 1.0
    assert torch.allclose(eager_image, expected, atol=1e-6)

    lazy = lazy_predict_volume(cfg, _identity_forward, str(image_path), device="cpu")
    assert lazy.dtype == torch.float32
    assert torch.allclose(lazy, expected.unsqueeze(0), atol=1.0e-6)
    assert torch.allclose(lazy, _run_eager_prediction(cfg, str(image_path)), atol=1.0e-6)

    cfg.data.augmentation = None
    cfg.data.label_transform = None
    cfg.data.dataloader.patch_size = [8, 8, 8]
    cfg.data.data_transform.resize = [8, 8, 8]
    train = build_train_transforms(cfg, keys=["image"])
    names = [type(t).__name__ for t in train.transforms]
    assert names.index("SmartNormalizeIntensityd") < names.index("Resized")
    assert names.count("SmartNormalizeIntensityd") == 1
    train_image = train({"image": str(image_path)})["image"]
    assert train_image.dtype == torch.float32
    assert torch.allclose(train_image, expected, atol=1.0e-6)


def test_aligned_u8_lazy_crop_keeps_fixed_scale_without_patch_extrema(tmp_path):
    """A crop without endpoint codes keeps the same values as the full volume."""
    from connectomics.data.normalization import decode_aligned

    image_path = tmp_path / "aligned_crop_codes.h5"
    codes = np.arange(256, dtype=np.uint8).reshape(4, 8, 8)
    write_hdf5(str(image_path), codes, dataset="main")

    with LazyVolumeAccessor(str(image_path), kind="image", normalize_mode="aligned-u8") as accessor:
        full = accessor.load_full()
        patch = accessor.read_patch(
            (1, 2, 2), (1, 3, 3), outer_pad_mode="constant", outer_pad_value=0.0
        )

    expected = decode_aligned(codes[1:2, 2:5, 2:5])[None] / 32.0
    assert patch.dtype == np.float32
    assert 0.0 < patch.min() < patch.max() < 1.0
    np.testing.assert_allclose(patch, expected, rtol=0.0, atol=1.0e-7)
    np.testing.assert_array_equal(patch, full[:, 1:2, 2:5, 2:5])


def _big_id_labels(dtype) -> np.ndarray:
    labels = np.zeros((2, 4, 4), dtype=dtype)
    labels[:, :, :2] = 16777216  # 2**24: float32 cannot tell it from 2**24 + 1
    labels[:, :, 2:] = 16777217
    labels[0, 0, 0] = 3
    return labels


@pytest.mark.parametrize("dtype", [np.uint32, np.int64, np.uint64])
def test_lazy_label_volume_keeps_instance_ids_above_float32_precision(tmp_path, dtype):
    labels = _big_id_labels(dtype)
    h5_path = tmp_path / "labels.h5"
    write_hdf5(str(h5_path), labels, dataset="main")
    zarr_path = tmp_path / "labels.zarr"
    zarr_array = zarr.open(str(zarr_path), mode="w", shape=labels.shape, dtype=labels.dtype)
    zarr_array[:] = labels

    expected_dtype = np.int64 if dtype is np.uint64 else dtype
    for path in (h5_path, zarr_path):
        loaded = load_lazy_volume(_make_cfg(), str(path), kind="label", mode="test")
        assert loaded.dtype == expected_dtype
        np.testing.assert_array_equal(loaded[0], labels.astype(np.int64))
        assert set(np.unique(loaded).tolist()) == {3, 16777216, 16777217}

    # Image reads of the same file stay float32.
    assert load_lazy_volume(_make_cfg(), str(h5_path), kind="image").dtype == np.float32


def test_lazy_label_ids_survive_transpose_nearest_resize_and_padding(tmp_path):
    labels = _big_id_labels(np.uint64)
    path = tmp_path / "labels.h5"
    write_hdf5(str(path), labels, dataset="main")

    cfg = _make_cfg()
    cfg.data.data_transform.val_transpose = [0, 2, 1]
    cfg.data.image_transform.resize = [1.0, 2.0, 2.0]
    loaded = load_lazy_volume(cfg, str(path), kind="label", mode="test")
    expected = np.transpose(labels, (0, 2, 1)).repeat(2, axis=1).repeat(2, axis=2)
    assert loaded.dtype == np.int64
    np.testing.assert_array_equal(loaded[0], expected.astype(np.int64))

    with LazyVolumeAccessor(str(path), kind="label", scale_factors=(1.0, 2.0, 2.0)) as accessor:
        patch = accessor.read_patch(
            (0, -1, 6), (2, 4, 4), outer_pad_mode="constant", outer_pad_value=0.0
        )
    assert patch.dtype == np.int64
    assert patch.shape == (1, 2, 4, 4)
    np.testing.assert_array_equal(patch[0, :, 0], 0)
    np.testing.assert_array_equal(patch[0, :, 1:, :2], 16777217)
    np.testing.assert_array_equal(patch[0, :, :, 2:], 0)


def test_lazy_label_uint64_id_beyond_int64_raises(tmp_path):
    labels = np.zeros((2, 4, 4), dtype=np.uint64)
    labels[0, 0, 0] = np.uint64(2**63)
    path = tmp_path / "labels.h5"
    write_hdf5(str(path), labels, dataset="main")
    with pytest.raises(ValueError, match="int64"):
        load_lazy_volume(_make_cfg(), str(path), kind="label", mode="test")


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.uint64])
def test_maybe_load_lazy_labels_returns_integer_tensor(tmp_path, dtype):
    from types import SimpleNamespace

    from connectomics.runtime.test_stages import _maybe_load_lazy_labels

    labels = _big_id_labels(dtype) if dtype is not np.uint16 else np.full((2, 4, 4), 65535, dtype)
    path = tmp_path / "labels.h5"
    write_hdf5(str(path), labels, dataset="main")

    tensor = _maybe_load_lazy_labels(SimpleNamespace(cfg=_make_cfg()), str(path), mode="test")
    assert not tensor.is_floating_point()
    assert tuple(tensor.shape) == (1, 1, 2, 4, 4)
    np.testing.assert_array_equal(tensor.numpy()[0, 0], labels.astype(np.int64))


def _three_windows(monkeypatch, read, close=lambda kind: None):
    from connectomics.inference import lazy

    class Accessor:
        padded_spatial_shape = (2, 2, 6)

        def __init__(self, kind):
            self.kind = kind

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            close(self.kind)

        def read_patch(self, location, size, **kwargs):
            return read(self.kind, location[2] // 2, size)

    monkeypatch.setattr(lazy, "_build_accessor", lambda *args, kind, **kwargs: Accessor(kind))
    cfg = _make_cfg()
    cfg.inference.window.window_size = [2, 2, 2]
    cfg.inference.window.blending = "constant"
    cfg.inference.window.overlap = 0.0
    cfg.inference.window.sw_batch_size = 1
    return cfg


def test_prefetch_overlaps_exactly_one_batch_and_serializes_access(monkeypatch):
    import threading

    entered, overlapping, released, third = (threading.Event() for _ in range(4))
    threads = []

    def read(kind, index, size):
        threads.append(threading.get_ident())
        if cfg.inference.window.prefetch:
            if index == 1 and kind == "image":
                assert entered.wait(5)
                assert not released.is_set()
                overlapping.set()
            if index == 2:
                third.set()
                assert released.is_set()
        return np.full((1, *size), index + 1, dtype=np.float32)

    def forward(x):
        assert torch.is_inference_mode_enabled()
        if not entered.is_set():
            entered.set()
            assert overlapping.wait(5)
            assert not third.wait(0.1)
            released.set()
        return x.square()

    cfg = _three_windows(monkeypatch, read)
    prefetched = lazy_predict_volume(cfg, forward, "input", mask_path="mask")
    assert third.is_set() and len(threads) == 6
    assert len(set(threads)) == 1 and threading.get_ident() not in threads
    threads.clear()
    cfg.inference.window.prefetch = False
    serial = lazy_predict_volume(cfg, forward, "input", mask_path="mask")
    assert threads == [threading.get_ident()] * 6
    assert torch.equal(prefetched, serial)


@pytest.mark.parametrize("failure", ["worker", "forward"])
def test_prefetch_shutdown_before_close(monkeypatch, failure):
    import threading

    from connectomics.inference import lazy

    order = []
    started = threading.Event()

    class Executor(lazy.ThreadPoolExecutor):
        def shutdown(self, wait=True, **kwargs):
            assert wait
            super().shutdown(wait=wait, **kwargs)
            order.append("shutdown")

    def read(kind, index, size):
        if index == 1:
            started.set()
            if failure == "worker":
                raise RuntimeError("worker")
        return np.ones((1, *size), dtype=np.float32)

    def forward(x):
        assert started.wait(5)
        if failure == "forward":
            raise RuntimeError("forward")
        return x

    monkeypatch.setattr(lazy, "ThreadPoolExecutor", Executor)
    cfg = _three_windows(monkeypatch, read, order.append)
    with pytest.raises(RuntimeError, match=failure):
        lazy_predict_volume(cfg, forward, "input", mask_path="mask")
    assert order == ["shutdown", "mask", "image"]


def test_cuda_transfer_contract(monkeypatch):
    from unittest.mock import Mock

    from connectomics.inference.lazy import _transfer_batch

    device = torch.device("cuda")
    tensor = Mock()
    monkeypatch.setattr(torch, "from_numpy", lambda _: tensor)
    _transfer_batch(np.ones(1), device)
    tensor.pin_memory.assert_called_once_with()
    tensor.pin_memory.return_value.to.assert_called_once_with(
        device=device, dtype=torch.float32, non_blocking=True
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_pinned_batch_transfer():
    from connectomics.inference.lazy import _transfer_batch

    data = np.arange(10, dtype=np.float32)
    tensor = _transfer_batch(data, torch.device("cuda"))
    assert tensor.is_cuda
    np.testing.assert_array_equal(tensor.cpu().numpy(), data)


@pytest.mark.parametrize("binding", ["module", "bound", "prunable"])
def test_lazy_channels_last_and_real_bfloat16(monkeypatch, binding):
    from connectomics.inference.channel_pruning import PrunableModelForward

    cfg = _three_windows(monkeypatch, lambda kind, i, size: np.full((2, *size), i + 1, np.float32))
    model = torch.nn.Conv3d(2, 3, 3, padding=1)
    reference = lazy_predict_volume(cfg, model, "input")
    seen = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = model

        def forward(self, x):
            assert torch.is_inference_mode_enabled()
            assert x.is_contiguous(memory_format=torch.channels_last_3d)
            assert self.conv.weight.is_contiguous(memory_format=torch.channels_last_3d)
            output = self.conv(x)
            seen.append(output.dtype)
            return {"output": output}

    wrapper = Model()
    fn = {
        "module": wrapper,
        "bound": wrapper.forward,
        "prunable": PrunableModelForward(wrapper, True),
    }[binding]
    cfg.model.channels_last_3d = True
    cfg.inference.window.autocast_dtype = "bf16"
    cfg.inference.model.output_dtype = "float16"
    actual = lazy_predict_volume(cfg, fn, "input")
    assert seen == [torch.bfloat16] * 3
    assert actual.numpy().dtype == np.float32
    torch.testing.assert_close(actual, reference, atol=0.025, rtol=0.025)
    cfg.inference.window.autocast_dtype = "fp8"
    with pytest.raises(ValueError, match="autocast_dtype"):
        lazy_predict_volume(cfg, fn, "input")
