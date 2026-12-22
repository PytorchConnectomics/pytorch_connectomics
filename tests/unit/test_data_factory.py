from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectomics.config import Config
from connectomics.config.pipeline.config_io import resolve_data_paths
from connectomics.data.augmentation.build import (
    build_test_transforms,
    build_train_transforms,
    build_val_transforms,
)
from connectomics.data.augmentation.spatial import ResizeByFactord
from connectomics.data.processing.transforms import SegErosionInstanced
from connectomics.training.lightning.data_factory import create_datamodule
from connectomics.utils.transforms import Compose, CopyItemsd, Resized


def test_load_image_keeps_tile_channels_and_metadata(tmp_path):
    from imageio.v3 import imwrite

    from connectomics.data.io.transforms import LoadImaged

    labels = np.arange(24, dtype=np.uint16).reshape(4, 6) * 513
    rgb = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    paths = {"image": tmp_path / "image.png", "label": tmp_path / "label.png"}
    imwrite(paths["image"], rgb)
    imwrite(paths["label"], labels)
    result = LoadImaged(keys=("image", "label"))(paths)
    np.testing.assert_array_equal(result["image"], rgb.transpose(2, 0, 1))
    np.testing.assert_array_equal(result["label"], labels[None])
    assert result["image_meta_dict"]["spatial_shape"] == labels.shape
    assert result["label_meta_dict"]["filename_or_obj"] == str(paths["label"])


def test_create_datamodule_tune_requires_val_image(monkeypatch):
    dummy_transforms = SimpleNamespace(transforms=[])

    monkeypatch.setattr(
        "connectomics.training.lightning.data_factory.build_train_transforms",
        lambda cfg: dummy_transforms,
    )
    monkeypatch.setattr(
        "connectomics.training.lightning.data_factory.build_val_transforms",
        lambda cfg: dummy_transforms,
    )
    monkeypatch.setattr(
        "connectomics.training.lightning.data_factory.build_test_transforms",
        lambda cfg, mode="tune": dummy_transforms,
    )

    cfg = Config()
    cfg.data.test.image = "dummy_test_image.h5"

    with pytest.raises(ValueError, match="Tune mode requires data.val.image to be set"):
        create_datamodule(cfg, mode="tune")


def test_build_val_transforms_uses_data_transform_resize_with_expected_modes():
    cfg = Config()
    cfg.data.data_transform.resize = [64, 256, 256]

    transforms = build_val_transforms(cfg, keys=["image", "label", "mask"], skip_loading=True)
    resize_transforms = [t for t in transforms.transforms if isinstance(t, Resized)]

    assert len(resize_transforms) == 2
    assert resize_transforms[0].keys == ("image",)
    assert resize_transforms[0].mode == ("bilinear",)
    assert resize_transforms[1].keys == ("label", "mask")
    assert resize_transforms[1].mode == ("nearest", "nearest")


def _cfg_with_gt_seg_label_transform() -> Config:
    cfg = Config()
    cfg.data.image_transform.normalize = "none"
    cfg.data.label_transform.erosion = 2
    cfg.data.label_transform.emit_gt_seg = True
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["1-0-0", "0-1-0", "0-0-1"],
                "affinity_mode": "banis",
            },
        }
    ]
    return cfg


def test_emit_gt_seg_inserts_copy_after_erosion_train_and_val():
    cfg = _cfg_with_gt_seg_label_transform()

    for build_fn in (build_train_transforms, build_val_transforms):
        transforms = build_fn(cfg, keys=["image", "label"], skip_loading=True).transforms
        erosion_idx = next(
            i for i, t in enumerate(transforms) if isinstance(t, SegErosionInstanced)
        )
        copy_idx = next(i for i, t in enumerate(transforms) if isinstance(t, CopyItemsd))

        assert copy_idx == erosion_idx + 1
        assert transforms[copy_idx].keys == ("label",)
        assert transforms[copy_idx].names == ("gt_seg",)


def test_emit_gt_seg_runtime_end_to_end_train_transform():
    cfg = _cfg_with_gt_seg_label_transform()
    transforms = build_train_transforms(cfg, keys=["image", "label"], skip_loading=True)

    label = np.zeros((1, 6, 8, 8), dtype=np.uint64)
    label[:, 1:5, 2:6, 2:6] = 7
    label[:, 2:4, 3:5, 3:5] = 9
    expected = SegErosionInstanced(keys=["label"], tsz_h=2)({"label": label.copy()})["label"]

    out = transforms({"image": np.zeros_like(label, dtype=np.float32), "label": label})

    assert "gt_seg" in out
    np.testing.assert_array_equal(np.asarray(out["gt_seg"]), expected)
    assert np.asarray(out["gt_seg"]).shape == label.shape
    assert isinstance(out["label"], torch.Tensor)
    assert tuple(out["label"].shape) == (3, 6, 8, 8)


def test_erosion_pre_augment_emits_per_axis_eroded_label():
    from connectomics.data.processing.segment import seg_erosion_instance

    cfg = _cfg_with_gt_seg_label_transform()
    cfg.data.label_transform.erosion = 0
    cfg.data.label_transform.erosion_pre_augment = [2, 2, 0]
    transforms = build_train_transforms(cfg, keys=["image", "label"], skip_loading=True)

    label = np.zeros((1, 12, 12, 7), dtype=np.uint64)
    label[:, 1:7, 1:9, 1:6] = 7
    label[:, 7:11, 3:11, 2:7] = 9
    expected = seg_erosion_instance(label[0].copy(), (2, 2, 0))
    assert not np.array_equal(expected, seg_erosion_instance(label[0].copy(), 2))

    out = transforms({"image": np.zeros_like(label, dtype=np.float32), "label": label})

    np.testing.assert_array_equal(np.asarray(out["gt_seg"])[0], expected)


def test_patch_size_pad_reflects_image_and_zeros_mask_including_deep_pad():
    from connectomics.data.augmentation.build import _PatchSizePadd

    # Thin axis (size 2) padded to 8 forces pad width (3, 3) > axis size (2),
    # exercising the repeated-reflect numpy fallback while keeping mask zero-padded.
    pad = _PatchSizePadd(keys=["image", "label", "mask"], patch_size=(8, 4, 4), pad_mode="reflect")
    image = np.arange(1 * 2 * 4 * 4, dtype=np.float32).reshape(1, 2, 4, 4)
    label = np.arange(1 * 2 * 4 * 4, dtype=np.int64).reshape(1, 2, 4, 4) + 1
    mask = np.ones((1, 2, 4, 4), dtype=np.float32)

    out = pad({"image": image, "label": label, "mask": mask})

    assert out["image"].shape == (1, 8, 4, 4)
    assert out["label"].shape == (1, 8, 4, 4)
    assert out["mask"].shape == (1, 8, 4, 4)
    np.testing.assert_array_equal(
        out["image"], np.pad(image, [(0, 0), (3, 3), (0, 0), (0, 0)], mode="reflect")
    )
    np.testing.assert_array_equal(
        out["label"], np.pad(label, [(0, 0), (3, 3), (0, 0), (0, 0)], mode="reflect")
    )
    np.testing.assert_array_equal(out["mask"][:, :3], 0.0)
    np.testing.assert_array_equal(out["mask"][:, 3:5], 1.0)
    np.testing.assert_array_equal(out["mask"][:, 5:], 0.0)


def test_native_backend_rejects_erosion_pre_augment():
    from connectomics.data.augmentation.native_adapter import validate_native_backend_config

    cfg = Config()
    cfg.data.dataloader.patch_size = [16, 16, 16]
    cfg.data.label_transform.erosion_pre_augment = [1, 1, 0]
    with pytest.raises(ValueError, match="erosion_pre_augment"):
        validate_native_backend_config(cfg, loader_kind="preloaded")


def test_build_test_transforms_derives_scale_factors_from_patch_resize():
    cfg = Config()
    cfg.data.dataloader.patch_size = [32, 128, 128]
    cfg.data.data_transform.resize = [64, 256, 256]
    cfg.data.test.image = "dummy_test_image.h5"
    cfg.data.test.label = "dummy_test_label.h5"
    cfg.data.test.mask = "dummy_test_mask.h5"

    transforms = build_test_transforms(cfg, keys=["image", "label", "mask"], mode="test")
    resize_transforms = [t for t in transforms.transforms if isinstance(t, ResizeByFactord)]

    assert len(resize_transforms) == 2
    assert resize_transforms[0].keys == ("image",)
    assert resize_transforms[0].mode == "bilinear"
    assert resize_transforms[0].scale_factors == [2.0, 2.0, 2.0]
    assert resize_transforms[1].keys == ("label", "mask")
    assert resize_transforms[1].mode == "nearest"
    assert resize_transforms[1].scale_factors == [2.0, 2.0, 2.0]


def test_create_datamodule_test_lazy_profile_keeps_paths_unloaded(tmp_path):
    image_path = tmp_path / "lazy_input.h5"
    image_path.touch()

    cfg = Config()
    cfg.data.dataloader.use_lazy_zarr = True
    cfg.data.dataloader.use_lazy_h5 = True
    cfg.data.test.image = str(image_path)
    cfg.system.num_workers = 0
    cfg.data.dataloader.batch_size = 1

    datamodule = create_datamodule(cfg, mode="test")
    batch = next(iter(datamodule.test_dataloader()))

    assert batch["image"] == [str(image_path)]


def test_resolve_data_paths_resolves_test_json(tmp_path):
    cfg = Config()
    cfg.data.test.path = str(tmp_path)
    cfg.data.test.json = "tiles.json"

    resolve_data_paths(cfg)

    assert cfg.data.test.json == str(tmp_path / "tiles.json")


def test_create_datamodule_test_tile_uses_json_as_lazy_image(tmp_path):
    metadata_path = tmp_path / "im_align_10nm.json"

    cfg = Config()
    cfg.data.test.dataset_type = "tile"
    cfg.data.test.json = str(metadata_path)
    cfg.data.test.name = "im_align_10nm"
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.system.num_workers = 0
    cfg.data.dataloader.batch_size = 1

    datamodule = create_datamodule(cfg, mode="test")
    batch = next(iter(datamodule.test_dataloader()))

    assert batch["image"] == [str(metadata_path)]
    assert datamodule.distributed_chunked_raw_sharding is True


@pytest.mark.parametrize(
    "strategy,enabled", [("chunked", True), ("chunked", False), ("whole_volume", True)]
)
def test_create_datamodule_chunked_raw_replicates_single_test_volume_without_window_sharding(
    tmp_path, strategy, enabled
):
    """Either switch runs chunked raw inference, which shards chunks by rank and then
    waits at a barrier: every rank needs the volume, or rank 0 waits forever."""
    image_path = tmp_path / "lazy_input.h5"
    image_path.touch()

    cfg = Config()
    cfg.inference.execution.strategy = strategy
    cfg.inference.chunking.enabled = enabled
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.data.dataloader.use_lazy_zarr = True
    cfg.data.dataloader.use_lazy_h5 = True
    cfg.inference.window.distributed_sharding = False
    cfg.data.test.image = str(image_path)
    cfg.system.num_workers = 0
    cfg.data.dataloader.batch_size = 1

    datamodule = create_datamodule(cfg, mode="test")

    assert datamodule.distributed_chunked_raw_sharding is True
    assert datamodule.distributed_window_sharding is False


def test_build_val_transforms_auto_includes_label_aux_keys():
    cfg = Config()
    cfg.data.train.label_aux = "train_aux.h5"

    transforms = build_val_transforms(cfg, skip_loading=True)

    assert "label_aux" in transforms.transforms[-1].keys

    cfg = Config()
    cfg.data.val.label_aux = "val_aux.h5"

    transforms = build_val_transforms(cfg, skip_loading=True)

    assert "label_aux" in transforms.transforms[-1].keys


def test_create_datamodule_auto_populates_val_label_aux(monkeypatch, tmp_path):
    train_image = tmp_path / "train_image.h5"
    train_label = tmp_path / "train_label.h5"
    val_image = tmp_path / "val_image.h5"
    val_label = tmp_path / "val_label.h5"
    for path in (train_image, train_label, val_image, val_label):
        path.touch()

    cfg = Config()
    cfg.system.num_workers = 0
    cfg.data.dataloader.batch_size = 1
    cfg.data.dataloader.persistent_workers = False
    cfg.data.dataloader.use_preloaded_cache_train = False
    cfg.data.dataloader.use_preloaded_cache_val = False
    cfg.data.dataloader.use_lazy_zarr = False
    cfg.data.train.image = str(train_image)
    cfg.data.train.label = str(train_label)
    cfg.data.val.image = str(val_image)
    cfg.data.val.label = str(val_label)
    cfg.optimization.n_steps_per_epoch = 1

    captured = []

    def fake_precompute(cfg_obj, split_cfg, label_paths, *, split_name):
        return [str(tmp_path / f"{split_name}_aux.h5")]

    def fake_create_data_dicts(
        image_paths, label_paths=None, label_aux_paths=None, mask_paths=None
    ):
        captured.append((image_paths, label_paths, label_aux_paths, mask_paths))
        sample = {"image": image_paths[0]}
        if label_paths is not None:
            sample["label"] = label_paths[0]
        if label_aux_paths is not None:
            sample["label_aux"] = label_aux_paths[0]
        if mask_paths is not None:
            sample["mask"] = mask_paths[0]
        return [sample]

    monkeypatch.setattr(
        "connectomics.training.lightning.aux_precompute._maybe_precompute_label_aux",
        fake_precompute,
    )
    monkeypatch.setattr(
        "connectomics.training.lightning.split_wiring.create_data_dicts_from_paths",
        fake_create_data_dicts,
    )
    monkeypatch.setattr(
        "connectomics.training.lightning.data_factory.build_train_transforms",
        lambda cfg: Compose([]),
    )
    monkeypatch.setattr(
        "connectomics.training.lightning.data_factory.build_val_transforms",
        lambda cfg: Compose([]),
    )

    create_datamodule(cfg, mode="train")

    assert cfg.data.train.label_aux == str(tmp_path / "train_aux.h5")
    assert cfg.data.val.label_aux == str(tmp_path / "val_aux.h5")
    assert captured[0][2] == [str(tmp_path / "train_aux.h5")]
    assert captured[1][2] == [str(tmp_path / "val_aux.h5")]


def test_val_resize_also_resizes_label_aux():
    cfg = Config()
    cfg.data.data_transform.resize = [8, 16, 16]

    transforms = build_val_transforms(cfg, keys=["image", "label", "label_aux"], skip_loading=True)

    resized_keys = [
        key
        for transform in transforms.transforms
        if type(transform).__name__ == "Resized"
        for key in transform.keys
    ]
    assert sorted(resized_keys) == ["image", "label", "label_aux"]
