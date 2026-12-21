"""Raw-axis annotations must constrain every key before augmentation and transpose."""

from pathlib import Path

import h5py
import numpy as np
import pytest
import zarr

from connectomics.config import Config, load_config, resolve_default_profiles
from connectomics.data.datasets.dataset_volume_h5_lazy import LazyH5VolumeDataset
from connectomics.data.datasets.dataset_volume_zarr_lazy import LazyZarrVolumeDataset
from connectomics.runtime.preflight import _validate_volume_crop
from connectomics.training.lightning import data_builders

CROP = [3, 23, 5, 21, 7, 18]
XYZ: np.ndarray = np.arange(27 * 24 * 19, dtype=np.int32).reshape(27, 24, 19)


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "paired.zarr"
    group = zarr.open_group(str(root), mode="w", zarr_format=2)
    for delta, name in enumerate(("image", "label", "label_aux", "mask")):
        values = XYZ + delta
        if name == "image":
            values = values[..., None]
        group.create_array(name, data=values)
    return {key: str(root / key) for key in group.keys()}


@pytest.mark.parametrize("axes,stride", [(None, (2, 1, 3)), ((2, 0, 1), (1, 1, 1))])
def test_all_keys_follow_raw_box_at_both_ends_and_random_starts(store, axes, stride):
    ds = LazyZarrVolumeDataset(
        [store["image"]],
        [store["label"]],
        [store["label_aux"]],
        [store["mask"]],
        volume_crop=CROP,
        patch_size=(4, 5, 4),
        read_stride=stride,
        transpose_axes=axes,
    )
    field = XYZ[3:23, 5:21, 7:18]
    if axes:
        field = field.transpose(axes)
    assert ds.volume_sizes == [field.shape]
    last = tuple(n - s for n, s in zip(field.shape, ds.read_extent))
    rng = np.random.default_rng(44)
    positions = [(0, 0, 0), last, ds._get_center_crop_position(0)]
    positions.extend(ds._get_random_crop_position(0, rng) for _ in range(12))
    for pos in positions:
        assert all(0 <= p <= end for p, end in zip(pos, last))
        expected = field[tuple(slice(p, p + n, d) for p, n, d in zip(pos, ds.read_extent, stride))]
        sample = ds._crop_volumes(0, pos)
        for delta, key in enumerate(("image", "label", "label_aux", "mask")):
            np.testing.assert_array_equal(sample[key], expected[None] + delta)


def test_too_large_too_small_and_split_conflicts(store):
    def make(**kwargs):
        return LazyZarrVolumeDataset([store["image"]], patch_size=(6, 5, 5), **kwargs)

    ds = make(volume_crop=CROP)
    for pos in ((-1, 0, 0), (15, 0, 0)):
        with pytest.raises(ValueError, match="exceeds volume_crop"):
            ds._crop_volumes(0, pos)
    with pytest.raises(ValueError, match="exceeds volume extent"):
        make(volume_crop=[0, 99, 1, 20, 0, 18])
    with pytest.raises(ValueError, match="read extent"):
        make(volume_crop=CROP, read_stride=(1, 1, 3))
    with pytest.raises(ValueError, match="split_slices"):
        make(volume_crop=CROP, split_slices=(slice(None),) * 3)
    with pytest.raises(ValueError, match="expected 3"):
        make(volume_crop=CROP[:4])


def test_h5_crop_and_exact_fit(tmp_path):
    path = str(tmp_path / "image.h5")
    with h5py.File(path, "w") as f:
        f.create_dataset("image", data=XYZ)
    ds = LazyH5VolumeDataset([path], volume_crop=CROP, patch_size=(20, 16, 11))
    pos = ds._get_random_crop_position(0)
    assert pos == (0, 0, 0)
    np.testing.assert_array_equal(ds._crop_volumes(0, pos)["image"][0], XYZ[3:23, 5:21, 7:18])


def test_transposed_crop_preflight_uses_stored_axes_and_context():
    cfg = Config()
    cfg.data.dataloader.patch_size = [10, 19, 15]
    cfg.data.dataloader.target_context = [1, 0, 0, 0, 1, 1]
    cfg.data.data_transform.train_transpose = [2, 0, 1]
    cfg.data.train.crop = CROP.copy()
    _validate_volume_crop(cfg)
    cfg.data.train.crop[-1] -= 1
    with pytest.raises(ValueError, match="axis 2"):
        _validate_volume_crop(cfg)


def test_lazy_training_crop_never_restricts_validation(store, monkeypatch):
    cfg = Config()
    cfg.data.train.crop = CROP
    cfg.data.dataloader.patch_size = [10, 10, 10]
    cfg.data.dataloader.target_context = [0, 0, 0, 1, 1, 1]
    cfg.optimization.val_steps_per_epoch = 2
    for key in ("build_train_transforms", "build_val_transforms"):
        monkeypatch.setattr(data_builders, key, lambda *args, **kwargs: None)
    dm = data_builders._build_lazy_datamodule(
        cfg,
        [store, store],
        [store],
        iter_num=4,
        use_lazy_h5=False,
        lazy_extra={},
        batch_size=1,
        num_workers=0,
        persistent_workers_cfg=False,
    )
    train = dm.train_dataloader().dataset
    assert train.volume_sizes == [(20, 16, 11)] * 2
    assert train.read_extent == (11, 11, 11)
    assert dm.val_dataloader().dataset.volume_sizes == [XYZ.shape]


def test_nisb_cropped_recipe_is_training_only():
    root = Path(__file__).resolve().parents[2] / "tutorials/neuron_nisb"
    cfg = resolve_default_profiles(load_config(root / "base_banis+_cropped.yaml"), mode="train")
    assert cfg.data.dataloader.use_lazy_zarr
    assert not cfg.data.data_transform.train_transpose
    assert list(cfg.data.train.crop) == [32, 2968, 32, 2968, 15, 1336]
    assert cfg.data.val.crop is None and cfg.data.test.crop is None
    original = resolve_default_profiles(load_config(root / "base_banis+.yaml"), mode="train")
    assert original.data.train.crop is None
    assert cfg.data.train.image == original.data.train.image
    assert cfg.data.train.label == original.data.train.label
    assert cfg.data.dataloader == original.data.dataloader
