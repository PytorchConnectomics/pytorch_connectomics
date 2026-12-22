"""Anisotropy-aware augmentation, aligned-u8 intensity jitter, and lazy-zarr Z stride."""

from __future__ import annotations

import random

import numpy as np
import pytest

from connectomics.data.augmentation.intensity import RandAlignedIntensityd
from connectomics.data.augmentation.spatial import RandAxisPermuted, RandRotate90Alld


def _z_profile_volume(n: int = 8) -> np.ndarray:
    """[1, n, n, n] volume: Z index plus a small, asymmetric in-plane pattern."""
    z = np.arange(n, dtype=np.float32)[:, None, None] * 100.0
    yx: np.ndarray = np.arange(n * n, dtype=np.float32).reshape(1, n, n)
    return (z + yx)[None]


def _z_means(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr)[0].mean(axis=(1, 2))


@pytest.mark.parametrize("include_identity", [True, False])
def test_axis_permute_yx_only_keeps_z(include_identity):
    vol = _z_profile_volume()
    t = RandAxisPermuted(keys=["image"], prob=1.0, include_identity=include_identity, axes=[1, 2])
    t.set_random_state(0)
    changed = 0
    for _ in range(40):
        out = t({"image": vol})["image"]
        np.testing.assert_array_equal(_z_means(out), _z_means(vol))
        changed += int(not np.array_equal(out, vol))
    assert changed > 0
    if not include_identity:
        assert changed == 40


def test_rotate90_yx_only_keeps_z():
    vol = _z_profile_volume()
    t = RandRotate90Alld(keys=["image"], prob=1.0, include_identity=False, axes=[1, 2])
    t.set_random_state(1)
    for _ in range(40):
        out = t({"image": vol})["image"]
        np.testing.assert_array_equal(_z_means(out), _z_means(vol))
        assert not np.array_equal(out, vol)


def test_default_axes_mixes_z_and_keeps_rng_stream():
    """axes=None must behave (and consume RNG) exactly as before the change."""
    vol = _z_profile_volume()
    t = RandAxisPermuted(keys=["image"], prob=1.0)
    t.set_random_state(3)
    ref = np.random.RandomState(3)
    mixed = False
    for _ in range(20):
        ref.rand()  # randomize()
        perm = ref.permutation(3)
        out = t({"image": vol})["image"]
        np.testing.assert_array_equal(out, np.transpose(vol, [0, *(perm + 1)]))
        mixed |= not np.array_equal(_z_means(out), _z_means(vol))
    assert mixed

    r = RandRotate90Alld(keys=["image"], prob=1.0)
    r.set_random_state(4)
    ref = np.random.RandomState(4)
    for _ in range(10):
        ref.rand()
        ks = [int(ref.randint(0, 4)) for _ in range(3)]
        expect = vol
        for k, axes in zip(ks, [(-1, -2), (-1, -3), (-2, -3)]):
            expect = np.rot90(expect, k, axes)
        np.testing.assert_array_equal(r({"image": vol})["image"], expect)


def test_axes_validation():
    with pytest.raises(ValueError):
        RandAxisPermuted(keys=["image"], axes=[1])
    with pytest.raises(ValueError):
        RandRotate90Alld(keys=["image"], axes=[0, 3])
    assert RandAxisPermuted(keys=["image"], axes=[2, 1, 0]).axes is None


def test_cpu_yx_affine_keeps_planes():
    """rotate_range [pi,0,0] + shear [0,0,0,s,0,s] never mixes Z."""
    from connectomics.data.augmentation._fast_transforms import RandAffined

    n = 16
    vol = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None], (n, n, n))[None].copy()
    yx = RandAffined(
        keys=["image"],
        prob=1.0,
        rotate_range=(np.pi, 0, 0),
        scale_range=(0, 0.2, 0.2),
        shear_range=(0, 0, 0, 0.5, 0, 0.5),
        mode="bilinear",
        padding_mode="reflection",
    )
    old = RandAffined(
        keys=["image"],
        prob=1.0,
        rotate_range=(0, 0, 0),
        scale_range=(0, 0, 0),
        shear_range=(0.5, 0.5, 0.5),
        mode="bilinear",
        padding_mode="reflection",
    )
    yx.set_random_state(0)
    old.set_random_state(0)
    for _ in range(5):
        out = np.asarray(yx({"image": vol})["image"])[0]
        assert out.std(axis=(1, 2)).max() < 1e-3  # every Z plane stays constant
    out = np.asarray(old({"image": vol})["image"])[0]
    assert out.std(axis=(1, 2)).max() > 0.1  # the 3-value shear tilts Z


def test_aligned_intensity_units_and_clip():
    x = np.full((1, 16, 16, 16), 1.0 / 32.0, dtype=np.float32)  # tissue median, r = 1
    t = RandAlignedIntensityd(
        keys=["image"],
        mul_add_prob=1.0,
        mul_range=(1.1, 1.1),
        add_range_r=(0.1, 0.1),
        noise_prob=0.0,
    )
    out = t({"image": x})["image"]
    np.testing.assert_allclose(out, (1.1 * 1.0 + 0.1) / 32.0, rtol=1e-6)

    noisy = RandAlignedIntensityd(
        keys=["image"], mul_add_prob=0.0, noise_prob=1.0, noise_std_r_max=0.25
    )
    noisy.set_random_state(0)
    sds = [float(np.std(noisy({"image": x})["image"])) * 32.0 for _ in range(20)]
    assert 0.0 < max(sds) <= 0.25 * 1.05
    edge = np.zeros_like(x)
    assert noisy({"image": edge})["image"].min() >= 0.0


def test_aligned_intensity_gamma_blur_shot():
    r = np.full((1, 16, 16, 16), 4.0, dtype=np.float32)  # r = 4
    x = r / 32.0
    g = RandAlignedIntensityd(
        keys=["image"], mul_add_prob=0.0, noise_prob=0.0, gamma_prob=1.0, gamma_range=(0.5, 0.5)
    )
    np.testing.assert_allclose(g({"image": x})["image"], 2.0 / 32.0, rtol=1e-5)  # 4 ** 0.5

    spike = np.zeros((1, 17, 17, 17), dtype=np.float32)
    spike[0, 8, 8, 8] = 0.5
    b = RandAlignedIntensityd(
        keys=["image"],
        mul_add_prob=0.0,
        noise_prob=0.0,
        blur_prob=1.0,
        blur_sigma_max_zyx=(0.0, 2.0, 2.0),
    )
    b.set_random_state(1)
    out = b({"image": spike})["image"]
    assert out[0, 8, 8, 8] < 0.5 and out[0, 7].max() == 0 and out[0, 9].max() == 0  # YX only
    np.testing.assert_allclose(out.sum(), 0.5, rtol=1e-3)

    for model, ratio in (("shot", 2.0), ("gaussian", 1.0)):
        n = RandAlignedIntensityd(
            keys=["image"], mul_add_prob=0.0, noise_prob=1.0, noise_std_r_max=0.2, noise_model=model
        )
        lo = np.full((1, 32, 32, 32), 1.0 / 32, np.float32)
        hi = np.full((1, 32, 32, 32), 4.0 / 32, np.float32)
        n.set_random_state(5)
        s_lo = np.std(n({"image": lo})["image"])
        n.set_random_state(5)
        s_hi = np.std(n({"image": hi})["image"])
        np.testing.assert_allclose(s_hi / s_lo, ratio, rtol=0.05)
    with pytest.raises(ValueError):
        RandAlignedIntensityd(keys=["image"], noise_model="poisson")


def _write_zarr(root, name, arr):
    import zarr

    g = zarr.open_group(str(root / f"{name}.zarr"), mode="w", zarr_format=2)
    g.create_dataset("img", shape=arr.shape, dtype=arr.dtype, chunks=(8, 8, 8))[:] = arr
    g.create_dataset("seg", shape=arr.shape, dtype="uint64", chunks=(8, 8, 8))[:] = (
        arr.astype(np.uint64) + 1
    )
    return str(root / f"{name}.zarr" / "img"), str(root / f"{name}.zarr" / "seg")


def test_lazy_zarr_read_stride(tmp_path):
    from connectomics.data.datasets.dataset_volume_zarr_lazy import LazyZarrVolumeDataset

    n = 40
    vol = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None], (n, 16, 16)).copy()
    img, seg = _write_zarr(tmp_path, "v", vol)
    ds = LazyZarrVolumeDataset(
        [img], [seg], patch_size=(8, 8, 8), iter_num=200, mode="train", read_stride=(4, 1, 1)
    )
    assert ds.read_extent == (29, 8, 8)
    random.seed(0)
    phases = set()
    for _ in range(200):
        s = ds._crop_volumes(0, ds._get_random_crop_position(0))
        z = s["image"][0, :, 0, 0].astype(int)
        assert s["image"].shape == (1, 8, 8, 8) and s["label"].shape == (1, 8, 8, 8)
        np.testing.assert_array_equal(np.diff(z), 4)
        np.testing.assert_array_equal(s["label"][0, :, 0, 0].astype(int), z + 1)
        assert z[-1] < n
        phases.add(int(z[0]) % 4)
    assert phases == {0, 1, 2, 3}
    centre = ds._crop_volumes(0, ds._get_center_crop_position(0))["image"][0, :, 0, 0]
    np.testing.assert_array_equal(np.diff(centre.astype(int)), 4)


def test_lazy_zarr_default_stride_unchanged(tmp_path):
    from connectomics.data.datasets.dataset_volume_zarr_lazy import LazyZarrVolumeDataset

    vol = np.arange(20 * 16 * 16, dtype=np.uint16).reshape(20, 16, 16)
    img, seg = _write_zarr(tmp_path, "d", vol.astype(np.uint8))
    ds = LazyZarrVolumeDataset([img], [seg], patch_size=(8, 8, 8), iter_num=4, mode="train")
    s = ds._crop_volumes(0, (3, 2, 1))
    np.testing.assert_array_equal(s["image"][0], vol.astype(np.uint8)[3:11, 2:10, 1:9])
    with pytest.raises(ValueError):
        LazyZarrVolumeDataset([img], [seg], patch_size=(8, 8, 8), iter_num=4, read_stride=(0, 1, 1))
