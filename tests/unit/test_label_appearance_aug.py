"""Label-conditioned microscopy appearance augmentation (RandLabelAppearanced, data.augmentation.label_appearance)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from connectomics.data.augmentation.intensity import (
    RandLabelAppearanced,
    _gaussian_nm,
    _label_boundary_distance,
)

SPACING = (36.0, 18.0, 18.0)
OFF = {
    "interior_prob": 0.0,
    "rim_prob": 0.0,
    "puncta_prob": 0.0,
    "haze_prob": 0.0,
    "zblur_prob": 0.0,
    "znoise_prob": 0.0,
}


def _two_blocks(n: int = 24):
    """Label: two 3D boxes (ids 1, 2) touching along X, background around; image flat r = 1."""
    lab: np.ndarray = np.zeros((n, n, n), np.uint32)
    lab[4:20, 4:20, 2:12] = 1
    lab[4:20, 4:20, 12:22] = 2
    img: np.ndarray = np.full((1, n, n, n), 1.0 / 32.0, np.float32)
    return img, lab[None]


def _make(**kw):
    args = dict(OFF)
    args.update(kw)
    return RandLabelAppearanced(keys=["image"], voxel_size_zyx_nm=SPACING, **args)


def test_all_off_is_identity_and_label_untouched():
    img, lab = _two_blocks()
    out = _make()({"image": img, "label": lab.copy()})
    np.testing.assert_array_equal(out["image"], img)
    np.testing.assert_array_equal(out["label"], lab)


def test_boundary_distance_matches_edt_semantics():
    a = np.array([[[1, 1, 1, 1, 2, 2, 2, 0, 0, 3, 3]]], np.uint32)
    d = _label_boundary_distance(a, SPACING)[0, 0]
    np.testing.assert_allclose(d[:4], [72, 54, 36, 18])  # the patch edge is not a boundary
    assert d[3] == 18 and d[4] == 18 and d[7] == 0


def test_interior_gain_ramps_from_boundary_and_skips_background():
    img, lab = _two_blocks()
    t = _make(
        interior_prob=1.0,
        interior_gain_range=(1.5, 1.5),
        interior_depth_nm_range=(36.0, 36.0),
        interior_object_prob=1.0,
        interior_object_jitter=0.0,
    )
    r = t({"image": img, "label": lab})["image"][0] * 32.0
    assert np.allclose(r[lab[0] == 0], 1.0)  # background untouched
    np.testing.assert_allclose(r[12, 12, 7], 1.5, rtol=1e-5)  # deep inside id 1
    np.testing.assert_allclose(r[12, 12, 11], 1.25, rtol=1e-5)  # 18 nm from id 2: half the ramp
    assert r[12, 12, 11] < r[12, 12, 7]


def test_interior_gain_below_one_and_object_prob():
    img, lab = _two_blocks()
    t = _make(
        interior_prob=1.0,
        interior_gain_range=(0.6, 0.6),
        interior_object_prob=1.0,
        interior_object_jitter=0.0,
    )
    r = t({"image": img, "label": lab})["image"][0] * 32.0
    assert r[12, 12, 7] < 0.7
    none = _make(interior_prob=1.0, interior_gain_range=(0.6, 0.6), interior_object_prob=0.0)
    np.testing.assert_array_equal(none({"image": img, "label": lab})["image"], img)


def test_rim_is_one_xy_voxel_shell():
    img, lab = _two_blocks()
    t = _make(rim_prob=1.0, rim_gain_range=(1.3, 1.3))
    r = t({"image": img, "label": lab})["image"][0] * 32.0
    np.testing.assert_allclose(r[12, 12, 2], 1.3, rtol=1e-5)  # next to background in X
    np.testing.assert_allclose(r[12, 12, 11], 1.3, rtol=1e-5)  # next to id 2
    np.testing.assert_allclose(r[12, 12, 3], 1.0, rtol=1e-5)  # one voxel further in
    np.testing.assert_allclose(r[4, 12, 7], 1.0, rtol=1e-5)  # Z face is 36 nm away: not an XY rim
    assert np.allclose(r[lab[0] == 0], 1.0)


def test_puncta_soft_clip_compresses_the_tail_only():
    rng = np.random.default_rng(0)
    r = np.ones((1, 16, 32, 32), np.float32)
    idx = rng.random(r.shape) < 0.005
    r[idx] = 10.0
    t = _make(puncta_prob=1.0, puncta_knee_pct_range=(99.0, 99.0), puncta_slope_range=(0.2, 0.2))
    out = t({"image": r / 32.0})["image"] * 32.0
    np.testing.assert_allclose(out[~idx], 1.0)
    assert out[idx].max() < 10.0 and out[idx].min() > 1.0
    np.testing.assert_allclose(out[idx], 1.0 + 0.2 * 9.0, rtol=1e-5)  # knee at r = 1


def test_haze_lifts_lows_and_keeps_mean():
    r = np.full((1, 16, 48, 48), 2.0, np.float32)
    r[:, :, :, :24] = 0.2
    t = _make(
        haze_prob=1.0,
        haze_weight_range=(0.5, 0.5),
        haze_sigma_nm_range=(150.0, 150.0),
        haze_offset_r_range=(0.0, 0.0),
    )
    out = t({"image": r / 32.0})["image"] * 32.0
    assert out[0, :, :, 23].mean() > 0.5  # dark side lifted at the edge (~0.2 + 0.5 * 0.5 * 1.8)
    assert 0.22 < out[0, :, :, 10:14].mean() < out[0, :, :, 23].mean()  # and less further away
    np.testing.assert_allclose(out.mean(), r.mean(), rtol=0.02)
    off = _make(haze_prob=1.0, haze_weight_range=(0.0, 0.0), haze_offset_r_range=(0.2, 0.2))
    np.testing.assert_allclose(off({"image": r / 32.0})["image"] * 32.0, r + 0.2, rtol=1e-5)


def test_gaussian_nm_downsampled_path_matches_direct():
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(1)
    v = gaussian_filter(rng.random((40, 80, 80)).astype(np.float32), 2.0)
    fast = _gaussian_nm(v, 300.0, SPACING)  # sigma 8.3 / 16.7 voxels -> block 4
    ref = gaussian_filter(v, (300 / 36, 300 / 18, 300 / 18), mode="reflect", truncate=3.0)
    inner = (slice(8, -8), slice(16, -16), slice(16, -16))
    assert np.abs(fast - ref)[inner].max() < 0.1 * ref.std() + 1e-3


def test_znoise_is_correlated_in_z_and_shot_scaled():
    flat1 = np.full((1, 32, 32, 32), 1.0 / 32, np.float32)
    flat4 = np.full((1, 32, 32, 32), 4.0 / 32, np.float32)
    t = _make(znoise_prob=1.0, znoise_std_r_max=0.05, znoise_corr_z_range=(2.5, 2.5))
    t.set_random_state(3)
    n1 = t({"image": flat1})["image"][0] * 32 - 1.0
    t.set_random_state(3)
    n4 = t({"image": flat4})["image"][0] * 32 - 4.0
    np.testing.assert_allclose(n4.std() / n1.std(), 2.0, rtol=0.02)
    lag_z = np.corrcoef(n1[:-1].ravel(), n1[1:].ravel())[0, 1]
    lag_x = np.corrcoef(n1[:, :, :-1].ravel(), n1[:, :, 1:].ravel())[0, 1]
    assert lag_z > 0.8 and lag_z > lag_x
    assert 0.0 < n1.std() <= 0.05 * 1.05


def test_deterministic_with_seed_and_tensor_roundtrip_and_clip():
    img, lab = _two_blocks()
    rng = np.random.default_rng(2)
    img = (img * 32 * (0.5 + rng.random(img.shape))).astype(np.float32) / 32
    kw = {
        "interior_prob": 1.0,
        "rim_prob": 1.0,
        "puncta_prob": 1.0,
        "haze_prob": 1.0,
        "zblur_prob": 1.0,
        "znoise_prob": 1.0,
    }
    a, b = _make(**kw), _make(**kw)
    a.set_random_state(7)
    b.set_random_state(7)
    oa = a({"image": img, "label": lab})["image"]
    ob = b({"image": torch.from_numpy(img), "label": torch.from_numpy(lab.astype(np.int64))})[
        "image"
    ]
    assert isinstance(ob, torch.Tensor)
    np.testing.assert_allclose(oa, ob.numpy(), rtol=1e-6, atol=1e-7)
    assert oa.min() >= 0.0 and oa.max() <= 1.0


def test_rejects_bad_args_and_shape_mismatch():
    with pytest.raises(ValueError):
        RandLabelAppearanced(keys=["image"], voxel_size_zyx_nm=(18.0, 18.0))
    with pytest.raises(ValueError):
        _make(znoise_model="poisson")
    with pytest.raises(ValueError):
        _make(haze_weight_range=(0.0, 1.5))
    img, lab = _two_blocks()
    t = _make(rim_prob=1.0)
    with pytest.raises(ValueError):
        t({"image": img, "label": lab[:, :-1]})


def test_config_builds_before_aligned_intensity():
    from omegaconf import OmegaConf

    from connectomics.config import Config
    from connectomics.data.augmentation.build import build_train_transforms
    from connectomics.data.augmentation.intensity import RandAlignedIntensityd

    cfg = OmegaConf.structured(Config)
    cfg.data.image_transform.normalize = "aligned-u10"
    cfg.data.augmentation.aligned_intensity.enabled = True
    cfg.data.augmentation.label_appearance.enabled = True
    cfg.data.augmentation.label_appearance.voxel_size_zyx_nm = [36.0, 18.0, 18.0]
    names = [type(t).__name__ for t in build_train_transforms(cfg, skip_loading=True).transforms]
    assert names.index("RandLabelAppearanced") < names.index(RandAlignedIntensityd.__name__)

    cfg.data.augmentation.label_appearance.voxel_size_zyx_nm = None
    with pytest.raises(ValueError, match="voxel_size_zyx_nm"):
        build_train_transforms(cfg, skip_loading=True)
    cfg.data.augmentation.label_appearance.voxel_size_zyx_nm = [36.0, 18.0, 18.0]
    cfg.data.image_transform.normalize = "0-1"
    cfg.data.augmentation.aligned_intensity.enabled = False
    with pytest.raises(ValueError, match="label_appearance requires"):
        build_train_transforms(cfg, skip_loading=True)


@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.uint64])
def test_label_dtypes_from_the_loader(dtype):
    img, lab = _two_blocks()
    ref = _make(rim_prob=1.0, rim_gain_range=(1.3, 1.3))({"image": img, "label": lab})["image"]
    big = lab.astype(np.uint64) * np.uint64(10**12) if dtype == np.uint64 else lab.astype(dtype)
    out = _make(rim_prob=1.0, rim_gain_range=(1.3, 1.3))({"image": img, "label": big})["image"]
    np.testing.assert_array_equal(out, ref)


def test_zblur_acts_on_z_only():
    spike = np.zeros((1, 17, 17, 17), np.float32)
    spike[0, 8, 8, 8] = 0.5
    t = _make(zblur_prob=1.0, zblur_sigma_nm_range=(72.0, 72.0))  # 2 planes at 36 nm
    out = t({"image": spike})["image"][0]
    assert out[8, 8, 8] < 0.5 and out[7, 8, 8] > 0 and out[9, 8, 8] > 0  # spread along Z
    assert out[8, 8, 7] == 0 and out[8, 7, 8] == 0  # not in Y or X
    np.testing.assert_allclose(out.sum(), 0.5, rtol=1e-3)


def _impulse(n: int = 33):
    img: np.ndarray = np.zeros((1, n, n, n), np.float32)
    img[0, n // 2, n // 2, n // 2] = 1.0
    return img, np.zeros((1, n, n, n), np.uint32)


def _sigma_vox(profile):
    x = np.arange(profile.size) - profile.size // 2
    return float(np.sqrt((profile * x**2).sum() / profile.sum()))


def test_psf_is_anisotropic_in_nm():
    img, lab = _impulse()
    t = _make(psf_prob=1.0, psf_sigma_xy_nm_range=(36.0, 36.0), psf_sigma_z_nm_range=(72.0, 72.0))
    out = t({"image": img, "label": lab})["image"][0]
    c = out.shape[0] // 2
    np.testing.assert_allclose(_sigma_vox(out[:, c, c]), 72.0 / 36.0, rtol=0.08)
    np.testing.assert_allclose(_sigma_vox(out[c, :, c]), 36.0 / 18.0, rtol=0.08)
    np.testing.assert_allclose(out.sum(), img.sum(), rtol=1e-4)  # a PSF conserves light


def test_psf_varies_across_the_patch():
    rs = np.random.RandomState(0)
    img = (rs.rand(1, 24, 48, 48).astype(np.float32)) / 32.0
    lab = np.zeros((1, 24, 48, 48), np.uint32)
    t = _make(
        psf_prob=1.0,
        psf_vary_prob=1.0,
        psf_sigma_xy_nm_range=(0.0, 90.0),
        psf_sigma_z_nm_range=(0.0, 0.0),
    )
    t.set_random_state(seed=3)
    out = t({"image": img, "label": lab})["image"][0]
    q = [
        out[:, :24, :24].std(),
        out[:, :24, 24:].std(),
        out[:, 24:, :24].std(),
        out[:, 24:, 24:].std(),
    ]
    assert max(q) / min(q) > 1.15  # sharper at one end of the ramp than at the other
    assert out.std() < img.std()


def test_haze_z_extent_spreads_along_z_in_planes():
    img, lab = _impulse()
    kw = {
        "haze_prob": 1.0,
        "haze_weight_range": (0.5, 0.5),
        "haze_sigma_nm_range": (18.0, 18.0),
        "haze_offset_r_range": (0.0, 0.0),
    }
    iso = _make(**kw)({"image": img, "label": lab})["image"][0]
    zext = _make(haze_sigma_z_planes_range=(3.0, 3.0), **kw)({"image": img, "label": lab})["image"][
        0
    ]
    c = img.shape[1] // 2
    # 3 planes away: nothing from the isotropic 18 nm haze (0.5 plane), a clear share from the Z-extended one
    assert zext[c + 3, c, c] > 20 * max(iso[c + 3, c, c], 1e-12)
    np.testing.assert_allclose(zext.sum(), img.sum(), rtol=1e-4)


def test_new_ops_leave_the_old_rng_stream_alone():
    img, lab = _two_blocks()
    kw = {
        "interior_prob": 1.0,
        "rim_prob": 1.0,
        "puncta_prob": 1.0,
        "haze_prob": 1.0,
        "zblur_prob": 1.0,
        "znoise_prob": 1.0,
    }
    a = _make(**kw)
    a.set_random_state(seed=7)
    b = _make(psf_prob=0.0, psf_sigma_xy_nm_range=(10.0, 50.0), psf_vary_prob=1.0, **kw)
    b.set_random_state(seed=7)
    np.testing.assert_array_equal(
        a({"image": img, "label": lab})["image"], b({"image": img, "label": lab})["image"]
    )
