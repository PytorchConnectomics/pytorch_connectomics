"""Exact parity tests for C++-accelerated processing and overlap/metric fast paths."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

import connectomics.data.processing.edt as edt_mod
from connectomics.data.processing.bbox import compute_bbox_all
from connectomics.data.processing.edt import (
    distance_transform,
    edt_instance,
    edt_semantic,
    signed_distance_transform,
)
from connectomics.data.processing.skeleton_edt import (
    _remove_small_holes,
    skeleton_aware_distance_transform,
    skeleton_aware_edt_from_skeleton_vol,
)
from connectomics.data.processing.weight import weight_unet2d
from connectomics.metrics.segmentation_numpy import _gt_seg_counts, adapted_rand_and_voi, voi
from connectomics.utils.label_overlap import compute_label_overlap


def _ref_compute_bbox_all(seg: np.ndarray, do_count: bool = False, uid=None):
    vals = np.unique(seg)
    vals = vals[vals > 0]
    if uid is not None:
        uid_arr = np.asarray(uid, dtype=np.int64)
        vals = vals[np.isin(vals, uid_arr[uid_arr > 0])]
    if vals.size == 0:
        return None
    rows = []
    for v in vals:
        coords = np.nonzero(seg == v)
        row = [int(v)]
        for c in coords:
            row.extend([int(c.min()), int(c.max())])
        if do_count:
            row.append(int(coords[0].size))
        rows.append(row)
    return np.asarray(rows, dtype=np.int64)


def _ref_edt_semantic(label, mode="3d", alpha_fore=8.0, alpha_back=50.0, resolution=None):
    do_2d = label.ndim == 2
    if resolution is None:
        resolution = (1.0, 1.0) if (mode == "2d" or do_2d) else (1.0, 1.0, 1.0)
    elif mode == "2d" and not do_2d and len(resolution) == 3:
        resolution = resolution[-2:]

    def _one(arr, res):
        fg = arr != 0
        bg = arr == 0
        fe = (
            np.full(arr.shape, 5.0, dtype=np.float32)
            if fg.all()
            else distance_transform_edt(fg, sampling=res).astype(np.float32)
            / np.float32(alpha_fore)
        )
        be = (
            np.full(arr.shape, 5.0, dtype=np.float32)
            if bg.all()
            else distance_transform_edt(bg, sampling=res).astype(np.float32)
            / np.float32(alpha_back)
        )
        return np.tanh(fe - be)

    if mode == "3d" or do_2d:
        return _one(label, resolution)
    return np.stack([_one(label[i], resolution) for i in range(label.shape[0])], axis=0)


def _ref_signed_distance(label, resolution=(1.0, 1.0, 1.0), alpha=8.0):
    if label.ndim == 2:
        resolution = resolution[-2:] if len(resolution) > 2 else resolution
    fg = label > 0
    if not fg.any():
        return -np.ones(label.shape, dtype=np.float32)
    bg = label == 0
    if not bg.any():
        return np.ones(label.shape, dtype=np.float32)
    fe = distance_transform_edt(fg, sampling=resolution)
    be = distance_transform_edt(bg, sampling=resolution)
    return np.tanh(np.where(fg, fe, -be) / alpha).astype(np.float32)


@pytest.mark.parametrize("do_count", [False, True])
def test_compute_bbox_all_2d_and_3d_parity(do_count):
    seg2 = np.zeros((16, 20), dtype=np.int32)
    seg2[1:5, 2:8] = 7
    seg2[6:14, 10:18] = 1000001  # forces fastremap sparse path
    seg2[0, 0] = -1  # negative ignore sentinel
    np.testing.assert_array_equal(
        compute_bbox_all(seg2, do_count=do_count), _ref_compute_bbox_all(seg2, do_count=do_count)
    )
    np.testing.assert_array_equal(
        compute_bbox_all(seg2, do_count=do_count, uid=np.array([1000001])),
        _ref_compute_bbox_all(seg2, do_count=do_count, uid=np.array([1000001])),
    )

    seg3 = np.zeros((8, 12, 14), dtype=np.uint32)
    seg3[1:4, 2:6, 3:9] = 3
    seg3[4:7, 5:11, 2:12] = 9
    np.testing.assert_array_equal(
        compute_bbox_all(seg3, do_count=do_count), _ref_compute_bbox_all(seg3, do_count=do_count)
    )
    assert compute_bbox_all(np.zeros((4, 4), dtype=np.int32)) is None


@pytest.mark.parametrize("padding", [False, True])
@pytest.mark.parametrize("relabel", [True, False])
def test_distance_transform_fast_path_matches_scipy_fallback(monkeypatch, padding, relabel):
    seg = np.zeros((12, 24, 24), dtype=np.int32)
    seg[1:6, 2:12, 2:12] = 1
    seg[5:11, 10:22, 8:20] = 3  # gap at label 2
    seg[0:3, 16:24, 16:24] = 5  # touches volume boundary
    res = (2.5, 1.0, 1.0)

    fast = distance_transform(seg, padding=padding, relabel=relabel, resolution=res)
    monkeypatch.setattr(edt_mod, "_cpp_edt", None)
    monkeypatch.setattr(edt_mod, "_fill_voids", None)
    slow = distance_transform(seg, padding=padding, relabel=relabel, resolution=res)
    np.testing.assert_allclose(fast, slow, atol=1e-5, rtol=1e-5)


def test_distance_transform_nested_instance_bool_uniform_and_erosion_parity(monkeypatch):
    # Enclosed zero hole inside instance 1 must fall back to hole-filling path.
    seg_zero = np.zeros((10, 20, 20), dtype=np.int32)
    seg_zero[1:9, 2:18, 2:18] = 1
    seg_zero[4:6, 9:11, 9:11] = 0

    # Astra counterexample: nested nonzero label 2 inside label 1 (7x7).
    seg_nested = np.zeros((7, 7), dtype=np.int32)
    seg_nested[1:6, 1:6] = 1
    seg_nested[3, 3] = 2

    # Boolean mask with relabel=False and uniform all-foreground with padding=False.
    seg_bool = np.zeros((10, 10), dtype=bool)
    seg_bool[2:8, 2:8] = True
    seg_uniform = np.ones((8, 8), dtype=np.int32)

    fast_zero = distance_transform(seg_zero, resolution=(1.5, 1.0, 1.0))
    fast_erode = distance_transform(seg_zero, erosion=1, resolution=(1.5, 1.0, 1.0))
    fast_nested = distance_transform(seg_nested, resolution=(1.0, 1.0))
    fast_bool = distance_transform(seg_bool, relabel=False, resolution=(1.0, 1.0))
    fast_uniform = distance_transform(seg_uniform, padding=False, resolution=(1.0, 1.0))

    monkeypatch.setattr(edt_mod, "_cpp_edt", None)
    monkeypatch.setattr(edt_mod, "_fill_voids", None)
    slow_zero = distance_transform(seg_zero, resolution=(1.5, 1.0, 1.0))
    slow_erode = distance_transform(seg_zero, erosion=1, resolution=(1.5, 1.0, 1.0))
    slow_nested = distance_transform(seg_nested, resolution=(1.0, 1.0))
    slow_bool = distance_transform(seg_bool, relabel=False, resolution=(1.0, 1.0))
    slow_uniform = distance_transform(seg_uniform, padding=False, resolution=(1.0, 1.0))

    np.testing.assert_allclose(fast_zero, slow_zero, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(fast_erode, slow_erode, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(fast_nested, slow_nested, atol=1e-5, rtol=1e-5)
    assert fast_nested[2, 2] == pytest.approx(2.0 / 3.0, abs=1e-4)
    np.testing.assert_allclose(fast_bool, slow_bool, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(fast_uniform, slow_uniform, atol=1e-5, rtol=1e-5)
    assert np.isfinite(fast_uniform).all()
    assert fast_zero[5, 10, 10] > 0.5


def test_edt_semantic_and_signed_distance_exact_parity():
    rng = np.random.default_rng(42)
    seg3 = (rng.random((12, 20, 20)) > 0.6).astype(np.int32)
    res3 = (2.0, 1.0, 1.0)

    np.testing.assert_allclose(
        edt_semantic(seg3, mode="3d", resolution=res3),
        _ref_edt_semantic(seg3, mode="3d", resolution=res3),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        edt_semantic(seg3, mode="2d", resolution=res3),
        _ref_edt_semantic(seg3, mode="2d", resolution=res3),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        signed_distance_transform(seg3, resolution=res3, alpha=8.0),
        _ref_signed_distance(seg3, resolution=res3, alpha=8.0),
        atol=1e-5,
    )
    # All-background, all-foreground, and negative ignore sentinel cases.
    zeros = np.zeros((6, 8, 8), dtype=np.int32)
    ones = np.ones((6, 8, 8), dtype=np.int32)
    np.testing.assert_allclose(edt_semantic(zeros, mode="3d"), _ref_edt_semantic(zeros, mode="3d"))
    np.testing.assert_allclose(edt_semantic(ones, mode="3d"), _ref_edt_semantic(ones, mode="3d"))
    np.testing.assert_allclose(signed_distance_transform(zeros), _ref_signed_distance(zeros))
    np.testing.assert_allclose(signed_distance_transform(ones), _ref_signed_distance(ones))
    seg_neg = seg3.copy()
    seg_neg[0, :, :] = -1
    np.testing.assert_allclose(
        signed_distance_transform(seg_neg, resolution=res3),
        _ref_signed_distance(seg_neg, resolution=res3),
        atol=1e-5,
    )


def test_remove_small_holes_and_weighted_sdt_single_pass():
    mask = np.zeros((10, 16, 16), dtype=bool)
    mask[1:9, 2:14, 2:14] = True
    mask[4:6, 5:7, 5:7] = False  # 8-voxel interior hole (<= 15 -> filled)
    mask[2:7, 9:13, 9:13] = False  # 80-voxel hole (> 15 -> kept)
    out = _remove_small_holes(mask, max_hole_size=15)
    assert out[4:6, 5:7, 5:7].all()
    assert not out[2:7, 9:13, 9:13].any()
    # Small border-touching False component matches skimage.morphology.remove_small_holes.
    bmask = np.ones((8, 8), dtype=bool)
    bmask[0, 0:2] = False
    assert _remove_small_holes(bmask, max_hole_size=15)[0, 0:2].all()

    seg = np.zeros((16, 32, 32), dtype=np.int32)
    seg[2:14, 4:14, 4:14] = 1
    seg[2:14, 18:28, 18:28] = 2
    skel = np.zeros_like(seg)
    skel[4:12, 9, 9] = 1
    skel[4:12, 23, 23] = 2
    out_w = skeleton_aware_edt_from_skeleton_vol(
        seg, skel, resolution=(1.0, 1.0, 1.0), weight_param=2.0, w_base=1.0
    )
    assert out_w.shape == (2, *seg.shape)
    assert np.isfinite(out_w).all()
    assert out_w[1][seg > 0].max() > 1.0
    np.testing.assert_array_equal(out_w[1][seg == 0], 1.0)

    out_full = skeleton_aware_distance_transform(
        seg, resolution=(1.0, 1.0, 1.0), weight_param=2.0, w_base=1.0, padding=True
    )
    assert out_full.shape == (2, *seg.shape)
    assert np.isfinite(out_full).all()
    assert out_full[1][seg > 0].max() > 1.0


def test_weight_unet2d_and_label_overlap_and_gt_seg_counts_parity():
    seg2 = np.zeros((24, 24), dtype=np.int32)
    seg2[2:10, 2:10] = 1
    seg2[12:22, 12:22] = 2
    w = weight_unet2d(seg2)
    assert w.shape == seg2.shape and np.isfinite(w).all() and w.min() >= 1.0
    seg2_neg = seg2.copy()
    seg2_neg[0:2, 0:2] = -1
    np.testing.assert_allclose(weight_unet2d(seg2_neg), w, atol=1e-6)

    rng = np.random.default_rng(7)
    x = rng.integers(0, 32, (8, 16, 16), dtype=np.uint16)
    y = rng.integers(0, 24, (8, 16, 16), dtype=np.uint32)
    ov = compute_label_overlap(x, y)
    ov_t = compute_label_overlap(x.transpose(2, 1, 0), y.transpose(2, 1, 0))
    ref = np.zeros((1 + int(x.max()), 1 + int(y.max())), dtype=np.uint64)
    np.add.at(ref, (x.ravel(), y.ravel()), 1)
    np.testing.assert_array_equal(ov, ref)
    np.testing.assert_array_equal(ov_t, ref)

    # Dense fast path vs truly sparse RLE path (nx * ny > 1 << 20).
    gt_ids, seg_ids, counts, n = _gt_seg_counts(y, x)
    assert n == x.size and int(counts.sum()) == n
    assert gt_ids.dtype == x.dtype and seg_ids.dtype == y.dtype
    x_sparse = x.astype(np.int64) * 50000
    y_sparse = y.astype(np.int64) * 50000
    s_gt, s_seg, s_cnt, s_n = _gt_seg_counts(y_sparse, x_sparse)
    assert s_n == n
    np.testing.assert_array_equal(s_gt, gt_ids.astype(np.int64) * 50000)
    np.testing.assert_array_equal(s_seg, seg_ids.astype(np.int64) * 50000)
    np.testing.assert_array_equal(s_cnt, counts)
    assert voi(y, x) == pytest.approx(adapted_rand_and_voi(y, x)[3:])

    # Verify non-negative guard still triggers on dense path.
    bad = x.astype(np.int32)
    bad[0, 0, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        _gt_seg_counts(y, bad)


def test_edt_instance_2d_quantize():
    seg = np.zeros((4, 16, 16), dtype=np.int32)
    seg[:, 2:14, 2:14] = 1
    q = edt_instance(seg, mode="2d", quantize=True)
    assert q.shape == seg.shape and q.max() > 0
