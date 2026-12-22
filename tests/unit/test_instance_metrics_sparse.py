"""Instance matching and the oracle metrics work from the sparse (gt, seg) count table.

The ``_old_*`` functions are the per-voxel implementations these metrics had before
(reference only): the scores must stay identical, without their volume-sized copies.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sparse
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import relabel_sequential

from connectomics.evaluation.context import EvaluationContext
from connectomics.evaluation.metric_execution import compute_instance_metrics
from connectomics.metrics import oracle
from connectomics.metrics import segmentation_numpy as sn
from connectomics.metrics.oracle import oracle_merge_segmentation
from connectomics.utils.label_overlap import compute_label_overlap

# --- Previous implementations ----------------------------------------------------------


def _old_instance_matching(y_true, y_pred, thresh=0.5, criterion="iou", report_matches=False):
    if thresh is None:
        thresh = 0
    thresh = float(thresh) if np.isscalar(thresh) else map(float, thresh)

    y_true, _, map_rev_true = relabel_sequential(y_true)
    y_pred, _, map_rev_pred = relabel_sequential(y_pred)
    map_rev_true = np.array(map_rev_true)
    map_rev_pred = np.array(map_rev_pred)

    scores = sn.matching_criteria[criterion](compute_label_overlap(y_true, y_pred))
    scores = scores[1:, 1:]
    n_true, n_pred = scores.shape
    n_matched = min(n_true, n_pred)

    def _single(thr):
        not_trivial = n_matched > 0 and np.any(scores >= thr)
        if not_trivial:
            costs = -(scores >= thr).astype(float) - scores / (2 * n_matched)
            true_ind, pred_ind = linear_sum_assignment(costs)
            match_ok = scores[true_ind, pred_ind] >= thr
            tp = np.count_nonzero(match_ok)
        else:
            tp = 0
        fp = n_pred - tp
        fn = n_true - tp
        sum_matched_score = np.sum(scores[true_ind, pred_ind][match_ok]) if not_trivial else 0.0
        stats_dict = {
            "criterion": criterion,
            "thresh": thr,
            "fp": fp,
            "tp": tp,
            "fn": fn,
            "precision": sn.precision(tp, fp, fn),
            "recall": sn.recall(tp, fp, fn),
            "accuracy": sn.accuracy(tp, fp, fn),
            "f1": sn.f1(tp, fp, fn),
            "n_true": n_true,
            "n_pred": n_pred,
            "mean_true_score": sn._safe_divide(sum_matched_score, n_true),
            "mean_matched_score": sn._safe_divide(sum_matched_score, tp),
            "panoptic_quality": sn._safe_divide(sum_matched_score, tp + fp / 2 + fn / 2),
        }
        if bool(report_matches):
            if not_trivial:
                stats_dict.update(
                    matched_pairs=tuple(
                        (int(map_rev_true[i]), int(map_rev_pred[j]))
                        for i, j in zip(1 + true_ind, 1 + pred_ind)
                    ),
                    matched_scores=tuple(scores[true_ind, pred_ind]),
                    matched_tps=tuple(map(int, np.flatnonzero(match_ok))),
                    pred_ids=tuple(map_rev_pred),
                    gt_ids=tuple(map_rev_true),
                )
            else:
                stats_dict.update(
                    matched_pairs=(), matched_scores=(), matched_tps=(), pred_ids=(), gt_ids=()
                )
        return stats_dict

    return _single(thresh) if np.isscalar(thresh) else tuple(map(_single, thresh))


def _old_instance_matching_simple(y_true, y_pred, thresh=0.5, criterion="iou"):
    thresh = float(thresh)
    y_true, _, _ = relabel_sequential(y_true)
    y_pred, _, _ = relabel_sequential(y_pred)
    scores = sn.matching_criteria[criterion](compute_label_overlap(y_true, y_pred))
    scores = scores[1:, 1:]
    n_true, n_pred = scores.shape
    tp = np.sum(scores >= thresh)
    fp = n_pred - tp
    fn = n_true - tp
    return {
        "criterion": criterion,
        "thresh": thresh,
        "fp": fp,
        "tp": tp,
        "fn": fn,
        "precision": sn.precision(tp, fp, fn),
        "recall": sn.recall(tp, fp, fn),
        "accuracy": sn.accuracy(tp, fp, fn),
        "f1": sn.f1(tp, fp, fn),
        "n_true": n_true,
        "n_pred": n_pred,
    }


def _old_adapted_rand_oracle(seg, gt, gt_ids=None):
    segA = np.ravel(gt)
    segB = np.ravel(seg)
    n = segA.size
    n_labels_A = int(np.amax(segA)) + 1
    n_labels_B = int(np.amax(segB)) + 1
    ones_data = np.ones(n, int)
    p_ij = sparse.csr_matrix((ones_data, (segA, segB)), shape=(n_labels_A, n_labels_B))

    a = p_ij[1:n_labels_A, :]
    b = p_ij[1:n_labels_A, 1:n_labels_B]
    c = np.asarray(p_ij[1:n_labels_A, 0].todense()).ravel()
    a_i = np.asarray(a.sum(1)).ravel()
    b_i = np.asarray(b.sum(0)).ravel()

    sum_c = np.sum(c)
    sumA = np.sum(a_i * a_i)
    sumB = np.sum(b_i * b_i) + sum_c / n
    sumAB = np.sum(b.multiply(b)) + sum_c / n

    prec_base = sumAB / sumB if sumB > 0 else 0
    rec_base = sumAB / sumA if sumA > 0 else 0
    f_base = (
        2.0 * prec_base * rec_base / (prec_base + rec_base) if (prec_base + rec_base) > 0 else 0
    )
    are_base = 1.0 - f_base

    gt_ids = np.arange(1, n_labels_A) if gt_ids is None else np.asarray(gt_ids)
    results = []
    for g_id in gt_ids:
        g_id = int(g_id)
        if g_id < 1 or g_id >= n_labels_A:
            continue
        row_idx = g_id - 1
        row = b.getrow(row_idx)
        row_data = row.data.copy()
        row_cols = row.indices.copy()
        g_size = int(a_i[row_idx])
        if g_size == 0:
            continue
        old_pij_sq = np.sum(row_data * row_data)
        old_c_val = c[row_idx]
        old_bi_affected = b_i[row_cols].copy()
        new_sumAB = sumAB - old_pij_sq - old_c_val / n + g_size * g_size
        new_sumB = sumB - old_c_val / n
        for j in range(len(row_cols)):
            val = row_data[j]
            old_sq = old_bi_affected[j] ** 2
            new_bi = old_bi_affected[j] - val
            new_sumB = new_sumB - old_sq + new_bi * new_bi
        new_sumB = new_sumB + g_size * g_size
        prec = new_sumAB / new_sumB if new_sumB > 0 else 0
        rec = new_sumAB / sumA if sumA > 0 else 0
        f = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        are_oracle = 1.0 - f
        results.append((g_id, are_oracle, are_base - are_oracle))
    results.sort(key=lambda x: -x[2])
    return results, are_base


def _old_oracle_merge(seg, gt):
    npred = int(seg.max()) + 1
    key = gt.ravel().astype(np.int64) * npred + seg.ravel().astype(np.int64)
    unique, counts = np.unique(key, return_counts=True)
    best: dict[int, tuple[int, int]] = {}
    for gt_id, pred_id, count in zip(
        (unique // npred).tolist(), (unique % npred).tolist(), counts.tolist()
    ):
        if pred_id == 0 or gt_id == 0:
            continue
        if pred_id not in best or count > best[pred_id][1]:
            best[pred_id] = (gt_id, count)
    lut = np.zeros(npred, np.int64)
    next_id = int(gt.max()) + 1
    for pred_id in range(1, npred):
        lut[pred_id] = best[pred_id][0] if pred_id in best else (next_id := next_id + 1)
    return lut[seg].astype(np.uint32)


# --- Volumes ---------------------------------------------------------------------------

_SHAPE = (12, 10, 9)
_KINDS = ["random", "no_background", "close", "ties", "empty_gt", "empty_seg", "both_empty"]
_VARIANTS = ["int64", "uint32", "uint8", "huge_ids"]


def _blocky(rng, low, high, noise):
    """3-voxel blocks of random labels with voxel noise: runs and lone voxels both occur."""
    vol = rng.integers(low, high, size=tuple(-(-s // 3) for s in _SHAPE))
    for axis in range(3):
        vol = np.repeat(vol, 3, axis=axis)
    vol = vol[tuple(slice(0, s) for s in _SHAPE)].copy()
    mask = rng.random(_SHAPE) < noise
    vol[mask] = rng.integers(low, high, size=int(mask.sum()))
    return vol.astype(np.int64)


def _pair(seed, kind):
    """``(seg, gt)`` int64 volumes with small label IDs."""
    rng = np.random.default_rng(seed)
    if kind == "ties":
        # IoU is exactly 0.5 for gt 1 with seg 1 and 2, and for seg 4 with gt 3 and 4.
        gt = np.zeros((4, 4, 4), np.int64)
        seg = np.zeros((4, 4, 4), np.int64)
        gt[0], seg[0, :2], seg[0, 2:] = 1, 1, 2
        gt[1], seg[1] = 2, 3
        gt[2, :2], gt[2, 2:], seg[2] = 3, 4, 4
        return seg, gt
    low = 1 if kind == "no_background" else 0
    gt = _blocky(rng, low, 11, 0.15)
    if kind == "close":
        # Mostly the ground truth, with one merge, one split and a little noise.
        seg = gt + (gt > 0) * 20
        seg[gt == 3] = 24
        seg[6:][gt[6:] == 5] = 40
        mask = rng.random(_SHAPE) < 0.03
        seg[mask] = rng.integers(0, 45, size=int(mask.sum()))
    else:
        seg = _blocky(rng, low, 17, 0.15)
    if kind in ("empty_gt", "both_empty"):
        gt = np.zeros_like(gt)
    if kind in ("empty_seg", "both_empty"):
        seg = np.zeros_like(seg)
    return seg, gt


def _spread_ids(labels, seed):
    """Map non-zero labels to sparse uint64 IDs near 2**40, keeping their order."""
    rng = np.random.default_rng(seed)
    lut = np.sort(2**40 - rng.choice(10**6, size=int(labels.max()) + 1, replace=False))
    lut = lut.astype(np.uint64)
    lut[0] = 0
    return lut[labels]


def _cast(labels, variant, seed):
    return _spread_ids(labels, seed) if variant == "huge_ids" else labels.astype(variant)


def _assert_same(got, expected, where=""):
    """Equal values of equal types, through dicts and tuples."""
    if isinstance(expected, dict):
        assert list(got) == list(expected), where
        for key in expected:
            _assert_same(got[key], expected[key], f"{where}[{key}]")
    elif isinstance(expected, (tuple, list)):
        assert type(got) is type(expected) and len(got) == len(expected), where
        for i, (g, e) in enumerate(zip(got, expected)):
            _assert_same(g, e, f"{where}[{i}]")
    else:
        assert type(got) is type(expected) and got == expected, f"{where}: {got!r} != {expected!r}"


def _small_pieces(monkeypatch, piece_voxels):
    monkeypatch.setattr(sn, "_COUNT_PIECE_VOXELS", piece_voxels)
    monkeypatch.setattr(sn, "_COUNT_PENDING_PAIRS", 50)
    monkeypatch.setattr(oracle, "_RELABEL_PIECE_VOXELS", piece_voxels, raising=False)


# --- Parity ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("variant", _VARIANTS)
@pytest.mark.parametrize("piece_voxels", [None, 50])
def test_instance_matching_matches_previous(kind, variant, piece_voxels, monkeypatch):
    if piece_voxels is not None:
        _small_pieces(monkeypatch, piece_voxels)
    for seed in (0, 1):
        seg, gt = _pair(seed, kind)
        seg, gt = _cast(seg, variant, seed), _cast(gt, variant, seed + 100)
        # Both orders, so there are more true than predicted objects in one of them.
        for y_true, y_pred in ((gt, seg), (seg, gt)):
            for criterion in ("iou", "iot", "iop"):
                for thresh in (0.5, 0.3, 0.75, 0.0, 1e-50, None, (0.25, 0.5, 0.9)):
                    for report in (False, True):
                        where = f"seed={seed} {criterion} thresh={thresh} report={report}"
                        _assert_same(
                            sn.instance_matching(y_true, y_pred, thresh, criterion, report),
                            _old_instance_matching(y_true, y_pred, thresh, criterion, report),
                            where,
                        )
                for thresh in (0.5, 0.3, 0.75, 0.0, 1e-50):
                    _assert_same(
                        sn.instance_matching_simple(y_true, y_pred, thresh, criterion),
                        _old_instance_matching_simple(y_true, y_pred, thresh, criterion),
                        f"simple seed={seed} {criterion} thresh={thresh}",
                    )
            assert (y_true.dtype, y_pred.dtype) == (gt.dtype, seg.dtype)


def test_instance_matching_finds_the_matches():
    """The parity volumes do reach matched, tied and unmatched objects."""
    seg, gt = _pair(0, "close")
    stats = sn.instance_matching(gt, seg)
    assert stats["tp"] >= 5 and stats["fp"] >= 1 and stats["fn"] >= 1
    assert 0.5 < stats["mean_matched_score"] < 1.0
    seg, gt = _pair(0, "ties")
    assert sn.instance_matching(gt, seg)["tp"] == 3
    assert sn.instance_matching_simple(gt, seg)["tp"] == 5


def test_instance_matching_rejects_bad_input():
    seg, gt = _pair(0, "random")
    with pytest.raises(ValueError, match="non-negative integers"):
        sn.instance_matching(gt.astype(np.float32), seg)
    with pytest.raises(ValueError, match="non-negative integers"):
        sn.instance_matching_simple(gt, seg - 5)
    with pytest.raises(ValueError, match="different shapes"):
        sn.instance_matching(gt[1:], seg)
    with pytest.raises(ValueError, match="not supported"):
        sn.instance_matching(gt, seg, criterion="dice")


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("variant", _VARIANTS)
@pytest.mark.parametrize("piece_voxels", [None, 50])
def test_adapted_rand_oracle_matches_previous(kind, variant, piece_voxels, monkeypatch):
    if piece_voxels is not None:
        _small_pieces(monkeypatch, piece_voxels)
    for seed in (0, 1):
        seg_small, gt_small = _pair(seed, kind)
        seg, gt = _cast(seg_small, variant, seed), _cast(gt_small, variant, seed + 100)
        if variant == "huge_ids":
            # The previous code allocated by the largest ID: run it on the small IDs.
            gt_lut = _spread_ids(np.arange(int(gt_small.max()) + 1), seed + 100)
            gt_name = {small: int(huge) for small, huge in enumerate(gt_lut)}
        else:
            gt_name = {small: small for small in range(int(gt_small.max()) + 1)}

        results, are_base = _old_adapted_rand_oracle(seg_small, gt_small)
        expected = ([(gt_name[g], are, delta) for g, are, delta in results], are_base)
        _assert_same(sn.adapted_rand_oracle(seg, gt), expected, f"seed={seed}")

        # Out-of-range, background, absent and repeated IDs are skipped / kept as before.
        asked = [7, 0, 2, 2, 10**6, -3, 9, 1]
        results, are_base = _old_adapted_rand_oracle(seg_small, gt_small, gt_ids=asked)
        expected = ([(gt_name[g], are, delta) for g, are, delta in results], are_base)
        asked_named = [gt_name.get(g, g) for g in asked]
        _assert_same(sn.adapted_rand_oracle(seg, gt, gt_ids=asked_named), expected, f"seed={seed}")


def test_adapted_rand_oracle_baseline_is_adapted_rand():
    seg, gt = _pair(0, "close")
    results, are_base = sn.adapted_rand_oracle(seg, gt)
    assert are_base == pytest.approx(sn.adapted_rand(seg, gt), rel=1e-12)
    assert len(results) == len(np.unique(gt)) - 1
    g_id, are_oracle, delta = results[0]
    fixed = seg.copy()
    fixed[gt == g_id] = seg.max() + 1
    assert are_oracle == pytest.approx(sn.adapted_rand(fixed, gt), rel=1e-9)
    assert delta > 0


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("variant", _VARIANTS)
@pytest.mark.parametrize("piece_voxels", [None, 50])
def test_oracle_merge_matches_previous(kind, variant, piece_voxels, monkeypatch):
    if piece_voxels is not None:
        _small_pieces(monkeypatch, piece_voxels)
    for seed in (0, 1):
        seg, gt = _pair(seed, kind)
        # The previous code allocated by the largest seg ID: only the gt IDs are spread.
        gt = _cast(gt, variant, seed + 100)
        seg = seg.astype("uint16" if variant == "huge_ids" else variant)
        got = oracle_merge_segmentation(seg, gt)
        expected = _old_oracle_merge(seg, gt)
        assert got.dtype == expected.dtype == np.uint32 and got.shape == seg.shape
        np.testing.assert_array_equal(got, expected)


def test_oracle_merge_with_sparse_fragment_ids():
    """Fragment IDs near 2**40 need no lookup table of that size."""
    seg_small, gt = _pair(0, "close")
    background = np.flatnonzero(gt == 0)
    seg_small.flat[background[::2]] = 50
    seg_small.flat[background[1::2]] = 0
    seg = _spread_ids(seg_small, 0)
    got = oracle_merge_segmentation(seg, gt)
    expected = _old_oracle_merge(seg_small, gt)
    matched = np.isin(expected, gt) & (seg_small != 0)
    assert matched.any() and (~matched & (seg_small != 0)).any()
    np.testing.assert_array_equal(got[matched], expected[matched])
    assert not got[seg_small == 0].any()
    # A fragment on background only keeps an ID of its own, outside the ground truth.
    for fragment in np.unique(seg_small[~matched & (seg_small != 0)]):
        ids = np.unique(got[seg_small == fragment])
        assert len(ids) == 1 and ids[0] not in gt
        assert np.array_equal(got == ids[0], seg_small == fragment)


def test_adapted_rand_oracle_with_sparse_ids_on_both_sides():
    seg_small, gt_small = _pair(1, "close")
    results, are_base = sn.adapted_rand_oracle(_spread_ids(seg_small, 0), gt_small)
    _assert_same((results, are_base), _old_adapted_rand_oracle(seg_small, gt_small))


# --- No volume-sized scratch -----------------------------------------------------------


def _big_pair():
    """uint32 blocks: 64 ground-truth objects, each cut in two and shifted in seg."""
    index = np.arange(64) // 16
    gt = (1 + index[:, None, None] * 16 + index[None, :, None] * 4 + index[None, None, :]).astype(
        np.uint32
    )
    seg = np.roll(gt * 2 + (np.arange(64) % 16 >= 12).astype(np.uint32), 1, axis=1)
    return np.ascontiguousarray(seg), np.ascontiguousarray(gt)


def _peak_bytes(function):
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _metrics_via_evaluation(seg, gt):
    metrics_dict = {}
    context = EvaluationContext(
        cfg=None,
        evaluation_cfg={"metrics": ["instance_accuracy", "instance_accuracy_detail"]},
    )
    compute_instance_metrics(context, seg, gt, "", metrics_dict, 0.5)
    return metrics_dict


@pytest.mark.parametrize(
    "name, function, budget",
    [
        ("instance_matching", lambda seg, gt: sn.instance_matching(gt, seg), 4),
        ("instance_matching_simple", lambda seg, gt: sn.instance_matching_simple(gt, seg), 4),
        ("adapted_rand_oracle", sn.adapted_rand_oracle, 4),
        ("compute_instance_metrics", _metrics_via_evaluation, 4),
        # The oracle segmentation itself is one uint32 volume.
        ("oracle_merge_segmentation", oracle_merge_segmentation, 6),
    ],
)
def test_no_volume_sized_scratch(name, function, budget, monkeypatch):
    """Scratch memory stays below one copy of a label volume (``budget`` bytes per voxel)."""
    seg, gt = _big_pair()
    function(seg[:2], gt[:2])  # imports and caches are not what is measured
    # Scaled down with the volume, as the defaults are sized for full volumes.
    monkeypatch.setattr(sn, "_COUNT_PIECE_VOXELS", 1 << 12)
    monkeypatch.setattr(sn, "_COUNT_PENDING_PAIRS", 1 << 10)
    monkeypatch.setattr(sn, "_DENSE_COUNT_VOXELS", 1 << 12)
    monkeypatch.setattr(oracle, "_RELABEL_PIECE_VOXELS", 1 << 12, raising=False)
    peak = _peak_bytes(lambda: function(seg, gt))
    assert peak < budget * seg.size, f"{name}: peak {peak / seg.size:.1f} bytes per voxel"


def test_evaluation_scores_native_and_float_labels():
    seg, gt = _big_pair()
    expected = _old_instance_matching(gt, seg)
    assert expected["tp"] > 0 and expected["fp"] > 0
    for pred in (seg, seg.astype(np.float32)):
        metrics = _metrics_via_evaluation(pred, gt)
        assert metrics["instance_accuracy"] == expected["accuracy"]
        assert (
            metrics["instance_accuracy_detail"]
            == _old_instance_matching_simple(gt, seg)["accuracy"]
        )
