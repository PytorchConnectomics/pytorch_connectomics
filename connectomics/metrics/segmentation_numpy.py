from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from connectomics.utils.label_overlap import compute_label_overlap

if TYPE_CHECKING:
    from pytc_bench.metrics.rand import adapted_rand as adapted_rand

matching_criteria = {}

__all__ = [
    "adapted_rand",
    "adapted_rand_and_voi",
    "voi",
    "instance_matching",
    "instance_matching_simple",
    "matching_criteria",
]


def adapted_rand_oracle(seg, gt, gt_ids=None):
    """Efficiently compute per-GT-segment oracle ARE by incremental update.

    For each GT segment, computes the ARE that would result from perfectly
    predicting that segment (``pred[gt == g_id] = unique_id``) while
    keeping everything else unchanged.

    Builds the (gt, seg) voxel-count table once (slab-wise, see ``_gt_seg_counts``),
    then for each GT segment updates only the affected row — O(nnz_in_row) per GT
    instead of O(volume). Squares are taken in float64, as in ``adapted_rand``.

    Parameters
    ----------
    seg : np.ndarray
        Predicted segmentation.
    gt : np.ndarray, same shape as seg
        Ground-truth segmentation.
    gt_ids : array-like, optional
        GT segment IDs to evaluate.  If None, uses all non-zero GT IDs.

    Returns
    -------
    list of (gt_id, are_oracle, delta_are)
        Sorted by delta_are descending (most impactful first).
        ``delta_are = are_baseline - are_oracle`` (positive = improvement).
    """
    gt_labels, seg_labels, counts, n = _gt_seg_counts(seg, gt)

    # Baseline quantities (exclude GT background). One row per GT segment: a_i is its
    # size and c its overlap with pred background; its overlaps with pred segments are
    # b_counts[row_start[i]:row_start[i + 1]], in pred columns b_cols, ordered by pred ID.
    foreground = gt_labels != 0
    gt_labels, seg_labels = gt_labels[foreground], seg_labels[foreground]
    counts = counts[foreground].astype(np.float64)
    labeled = seg_labels != 0
    unique_gt, row = np.unique(gt_labels, return_inverse=True)

    a_i = np.bincount(row, weights=counts, minlength=len(unique_gt))  # GT row sums
    c = np.bincount(row[~labeled], weights=counts[~labeled], minlength=len(unique_gt))
    b_cols = np.unique(seg_labels[labeled], return_inverse=True)[1]
    b_counts = counts[labeled]
    b_i = np.bincount(b_cols, weights=b_counts)  # pred col sums (excl bg)
    row_start = np.searchsorted(row[labeled], np.arange(len(unique_gt) + 1))

    sum_c = np.sum(c)
    sumA = np.sum(a_i * a_i)
    sumB = np.sum(b_i * b_i) + sum_c / n
    sumAB = np.sum(b_counts * b_counts) + sum_c / n

    prec_base = sumAB / sumB if sumB > 0 else 0
    rec_base = sumAB / sumA if sumA > 0 else 0
    f_base = (
        2.0 * prec_base * rec_base / (prec_base + rec_base) if (prec_base + rec_base) > 0 else 0
    )
    are_base = 1.0 - f_base

    row_of = {g_id: row_idx for row_idx, g_id in enumerate(unique_gt.tolist())}
    if gt_ids is None:
        gt_ids = unique_gt
    else:
        gt_ids = np.asarray(gt_ids)

    results = []
    for g_id in gt_ids:
        g_id = int(g_id)
        row_idx = row_of.get(g_id)  # background and absent IDs have no row
        if row_idx is None:
            continue

        # Current row entries in b (pred labels excl bg)
        row_entries = slice(row_start[row_idx], row_start[row_idx + 1])
        row_data = b_counts[row_entries].tolist()  # nonzero values

        g_size = a_i[row_idx]  # total voxels in this GT segment

        # Old contributions from this row to sumAB and sumB
        old_pij_sq = np.sum(b_counts[row_entries] * b_counts[row_entries])
        old_c_val = c[row_idx]

        # Old b_i contributions for affected pred columns
        old_bi_affected = b_i[b_cols[row_entries]].tolist()

        # --- After oracle fix: row becomes [0, ..., 0, g_size] at new column ---
        # sumA is unchanged (row sum = g_size, same as before)

        # sumAB change:
        #   remove old: sum(p_ij^2) for this row + old_c/n
        #   add new: g_size^2 (single entry) + 0/n (no bg overlap)
        new_sumAB = sumAB - old_pij_sq - old_c_val / n + g_size * g_size

        # sumB change:
        #   affected old columns: b_i[col] decreases by row_data[j]
        #   new column: b_i[new] = g_size
        #   remove old_c contribution, add 0 (oracle has no bg)
        new_sumB = sumB - old_c_val / n
        # Update affected columns
        for val, old_bi in zip(row_data, old_bi_affected):
            new_bi = old_bi - val
            new_sumB = new_sumB - old_bi * old_bi + new_bi * new_bi
        # Add new column
        new_sumB = new_sumB + g_size * g_size

        prec = new_sumAB / new_sumB if new_sumB > 0 else 0
        rec = new_sumAB / sumA if sumA > 0 else 0
        f = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        are_oracle = 1.0 - f
        delta = are_base - are_oracle

        results.append((g_id, are_oracle, delta))

    results.sort(key=lambda x: -x[2])
    return results, are_base


def __getattr__(name: str):
    if name == "adapted_rand":
        from pytc_bench.metrics.rand import adapted_rand as _adapted_rand

        globals()["adapted_rand"] = _adapted_rand
        return _adapted_rand
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Voxels compared at once, and run records held before they are summed. Together they
# bound the scratch memory of _gt_seg_counts whatever the volume size.
_COUNT_PIECE_VOXELS = 1 << 21
_COUNT_PENDING_PAIRS = 1 << 21
# Volumes up to this size are counted in one dense pass with 16 bytes of scratch per voxel.
_DENSE_COUNT_VOXELS = 1 << 23


def _label_slab(labels):
    """One axis-0 slab as a flat array; a non-integer dtype is truncated to int64."""
    labels = np.asarray(labels)
    if not np.issubdtype(labels.dtype, np.integer):
        labels = labels.astype(np.int64)
    return labels.reshape(-1)


def _sum_label_pairs(gt_ids, seg_ids, counts):
    """Sum ``counts`` over equal (gt, seg) pairs; the result is sorted by (gt, seg)."""
    unique_gt, gt_index = np.unique(gt_ids, return_inverse=True)
    unique_seg, seg_index = np.unique(seg_ids, return_inverse=True)
    key = gt_index.astype(np.int64) * len(unique_seg) + seg_index
    order = np.argsort(key)
    key = key[order]
    first = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
    key = key[first]
    return (
        unique_gt[key // len(unique_seg)],
        unique_seg[key % len(unique_seg)],
        np.add.reduceat(counts[order], first),
    )


def _gt_seg_counts(seg, gt):
    """Voxel counts per (gt label, seg label) pair, and the voxel count.

    Returns ``(gt_ids, seg_ids, counts, n)``: one entry per label pair that occurs, in
    the label dtype of each input, with int64 ``counts`` summing to ``n``. The volumes
    are read in slabs along axis 0 and each slab is reduced to runs of equal label
    pairs, so no per-voxel array of the whole volume is made and large or sparse label
    IDs cost nothing.
    """
    if seg.shape != gt.shape:
        raise ValueError(
            f"seg and gt must have the same shape. Got seg.shape={seg.shape}, gt.shape={gt.shape}"
        )
    if gt.ndim == 0:
        seg, gt = seg.reshape(1), gt.reshape(1)
    n = int(np.prod(gt.shape, dtype=np.int64))
    if n == 0:
        raise ValueError("seg and gt must not be empty.")

    if (
        isinstance(gt, np.ndarray)
        and isinstance(seg, np.ndarray)
        and np.issubdtype(gt.dtype, np.integer)
        and np.issubdtype(seg.dtype, np.integer)
        and n <= _DENSE_COUNT_VOXELS
    ):
        gt_min = int(gt.min())
        seg_min = int(seg.min())
        if gt_min < 0 or seg_min < 0:
            raise ValueError("seg and gt labels must be non-negative.")
        nx = 1 + int(gt.max())
        ny = 1 + int(seg.max())
        if nx * ny <= (1 << 20):
            flat_idx = gt.reshape(-1).astype(np.int64, copy=False) * ny + seg.reshape(-1).astype(
                np.int64, copy=False
            )
            counts = np.bincount(flat_idx, minlength=nx * ny)
            nz = np.flatnonzero(counts)
            return (
                (nz // ny).astype(gt.dtype, copy=False),
                (nz % ny).astype(seg.dtype, copy=False),
                counts[nz].astype(np.int64, copy=False),
                n,
            )

    piece = _COUNT_PIECE_VOXELS
    slab_depth = max(1, piece // (n // gt.shape[0]))
    pending = []
    n_pending = 0
    pending_limit = _COUNT_PENDING_PAIRS
    for z in range(0, gt.shape[0], slab_depth):
        # segA is truth, segB is query
        slab_A = _label_slab(gt[z : z + slab_depth])
        slab_B = _label_slab(seg[z : z + slab_depth])
        for i in range(0, slab_A.size, piece):
            segA = slab_A[i : i + piece]
            segB = slab_B[i : i + piece]
            change = segA[1:] != segA[:-1]
            change |= segB[1:] != segB[:-1]
            starts = np.concatenate(([0], np.flatnonzero(change) + 1))
            pending.append((segA[starts], segB[starts], np.diff(starts, append=segA.size)))
            n_pending += starts.size
        if n_pending > pending_limit:
            pending = [_sum_label_pairs(*map(np.concatenate, zip(*pending)))]
            n_pending = pending[0][0].size
            pending_limit = max(pending_limit, 2 * n_pending)

    gt_ids, seg_ids, counts = _sum_label_pairs(*map(np.concatenate, zip(*pending)))
    if gt_ids.min() < 0 or seg_ids.min() < 0:
        raise ValueError("seg and gt labels must be non-negative.")
    return gt_ids, seg_ids, counts, n


def _adapted_rand_from_counts(gt_ids, seg_ids, counts, n):
    """Adapted Rand error, precision and recall from the (gt, seg) voxel-count table.

    Ground-truth label 0 is excluded. Voxels of the remaining ground truth that fall on
    seg label 0 count in the ground-truth sizes and add ``sum / n`` to both the seg and
    the overlap term. Squares are taken in float64: an int64 count above 3.04e9 wraps.
    """
    foreground = gt_ids != 0
    gt_ids, seg_ids = gt_ids[foreground], seg_ids[foreground]
    counts = counts[foreground].astype(np.float64)
    labeled = seg_ids != 0

    a_i = np.bincount(np.unique(gt_ids, return_inverse=True)[1], weights=counts)
    b_i = np.bincount(np.unique(seg_ids[labeled], return_inverse=True)[1], weights=counts[labeled])
    c = np.sum(counts[~labeled]) / n

    sumA = np.sum(a_i * a_i)
    sumB = np.sum(b_i * b_i) + c
    sumAB = np.sum(counts[labeled] * counts[labeled]) + c

    precision = sumAB / sumB
    recall = sumAB / sumA

    fScore = 2.0 * precision * recall / (precision + recall)
    are = 1.0 - fScore
    return are, precision, recall


def _voi_from_counts(gt_ids, seg_ids, counts, ignore_seg, ignore_gt):
    """VOI ``(split, merge)`` from the (gt, seg) voxel-count table."""
    # Counts already contain just the nonzero cells. For each cell n_ij,
    # H(X|Y) contributes n_ij/N * log2(n_j/n_ij), and vice versa.
    keep = ~(np.isin(seg_ids, ignore_seg) | np.isin(gt_ids, ignore_gt))
    mass = counts[keep].astype(np.float64)
    if not mass.size:
        return 0.0, 0.0
    total = mass.sum()

    def conditional_entropy(labels):
        _, index = np.unique(labels[keep], return_inverse=True)
        marginal = np.bincount(index, weights=mass)
        return np.sum(mass * np.log2(marginal[index] / mass)) / total

    return conditional_entropy(gt_ids), conditional_entropy(seg_ids)


def adapted_rand_and_voi(seg, gt):
    """Adapted Rand and VOI from one label-overlap table.

    Building the table is the cost of both metrics on a large volume, so compute it once
    when both are wanted. Returns ``(are, precision, recall, voi_split, voi_merge)``,
    equal to ``adapted_rand(seg, gt, all_stats=True)`` and ``voi(seg, gt)``.
    """
    gt_ids, seg_ids, counts, n = _gt_seg_counts(seg, gt)
    are, precision, recall = _adapted_rand_from_counts(gt_ids, seg_ids, counts, n)
    # voi() ignores ground-truth background only.
    split, merge = _voi_from_counts(gt_ids, seg_ids, counts, [], [0])
    return are, precision, recall, split, merge


# Evaluation code courtesy of Juan Nunez-Iglesias, taken from
# https://github.com/janelia-flyem/gala/blob/master/gala/evaluate.py


def voi(reconstruction, groundtruth, ignore_reconstruction=None, ignore_groundtruth=None):
    """Return the conditional entropies of the variation of information metric. [1]

    Let X be a reconstruction, and Y a ground truth labelling. The variation of
    information between the two is the sum of two conditional entropies:

        VI(X, Y) = H(X|Y) + H(Y|X).

    The first one, H(X|Y), is a measure of oversegmentation, the second one,
    H(Y|X), a measure of undersegmentation. These measures are referred to as
    the variation of information split or merge error, respectively.

    Parameters
    ----------
    seg : np.ndarray, int type, arbitrary shape
        A candidate segmentation.
    gt : np.ndarray, int type, same shape as `seg`
        The ground truth segmentation.
    ignore_seg, ignore_gt : list of int, optional
        Any points having a label in this list are ignored in the evaluation.
        By default, only the label 0 in the ground truth will be ignored.

    Returns
    -------
    (split, merge) : float
        The variation of information split and merge error, i.e., H(X|Y) and H(Y|X)

    References
    ----------
    [1] Meila, M. (2007). Comparing clusterings - an information based
    distance. Journal of Multivariate Analysis 98, 873-895.
    """
    if ignore_reconstruction is None:
        ignore_reconstruction = []
    if ignore_groundtruth is None:
        ignore_groundtruth = [0]
    gt_ids, seg_ids, counts, _ = _gt_seg_counts(reconstruction, groundtruth)
    return _voi_from_counts(gt_ids, seg_ids, counts, ignore_reconstruction, ignore_groundtruth)


def split_vi(x, y=None, ignore_x=None, ignore_y=None):
    """Return the symmetric conditional entropies associated with the VI.

    The variation of information is defined as VI(X,Y) = H(X|Y) + H(Y|X).
    If Y is the ground-truth segmentation, then H(Y|X) can be interpreted
    as the amount of under-segmentation of Y and H(X|Y) is then the amount
    of over-segmentation.  In other words, a perfect over-segmentation
    will have H(Y|X)=0 and a perfect under-segmentation will have H(X|Y)=0.

    If y is None, x is assumed to be a contingency table.

    Parameters
    ----------
    x : np.ndarray
        Label field (int type) or contingency table (float). `x` is
        interpreted as a contingency table (summing to 1.0) if and only if `y`
        is not provided.
    y : np.ndarray of int, same shape as x, optional
        A label field to compare to `x`.
    ignore_x, ignore_y : list of int, optional
        Any points having a label in this list are ignored in the evaluation.
        Ignore 0-labeled points by default.

    Returns
    -------
    sv : np.ndarray of float, shape (2,)
        The conditional entropies of Y|X and X|Y.

    See Also
    --------
    vi
    """
    if ignore_x is None:
        ignore_x = [0]
    if ignore_y is None:
        ignore_y = [0]
    _, _, _, hxgy, hygx, _, _ = vi_tables(x, y, ignore_x, ignore_y)
    # false merges, false splits
    return np.array([hygx.sum(), hxgy.sum()])


def vi_tables(x, y=None, ignore_x=None, ignore_y=None):
    """Return probability tables used for calculating VI.

    If y is None, x is assumed to be a contingency table.

    Parameters
    ----------
    x, y : np.ndarray
        Either x and y are provided as equal-shaped np.ndarray label fields
        (int type), or y is not provided and x is a contingency table
        (sparse.csc_matrix) that may or may not sum to 1.
    ignore_x, ignore_y : list of int, optional
        Rows and columns (respectively) to ignore in the contingency table.
        These are labels that are not counted when evaluating VI.

    Returns
    -------
    pxy : sparse.csc_matrix of float
        The normalized contingency table.
    px, py, hxgy, hygx, lpygx, lpxgy : np.ndarray of float
        The proportions of each label in `x` and `y` (`px`, `py`), the
        per-segment conditional entropies of `x` given `y` and vice-versa, the
        per-segment conditional probability p log p.
    """
    if ignore_x is None:
        ignore_x = [0]
    if ignore_y is None:
        ignore_y = [0]
    if y is not None:
        pxy = contingency_table(x, y, ignore_x, ignore_y)
    else:
        cont = x
        total = float(cont.sum())
        # normalize, since it is an identity op if already done
        pxy = cont / total

    # Calculate probabilities
    px = np.array(pxy.sum(axis=1)).ravel()
    py = np.array(pxy.sum(axis=0)).ravel()
    # Remove zero rows/cols
    nzx = px.nonzero()[0]
    nzy = py.nonzero()[0]
    nzpx = px[nzx]
    nzpy = py[nzy]
    nzpxy = pxy[nzx, :][:, nzy]

    # Calculate log conditional probabilities and entropies
    lpygx = np.zeros(np.shape(px))
    lpygx[nzx] = xlogx(divide_rows(nzpxy, nzpx)).sum(axis=1).ravel()
    # \sum_x{p_{y|x} \log{p_{y|x}}}
    hygx = -(px * lpygx)  # \sum_x{p_x H(Y|X=x)} = H(Y|X)

    lpxgy = np.zeros(np.shape(py))
    lpxgy[nzy] = xlogx(divide_columns(nzpxy, nzpy)).sum(axis=0).ravel()
    hxgy = -(py * lpxgy)

    return [pxy] + list(map(np.asarray, [px, py, hxgy, hygx, lpygx, lpxgy]))


def contingency_table(seg, gt, ignore_seg=None, ignore_gt=None, norm=True):
    """Return the contingency table for all regions in matched segmentations.

    Parameters
    ----------
    seg : np.ndarray, int type, arbitrary shape
        A candidate segmentation.
    gt : np.ndarray, int type, same shape as `seg`
        The ground truth segmentation.
    ignore_seg : list of int, optional
        Values to ignore in `seg`. Voxels in `seg` having a value in this list
        will not contribute to the contingency table. (default: [0])
    ignore_gt : list of int, optional
        Values to ignore in `gt`. Voxels in `gt` having a value in this list
        will not contribute to the contingency table. (default: [0])
    norm : bool, optional
        Whether to normalize the table so that it sums to 1.

    Returns
    -------
    cont : scipy.sparse.csc_matrix
        A contingency table. `cont[i, j]` will equal the number of voxels
        labeled `i` in `seg` and `j` in `gt`. (Or the proportion of such voxels
        if `norm=True`.)
    """
    import scipy.sparse as sparse

    if ignore_seg is None:
        ignore_seg = [0]
    if ignore_gt is None:
        ignore_gt = [0]
    segr = seg.ravel()
    gtr = gt.ravel()
    data = np.ones(len(gtr))
    ignored = np.isin(segr, ignore_seg) | np.isin(gtr, ignore_gt)
    data[ignored] = 0
    cont = sparse.coo_matrix((data, (segr, gtr))).tocsc()
    if norm:
        cont /= float(cont.sum())
    return cont


def divide_columns(matrix, row, in_place=False):
    """Divide each column of `matrix` by the corresponding element in `row`.

    The result is as follows: out[i, j] = matrix[i, j] / row[j]

    Parameters
    ----------
    matrix : np.ndarray, scipy.sparse.csc_matrix or csr_matrix, shape (M, N)
        The input matrix.
    column : a 1D np.ndarray, shape (N,)
        The row dividing `matrix`.
    in_place : bool (optional, default False)
        Do the computation in-place.

    Returns
    -------
    out : same type as `matrix`
        The result of the row-wise division.
    """
    import scipy.sparse as sparse

    if in_place:
        out = matrix
    else:
        out = matrix.copy()
    if isinstance(out, (sparse.csc_matrix, sparse.csr_matrix)):
        if isinstance(out, sparse.csc_matrix):
            convert_to_csc = True
            out = out.tocsr()
        else:
            convert_to_csc = False
        row_repeated = np.take(row, out.indices)
        nz = out.data.nonzero()
        out.data[nz] /= row_repeated[nz]
        if convert_to_csc:
            out = out.tocsc()
    else:
        out /= row[np.newaxis, :]
    return out


def divide_rows(matrix, column, in_place=False):
    """Divide each row of `matrix` by the corresponding element in `column`.

    The result is as follows: out[i, j] = matrix[i, j] / column[i]

    Parameters
    ----------
    matrix : np.ndarray, scipy.sparse.csc_matrix or csr_matrix, shape (M, N)
        The input matrix.
    column : a 1D np.ndarray, shape (M,)
        The column dividing `matrix`.
    in_place : bool (optional, default False)
        Do the computation in-place.

    Returns
    -------
    out : same type as `matrix`
        The result of the row-wise division.
    """
    import scipy.sparse as sparse

    if in_place:
        out = matrix
    else:
        out = matrix.copy()
    if isinstance(out, (sparse.csc_matrix, sparse.csr_matrix)):
        if isinstance(out, sparse.csr_matrix):
            convert_to_csr = True
            out = out.tocsc()
        else:
            convert_to_csr = False
        column_repeated = np.take(column, out.indices)
        nz = out.data.nonzero()
        out.data[nz] /= column_repeated[nz]
        if convert_to_csr:
            out = out.tocsr()
    else:
        out /= column[:, np.newaxis]
    return out


def xlogx(x, out=None, in_place=False):
    """Compute x * log_2(x).

    We define 0 * log_2(0) = 0

    Parameters
    ----------
    x : np.ndarray or scipy.sparse.csc_matrix or csr_matrix
        The input array.
    out : same type as x (optional)
        If provided, use this array/matrix for the result.
    in_place : bool (optional, default False)
        Operate directly on x.

    Returns
    -------
    y : same type as x
        Result of x * log_2(x).
    """
    import scipy.sparse as sparse

    if in_place:
        y = x
    elif out is None:
        y = x.copy()
    else:
        y = out
    if type(y) in [sparse.csc_matrix, sparse.csr_matrix]:
        z = y.data
    else:
        z = y
    nz = z.nonzero()
    z[nz] *= np.log2(z[nz])
    return y


# Code modified from https://github.com/stardist/stardist


# Copied from https://github.com/CSBDeep/CSBDeep/blob/master/csbdeep/utils/utils.py
def _raise(e):
    if isinstance(e, BaseException):
        raise e
    else:
        raise ValueError(e)


def label_are_sequential(y):
    """returns true if y has only sequential labels from 1..."""
    labels = np.unique(y)
    return (set(labels) - {0}) == set(range(1, 1 + labels.max()))


def is_array_of_integers(y):
    return isinstance(y, np.ndarray) and np.issubdtype(y.dtype, np.integer)


def _check_label_array(y, name=None, check_sequential=False):
    err = ValueError(
        "{label} must be an array of {integers}.".format(
            label="labels" if name is None else name,
            integers=("sequential " if check_sequential else "") + "non-negative integers",
        )
    )
    is_array_of_integers(y) or _raise(err)
    if len(y) == 0:
        return True
    if check_sequential:
        label_are_sequential(y) or _raise(err)
    else:
        y.min() >= 0 or _raise(err)
    return True


def label_overlap(x, y, check=True):
    if check:
        _check_label_array(x, "x", True)
        _check_label_array(y, "y", True)
        x.shape == y.shape or _raise(ValueError("x and y must have the same shape"))
    return compute_label_overlap(x, y)


def _safe_divide(x, y, eps=1e-10):
    """computes a safe divide which returns 0 if y is zero"""
    if np.isscalar(x) and np.isscalar(y):
        return x / y if np.abs(y) > eps else 0.0
    else:
        out = np.zeros(np.broadcast(x, y).shape, np.float32)
        np.divide(x, y, out=out, where=np.abs(y) > eps)
        return out


def intersection_over_union(overlap):
    _check_label_array(overlap, "overlap")
    if np.sum(overlap) == 0:
        return overlap
    n_pixels_pred = np.sum(overlap, axis=0, keepdims=True)
    n_pixels_true = np.sum(overlap, axis=1, keepdims=True)
    return _safe_divide(overlap, (n_pixels_pred + n_pixels_true - overlap))


matching_criteria["iou"] = intersection_over_union


def intersection_over_true(overlap):
    _check_label_array(overlap, "overlap")
    if np.sum(overlap) == 0:
        return overlap
    n_pixels_true = np.sum(overlap, axis=1, keepdims=True)
    return _safe_divide(overlap, n_pixels_true)


matching_criteria["iot"] = intersection_over_true


def intersection_over_pred(overlap):
    _check_label_array(overlap, "overlap")
    if np.sum(overlap) == 0:
        return overlap
    n_pixels_pred = np.sum(overlap, axis=0, keepdims=True)
    return _safe_divide(overlap, n_pixels_pred)


matching_criteria["iop"] = intersection_over_pred


def _matching_scores(y_true, y_pred, criterion):
    """Matching scores of the object pairs that overlap, from the voxel-count table.

    Returns ``(true_ids, pred_ids, rows, cols, scores)``: the sorted non-zero labels of
    each input and, per overlapping (true, pred) object pair in (row, col) order, its
    indices into them and its float32 score. Every other pair scores 0. These are the
    non-zero entries of ``matching_criteria[criterion](overlap)[1:, 1:]`` on the
    sequentially relabeled volumes, without relabeling or a dense table.
    """
    gt_ids, seg_ids, counts, _ = _gt_seg_counts(y_pred, y_true)
    counts = counts.astype(np.float64)
    true_ids, rows = np.unique(gt_ids, return_inverse=True)
    pred_ids, cols = np.unique(seg_ids, return_inverse=True)
    n_pixels_true = np.bincount(rows, weights=counts)[rows]
    n_pixels_pred = np.bincount(cols, weights=counts)[cols]
    denominator = {
        "iou": n_pixels_pred + n_pixels_true - counts,
        "iot": n_pixels_true,
        "iop": n_pixels_pred,
    }[criterion]
    scores = _safe_divide(counts, denominator)

    # ignoring background
    foreground = (gt_ids != 0) & (seg_ids != 0)
    true_bg, pred_bg = int(true_ids[0] == 0), int(pred_ids[0] == 0)
    return (
        true_ids[true_bg:],
        pred_ids[pred_bg:],
        rows[foreground] - true_bg,
        cols[foreground] - pred_bg,
        scores[foreground],
    )


def precision(tp, fp, fn):
    return tp / (tp + fp) if tp > 0 else 0


def recall(tp, fp, fn):
    return tp / (tp + fn) if tp > 0 else 0


def accuracy(tp, fp, fn):
    # also known as "average precision" (?)
    # -> https://www.kaggle.com/c/data-science-bowl-2018#evaluation
    return tp / (tp + fp + fn) if tp > 0 else 0


def f1(tp, fp, fn):
    # also known as "dice coefficient"
    return (2 * tp) / (2 * tp + fp + fn) if tp > 0 else 0


def instance_matching(y_true, y_pred, thresh=0.5, criterion="iou", report_matches=False):
    """Calculate detection/instance segmentation metrics between ground truth and predictions.

    Currently, the following metrics are implemented:
        'fp', 'tp', 'fn', 'precision', 'recall', 'accuracy', 'f1',
        'criterion', 'thresh', 'n_true', 'n_pred', 'mean_true_score',
        'mean_matched_score', 'panoptic_quality'

    Corresponding objects of y_true and y_pred are counted as true positives (tp),
    false positives (fp), and false negatives (fn) when their intersection over
    union (IoU) >= thresh (for criterion='iou', which can be changed)

    * mean_matched_score is the mean IoUs of matched true positives
    * mean_true_score is the mean IoUs of matched true positives but normalized
      by the total number of GT objects
    * panoptic_quality defined as in Eq. 1 of Kirillov et al. "Panoptic Segmentation",
      CVPR 2019

    Parameters
    ----------
    y_true: ndarray
        ground truth label image (integer valued)
    y_pred: ndarray
        predicted label image (integer valued)
    thresh: float
        threshold for matching criterion (default 0.5)
    criterion: string
        matching criterion (default IoU)
    report_matches: bool
        if True, additionally calculate matched_pairs and matched_scores
        (returns gt-pred pairs even when scores are below 'thresh')

    Returns
    -------
    Matching object with different metrics as attributes

    Examples
    --------
    >>> y_true = np.zeros((100,100), np.uint16)
    >>> y_true[10:20,10:20] = 1
    >>> y_pred = np.roll(y_true,5,axis = 0)

    >>> stats = instance_matching(y_true, y_pred)
    >>> print(stats)
    Matching(criterion='iou', thresh=0.5, fp=1, tp=0, fn=1, precision=0,
             recall=0, accuracy=0, f1=0, n_true=1, n_pred=1,
             mean_true_score=0.0, mean_matched_score=0.0, panoptic_quality=0.0)

    """
    from scipy.optimize import linear_sum_assignment

    _check_label_array(y_true, "y_true")
    _check_label_array(y_pred, "y_pred")
    y_true.shape == y_pred.shape or _raise(
        ValueError(f"y_true ({y_true.shape}) and y_pred ({y_pred.shape}) have different shapes")
    )
    criterion in matching_criteria or _raise(
        ValueError(f"Matching criterion '{criterion}' not supported.")
    )
    if thresh is None:
        thresh = 0
    thresh = float(thresh) if np.isscalar(thresh) else map(float, thresh)

    true_ids, pred_ids, rows, cols, pair_scores = _matching_scores(y_true, y_pred, criterion)
    n_true, n_pred = len(true_ids), len(pred_ids)
    n_matched = min(n_true, n_pred)

    def _single(thr):
        ok = pair_scores >= thr
        # whether a pair without overlap (score 0) passes the threshold too
        zero_ok = bool((np.zeros(1, np.float32) >= thr)[0])
        not_trivial = n_matched > 0 and (zero_ok or bool(ok.any()))
        ok_rows, ok_cols = rows[ok], cols[ok]
        if (
            not (report_matches or zero_ok)
            and np.unique(ok_rows).size == ok_rows.size
            and np.unique(ok_cols).size == ok_cols.size
        ):
            # No object is in two passing pairs, so the passing pairs are the matched
            # pairs of every optimal matching below: one pair less costs 1, more than
            # the scores can win back. No (n_true, n_pred) table is needed.
            # Match the dense assignment branch, including NumPy scalar types.
            tp = np.count_nonzero(ok) if not_trivial else 0
            # the score sum over all matched objects (tp)
            sum_matched_score = np.sum(pair_scores[ok]) if tp else 0.0
        elif not_trivial:
            scores = np.zeros((n_true, n_pred), np.float32)
            scores[rows, cols] = pair_scores
            # compute optimal matching with scores as tie-breaker
            costs = -(scores >= thr).astype(float) - scores / (2 * n_matched)
            true_ind, pred_ind = linear_sum_assignment(costs)
            assert n_matched == len(true_ind) == len(pred_ind)
            match_ok = scores[true_ind, pred_ind] >= thr
            tp = np.count_nonzero(match_ok)
            sum_matched_score = np.sum(scores[true_ind, pred_ind][match_ok])
        else:
            tp = 0
            sum_matched_score = 0.0
        fp = n_pred - tp
        fn = n_true - tp

        # the score average over all matched objects (tp)
        mean_matched_score = _safe_divide(sum_matched_score, tp)
        # the score average over all gt/true objects
        mean_true_score = _safe_divide(sum_matched_score, n_true)
        panoptic_quality = _safe_divide(sum_matched_score, tp + fp / 2 + fn / 2)

        stats_dict = {
            "criterion": criterion,
            "thresh": thr,
            "fp": fp,
            "tp": tp,
            "fn": fn,
            "precision": precision(tp, fp, fn),
            "recall": recall(tp, fp, fn),
            "accuracy": accuracy(tp, fp, fn),
            "f1": f1(tp, fp, fn),
            "n_true": n_true,
            "n_pred": n_pred,
            "mean_true_score": mean_true_score,
            "mean_matched_score": mean_matched_score,
            "panoptic_quality": panoptic_quality,
        }
        if bool(report_matches):
            if not_trivial:
                stats_dict.update(
                    # int() to be json serializable
                    matched_pairs=tuple(
                        (int(true_ids[i]), int(pred_ids[j])) for i, j in zip(true_ind, pred_ind)
                    ),
                    matched_scores=tuple(scores[true_ind, pred_ind]),
                    matched_tps=tuple(map(int, np.flatnonzero(match_ok))),
                    # index 0 is the background, as in a sequential relabeling
                    pred_ids=(pred_ids.dtype.type(0), *pred_ids),
                    gt_ids=(true_ids.dtype.type(0), *true_ids),
                )
            else:
                stats_dict.update(
                    matched_pairs=(),
                    matched_scores=(),
                    matched_tps=(),
                    pred_ids=(),
                    gt_ids=(),
                )
        return stats_dict

    return _single(thresh) if np.isscalar(thresh) else tuple(map(_single, thresh))


def instance_matching_simple(y_true, y_pred, thresh=0.5, criterion="iou"):
    """Calculate relaxed instance segmentation metrics without Hungarian matching.

    WARNING: This is a RELAXED metric for debugging/analysis only, NOT for benchmark ranking.
    Unlike instance_matching(), this does NOT use optimal bipartite matching (Hungarian algorithm).
    Instead, it simply counts all (GT, Pred) pairs with IoU >= threshold as true positives.

    This metric is useful for:
    - Quick debugging and sanity checks
    - Understanding raw overlap statistics
    - Comparing with strict Hungarian-based metrics

    Metrics computed:
        'tp', 'fp', 'fn', 'precision', 'recall', 'accuracy', 'f1',
        'criterion', 'thresh', 'n_true', 'n_pred'

    Parameters
    ----------
    y_true: ndarray
        ground truth label image (integer valued)
    y_pred: ndarray
        predicted label image (integer valued)
    thresh: float
        threshold for matching criterion (default 0.5)
    criterion: string
        matching criterion (default 'iou')

    Returns
    -------
    Dictionary with metrics (tp, fp, fn, precision, recall, accuracy, f1, etc.)

    Examples
    --------
    >>> y_true = np.zeros((100,100), np.uint16)
    >>> y_true[10:20,10:20] = 1
    >>> y_pred = np.roll(y_true, 5, axis=0)
    >>> stats = instance_matching_simple(y_true, y_pred)
    >>> print(f"Accuracy: {stats['accuracy']:.3f}")
    """
    _check_label_array(y_true, "y_true")
    _check_label_array(y_pred, "y_pred")
    y_true.shape == y_pred.shape or _raise(
        ValueError(f"y_true ({y_true.shape}) and y_pred ({y_pred.shape}) have different shapes")
    )
    criterion in matching_criteria or _raise(
        ValueError(f"Matching criterion '{criterion}' not supported.")
    )

    thresh = float(thresh)

    true_ids, pred_ids, _, _, pair_scores = _matching_scores(y_true, y_pred, criterion)
    n_true, n_pred = len(true_ids), len(pred_ids)

    # Simple counting: any pair with IoU >= thresh counts as TP
    # No Hungarian matching - just count all pairs above threshold
    if (np.zeros(1, np.float32) >= thresh)[0]:
        # pairs without overlap score 0 and pass too
        tp = np.intp(n_true * n_pred)
    else:
        tp = np.sum(pair_scores >= thresh)
    fp = n_pred - tp
    fn = n_true - tp

    stats_dict = {
        "criterion": criterion,
        "thresh": thresh,
        "fp": fp,
        "tp": tp,
        "fn": fn,
        "precision": precision(tp, fp, fn),
        "recall": recall(tp, fp, fn),
        "accuracy": accuracy(tp, fp, fn),
        "f1": f1(tp, fp, fn),
        "n_true": n_true,
        "n_pred": n_pred,
    }

    return stats_dict
