from __future__ import annotations

import itertools
from typing import Optional, Tuple, Union

import cc3d
import numpy as np

__all__ = [
    "bbox_ND",
    "bbox_relax",
    "crop_ND",
    "replace_ND",
    "compute_bbox_all",
    "seg_stats",
    "apply_lut",
    "merge_id",
]


def merge_id(id1: np.ndarray, id2: np.ndarray) -> np.ndarray:
    """Compute canonical min-ID connected-component LUT for segment merge pairs.

    Drop-in replacement for ``waterz.merge_id`` backed by SciPy's compiled
    ``csgraph.connected_components`` (no ``waterz`` C++ build required).
    Returns a 1D ``uint64`` array ``lut`` of length ``max(id1, id2) + 1`` where
    ``lut[v]`` is the smallest segment ID in ``v``'s connected component.
    """
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    u = np.asarray(id1).ravel()
    v = np.asarray(id2).ravel()
    if u.size != v.size:
        raise ValueError(f"id1 and id2 must have equal length, got {u.size} vs {v.size}")
    if u.size == 0:
        return np.zeros(0, dtype=np.uint64)
    if (u.dtype.kind == "i" and int(u.min()) < 0) or (v.dtype.kind == "i" and int(v.min()) < 0):
        raise ValueError("merge_id expects non-negative segment IDs")
    max_id = max(int(u.max()), int(v.max()))
    if max_id > np.iinfo(np.int64).max:
        raise OverflowError(f"merge_id max label {max_id} exceeds int64 range")
    u64 = u.astype(np.int64, copy=False)
    v64 = v.astype(np.int64, copy=False)
    n_nodes = max_id + 1
    if n_nodes <= max(8 * u64.size, 65536):
        g = sparse.coo_matrix(
            (np.ones(u64.size, dtype=np.int8), (u64, v64)), shape=(n_nodes, n_nodes)
        )
        n_comp, labels = connected_components(g, directed=False, return_labels=True)
        comp_min: np.ndarray = np.empty(n_comp, dtype=np.uint64)
        comp_min[labels[::-1]] = np.arange(max_id, -1, -1, dtype=np.uint64)
        return comp_min[labels]

    both = np.concatenate((u64, v64))
    uniq, inv = np.unique(both, return_inverse=True)
    a, b = inv[: u64.size], inv[u64.size :]
    g = sparse.coo_matrix((np.ones(u64.size, dtype=np.int8), (a, b)), shape=(uniq.size, uniq.size))
    n_comp, labels = connected_components(g, directed=False, return_labels=True)
    comp_min = np.empty(n_comp, dtype=np.uint64)
    comp_min[labels[::-1]] = uniq[::-1].astype(np.uint64, copy=False)
    lut: np.ndarray = np.arange(n_nodes, dtype=np.uint64)
    lut[uniq] = comp_min[labels]
    return lut


def seg_stats(seg: np.ndarray, want_centroids: bool = False):
    """Collect segmentation bounds and sizes in one ``cc3d.statistics`` pass.

    Bounding-box coordinates are inclusive and ordered as
    ``(z0, z1, y0, y1, x0, x1)``. ``sizes`` is indexed by segment ID.
    """
    st = cc3d.statistics(seg)
    bb = st["bounding_boxes"]
    vc = st["voxel_counts"]
    zr = {}
    for L in range(1, len(bb)):
        if vc[L] == 0:
            continue
        s = bb[L]
        zr[L] = (
            int(s[0].start),
            int(s[0].stop - 1),
            int(s[1].start),
            int(s[1].stop - 1),
            int(s[2].start),
            int(s[2].stop - 1),
        )
    cents = None
    if want_centroids:
        ce = st["centroids"]
        cents = {L: tuple(ce[L]) for L in zr}
    return zr, vc, cents


def apply_lut(seg: np.ndarray, lut: np.ndarray, chunk: int = 64) -> np.ndarray:
    """Apply a relabeling LUT in-place using bounded-size z slabs.

    ``lut[seg]`` fancy indexing allocates a whole extra volume. Applying it one
    z slab at a time limits the temporary allocation to the slab size.
    """
    lut = np.asarray(lut, dtype=seg.dtype)
    for z0 in range(0, seg.shape[0], chunk):
        z1 = min(z0 + chunk, seg.shape[0])
        seg[z0:z1] = lut[seg[z0:z1]]
    return seg


def bbox_ND(img: np.ndarray, relax: int = 0) -> tuple:
    """Calculate the bounding box of an object in a N-dimensional numpy array.
    All non-zero elements are treated as foregounrd. Please note that the
    calculated bounding-box coordinates are inclusive.
    Reference: https://stackoverflow.com/a/31402351

    Args:
        img (np.ndarray): a N-dimensional array with zero as background.
        relax (int): relax the bbox by n pixels for each side of each axis.

    Returns:
        tuple: N-dimensional bounding box coordinates.
    """
    N = img.ndim
    out = []
    for ax in itertools.combinations(reversed(range(N)), N - 1):
        nonzero = np.any(img, axis=ax)
        out.extend(np.where(nonzero)[0][[0, -1]])

    return bbox_relax(out, img.shape, relax)


def bbox_relax(coord: Union[tuple, list], shape: tuple, relax: int = 0) -> tuple:
    if len(coord) != len(shape) * 2:
        raise ValueError(
            f"Expected {len(shape) * 2} coordinates for {len(shape)}D shape, got {len(coord)}"
        )
    coord = list(coord)
    for i in range(len(shape)):
        coord[2 * i] = max(0, coord[2 * i] - relax)
        coord[2 * i + 1] = min(shape[i], coord[2 * i + 1] + relax)

    return tuple(coord)


def _coord2slice(coord: Tuple[int], ndim: int, end_included: bool = False):
    if len(coord) != ndim * 2:
        raise ValueError(f"Expected {ndim * 2} coordinates for {ndim}D array, got {len(coord)}")
    slicing = []
    for i in range(ndim):
        start = coord[2 * i]
        end = coord[2 * i + 1] + 1 if end_included else coord[2 * i + 1]
        slicing.append(slice(start, end))
    return tuple(slicing)


def crop_ND(img: np.ndarray, coord: Tuple[int], end_included: bool = False) -> np.ndarray:
    """Crop a chunk from a N-dimensional array based on the
    bounding box coordinates.
    """
    slicing = _coord2slice(coord, img.ndim, end_included)
    return img[slicing].copy()


def replace_ND(
    img: np.ndarray,
    replacement: np.ndarray,
    coord: Tuple[int],
    end_included: bool = False,
    overwrite_bg: bool = False,
) -> np.ndarray:
    """Replace a chunk from a N-dimensional array based on the
    bounding box coordinates.
    """
    slicing = _coord2slice(coord, img.ndim, end_included)

    if not overwrite_bg:  # only overwrite foreground pixels
        temp = img[slicing].copy()
        mask_fg = (replacement != 0).astype(temp.dtype)
        mask_bg = (replacement == 0).astype(temp.dtype)
        replacement = replacement * mask_fg + temp * mask_bg

    img[slicing] = replacement
    return img.copy()


def compute_bbox_all(
    seg: np.ndarray, do_count: bool = False, uid: Optional[np.ndarray] = None
) -> Optional[np.ndarray]:
    """Compute inclusive bounding boxes for all instances in a 2D or 3D segmentation.

    Uses a single C++ ``cc3d.statistics`` pass (with ``fastremap.renumber`` when
    labels are sparse, negative, or non-contiguous).

    Returns:
        2D: ``[id, ymin, ymax, xmin, xmax, (count)]``
        3D: ``[id, zmin, zmax, ymin, ymax, xmin, xmax, (count)]``
        None if no instances found.
    """
    if seg.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D input, got {seg.ndim}D")
    if seg.size == 0:
        return None

    import fastremap

    arr = np.asarray(seg)
    if arr.dtype.kind == "b":
        arr = arr.view(np.uint8)
    has_neg = arr.dtype.kind == "i" and int(arr.min()) < 0
    max_val = int(arr.max())
    if max_val <= 0:
        return None

    inv_ids: Optional[np.ndarray] = None
    if has_neg or max_val > max(arr.size, 65536):
        work = np.where(arr > 0, arr, 0) if has_neg else arr
        renumbered, mapping = fastremap.renumber(work, preserve_zero=True, in_place=False)
        inv_ids = np.zeros(len(mapping) + 1, dtype=np.int64)
        for orig, new in mapping.items():
            if orig > 0:
                inv_ids[int(new)] = int(orig)
        st = cc3d.statistics(renumbered)
    else:
        st = cc3d.statistics(arr)

    vc = st["voxel_counts"]
    bb = st["bounding_boxes"]
    present: np.ndarray = np.flatnonzero(vc[1:]) + 1
    if present.size == 0:
        return None

    orig_ids = inv_ids[present] if inv_ids is not None else present.astype(np.int64)
    if uid is not None:
        uid_arr = np.asarray(uid, dtype=np.int64)
        uid_arr = uid_arr[uid_arr > 0]
        if uid_arr.size == 0:
            return None
        keep = np.isin(orig_ids, uid_arr)
        present = present[keep]
        orig_ids = orig_ids[keep]
        if present.size == 0:
            return None

    order = np.argsort(orig_ids)
    present = present[order]
    orig_ids = orig_ids[order]

    ndim = seg.ndim
    ncols = 1 + 2 * ndim + (1 if do_count else 0)
    out: np.ndarray = np.empty((present.size, ncols), dtype=np.int64)
    out[:, 0] = orig_ids
    for row_idx, lbl in enumerate(present):
        slices = bb[int(lbl)]
        for ax in range(ndim):
            out[row_idx, 1 + 2 * ax] = int(slices[ax].start)
            out[row_idx, 2 + 2 * ax] = int(slices[ax].stop) - 1
    if do_count:
        out[:, -1] = vc[present]
    return out
