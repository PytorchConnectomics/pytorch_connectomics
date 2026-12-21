"""
Segmentation processing functions for PyTorch Connectomics.
"""

from __future__ import annotations

import sys

import numpy as np


def im_to_col(volume, kernel_size, stride=1):
    """Extract patches from volume using sliding window."""
    # Parameters
    M, N = volume.shape
    # Get Starting block indices
    start_idx = np.arange(0, M - kernel_size[0] + 1, stride)[:, None] * N + np.arange(
        0, N - kernel_size[1] + 1, stride
    )
    # Get offsetted indices across the height and width of input array
    offset_idx = np.arange(kernel_size[0])[:, None] * N + np.arange(kernel_size[1])
    # Get all actual indices & index into input array for final output
    return np.take(volume, start_idx.ravel()[:, None] + offset_idx.ravel())


def _erode_2d_cv2_slices(seg_np: np.ndarray, ksize: int) -> np.ndarray | None:
    """Fast exact 2D / slice-wise 3D Kisuk erosion using OpenCV BORDER_REFLECT.

    Returns ``None`` when OpenCV is unavailable or the dtype/range requires a wider
    integer sentinel than OpenCV's dilate/erode supports.
    """
    try:
        import cv2
    except ImportError:
        return None
    # Disable OpenCV's internal thread pool so calling from main process before
    # DataLoader fork() never deadlocks and small 2D slices avoid thread overhead.
    if cv2.getNumThreads() != 1:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)

    orig_dtype = seg_np.dtype
    is_3d = seg_np.ndim == 3
    kernel: np.ndarray = np.ones((ksize, ksize), dtype=np.uint8)
    big: np.generic

    if np.issubdtype(orig_dtype, np.integer):
        lo = int(seg_np.min())
        hi = int(seg_np.max())
        if -32768 <= lo and hi < 32767:
            work = np.ascontiguousarray(seg_np, dtype=np.int16)
            big = np.int16(32767)
        elif 0 <= lo and hi < 65535:
            work = np.ascontiguousarray(seg_np, dtype=np.uint16)
            big = np.uint16(65535)
        else:
            return None
    elif orig_dtype == np.float32:
        work = np.ascontiguousarray(seg_np)
        big = np.float32(np.inf)
    else:
        return None

    pos = np.where(work > 0, work, big)
    wmax = np.empty_like(work)
    wmin = np.empty_like(work)
    if is_3d:
        for z in range(work.shape[0]):
            cv2.dilate(work[z], kernel, dst=wmax[z], borderType=cv2.BORDER_REFLECT)
            cv2.erode(pos[z], kernel, dst=wmin[z], borderType=cv2.BORDER_REFLECT)
    else:
        cv2.dilate(work, kernel, dst=wmax, borderType=cv2.BORDER_REFLECT)
        cv2.erode(pos, kernel, dst=wmin, borderType=cv2.BORDER_REFLECT)

    return (wmax == wmin) | (seg_np < 0)


def _erode_3tap_numpy_keep(seg_np: np.ndarray, big) -> np.ndarray:
    """Exact separable 3-tap reflect XY erosion in pure NumPy (supports all dtypes)."""
    is_3d = seg_np.ndim == 3
    s = seg_np if is_3d else seg_np[None, ...]
    buf1 = np.empty_like(s)
    buf2 = np.empty_like(s)

    # Max along X then Y (reflect edge repeats border element -> max(a0, a0, a1) == max(a0, a1)).
    if s.shape[2] > 1:
        np.maximum(s[:, :, :-1], s[:, :, 1:], out=buf1[:, :, :-1])
        buf1[:, :, -1] = s[:, :, -1]
        np.maximum(buf1[:, :, 1:], s[:, :, :-1], out=buf1[:, :, 1:])
    else:
        buf1[...] = s
    if s.shape[1] > 1:
        np.maximum(buf1[:, :-1, :], buf1[:, 1:, :], out=buf2[:, :-1, :])
        buf2[:, -1, :] = buf1[:, -1, :]
        np.maximum(buf2[:, 1:, :], buf1[:, :-1, :], out=buf2[:, 1:, :])
    else:
        buf2[...] = buf1

    pos = np.where(s > 0, s, big)
    if s.shape[2] > 1:
        np.minimum(pos[:, :, :-1], pos[:, :, 1:], out=buf1[:, :, :-1])
        buf1[:, :, -1] = pos[:, :, -1]
        np.minimum(buf1[:, :, 1:], pos[:, :, :-1], out=buf1[:, :, 1:])
    else:
        buf1[...] = pos
    if s.shape[1] > 1:
        np.minimum(buf1[:, :-1, :], buf1[:, 1:, :], out=pos[:, :-1, :])
        pos[:, -1, :] = buf1[:, -1, :]
        np.minimum(pos[:, 1:, :], buf1[:, :-1, :], out=pos[:, 1:, :])
    else:
        pos[...] = buf1

    keep = (buf2 == pos) | (s < 0)
    return keep if is_3d else keep[0]


def seg_erosion_instance(seg, tsz_h=1):
    # Kisuk Lee's thesis (A.1.4):
    # "we preprocessed the ground truth seg such that any voxel centered on a
    # 3 × 3 × 1 window containing more than one positive segment ID (zero is
    # reserved for background) is marked as background."
    # seg=0: background.
    #
    # Separable max/min box filters instead of an im_to_col gather: a voxel is
    # kept iff its window holds a single positive ID, i.e. the window max equals
    # the window min taken over positive IDs only. Identical output to the gather
    # form but without materializing the (N, window^2) patch matrix (the cost
    # blows up for large tsz_h).
    #
    # tsz_h controls the window half-size:
    #   * scalar  -> Kisuk XY-only erosion (window 2*tsz_h+1 over the last two
    #                axes; axis 0 is the slice axis for 3D input). No Z erosion.
    #   * sequence (one half-size per array axis) -> full anisotropic N-D erosion.
    #     For the (9,9,20) nm NISB layout, a physically isotropic erosion uses a
    #     smaller Z half-size, e.g. (r, r, round(r*9/20)) for (X, Y, Z) arrays.
    # Torch-free callers (decoding, error correction) pass numpy; a tensor can only
    # arrive if torch is already imported.
    torch = sys.modules.get("torch")
    is_tensor = torch is not None and torch.is_tensor(seg)
    seg_np = seg.detach().cpu().numpy() if is_tensor else np.asarray(seg)
    if np.isscalar(tsz_h):
        tsz = 2 * int(tsz_h) + 1
        size = (1, tsz, tsz) if seg_np.ndim == 3 else (tsz, tsz)
    else:
        tsz_h = tuple(int(t) for t in tsz_h)
        if len(tsz_h) != seg_np.ndim:
            raise ValueError(f"tsz_h sequence length {len(tsz_h)} != seg ndim {seg_np.ndim}")
        size = tuple(2 * t + 1 for t in tsz_h)

    if seg_np.size == 0 or seg_np.dtype == np.bool_:
        # Empty arrays and boolean masks (at most one foreground ID) are unchanged
        # under Kisuk multi-instance erosion.
        return seg.clone() if is_tensor else seg_np.copy()

    # Sentinel for "no positive ID" in the min filter: the dtype maximum, in the
    # input dtype, so narrow integer inputs neither overflow nor get widened. A
    # window whose only positive ID equals the sentinel still has max == min.
    if np.issubdtype(seg_np.dtype, np.integer):
        big = np.iinfo(seg_np.dtype).max
    else:
        big = np.inf

    keep: np.ndarray | None = None
    is_xy_only = (seg_np.ndim == 2 and size[0] == size[1] and size[0] >= 1) or (
        seg_np.ndim == 3 and size[0] == 1 and size[1] == size[2] and size[1] >= 1
    )
    if is_xy_only:
        ksize = size[-1]
        if ksize == 1:
            keep = (seg_np != 0) | (seg_np < 0)
        else:
            keep = _erode_2d_cv2_slices(seg_np, ksize)
            if keep is None and ksize == 3:
                keep = _erode_3tap_numpy_keep(seg_np, big)

    if keep is None:
        from scipy.ndimage import maximum_filter, minimum_filter

        win_max = maximum_filter(seg_np, size=size, mode="reflect")
        win_min_pos = minimum_filter(np.where(seg_np > 0, seg_np, big), size=size, mode="reflect")
        keep = win_max == win_min_pos  # window holds exactly one positive ID
        # Negative IDs are the "unlabeled / ignore" sentinel (see AffinityTarget, which
        # masks every edge touching seg < 0). They must survive erosion unchanged.
        keep = keep | (seg_np < 0)

    if is_tensor:
        return seg * torch.as_tensor(keep, device=seg.device, dtype=seg.dtype)
    return (seg_np * keep).astype(seg_np.dtype, copy=False)


def seg_selection(label, indices):
    mid = label.max() + 1
    relabel = np.zeros(mid + 1, label.dtype)
    relabel[indices] = np.arange(1, len(indices) + 1)
    return relabel[label]


__all__ = [
    "im_to_col",
    "seg_erosion_instance",
    "seg_selection",
]
