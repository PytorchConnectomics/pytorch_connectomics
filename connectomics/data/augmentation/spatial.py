"""
MONAI-native spatial (geometric) transforms for connectomics augmentation.

Each transform is a thin MONAI wrapper that delegates business logic
to pure functions in augment_ops.py.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torchvision.transforms.functional as tvf

from connectomics.utils.monai_compat import KeysCollection, MapTransform, RandomizableTransform

from . import augment_ops
from .transform_utils import from_numpy as _from_numpy
from .transform_utils import has_channel_axis as _has_channel_axis
from .transform_utils import infer_spatial_rank as _infer_spatial_rank
from .transform_utils import sample_non_identity_permutation as _sample_non_identity_permutation
from .transform_utils import sample_non_identity_rotate_ks as _sample_non_identity_rotate_ks
from .transform_utils import to_numpy as _to_numpy


def _normalize_spatial_axes(axes: Optional[Sequence[int]]) -> Optional[List[int]]:
    if axes is None:
        return None
    out = sorted(int(a) for a in axes)
    if len(out) < 2 or len(set(out)) != len(out) or not set(out) <= {0, 1, 2}:
        raise ValueError(f"axes must be >= 2 distinct spatial axes from (0, 1, 2), got {axes}")
    return None if out == [0, 1, 2] else out


class RandAxisPermuted(RandomizableTransform, MapTransform):
    """Randomly permute the spatial axes of a 3D volume (cubic along ``axes``).

    ``axes`` limits the permutation to those spatial axes (e.g. [1, 2]: swap Y
    and X only, for anisotropic data). None permutes all three.
    """

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 1.0,
        include_identity: bool = True,
        allow_missing_keys: bool = False,
        axes: Optional[Sequence[int]] = None,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.include_identity = include_identity
        self.axes = _normalize_spatial_axes(axes)

    def _sample_permutation(self) -> np.ndarray:
        if self.axes is None:
            if self.include_identity:
                return self.R.permutation(3).astype(np.int64)
            return _sample_non_identity_permutation(self.R, 3)
        n = len(self.axes)
        sub_perm = (
            self.R.permutation(n)
            if self.include_identity
            else _sample_non_identity_permutation(self.R, n)
        )
        permutation: np.ndarray = np.arange(3, dtype=np.int64)
        permutation[self.axes] = np.asarray(self.axes, dtype=np.int64)[sub_perm]
        return permutation

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.prob <= 0:
            self._do_transform = False
            return data

        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        permutation: Optional[np.ndarray] = None
        for key in self.key_iterator(d):
            if key not in d:
                continue
            arr, was_tensor, device = _to_numpy(d[key])
            axes = self.axes if self.axes is not None else [0, 1, 2]
            if _infer_spatial_rank(arr) != 3 or len({arr.shape[-3:][a] for a in axes}) != 1:
                continue
            if permutation is None:
                permutation = self._sample_permutation()
            result = augment_ops.permute_spatial_axes(
                arr,
                permutation,
                has_channel_axis=_has_channel_axis(arr),
            )
            d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandRotate90Alld(RandomizableTransform, MapTransform):
    """Apply random quarter-turn rotations over the 3D plane pairs.

    ``axes`` limits rotation to the planes spanned by those spatial axes
    ([1, 2]: YX plane only, for anisotropic data). None rotates all three planes.
    """

    # apply_rotate90_all's plane order, as spatial (ZYX) axis pairs.
    _PLANES = ((2, 1), (2, 0), (1, 0))

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 1.0,
        include_identity: bool = True,
        allow_missing_keys: bool = False,
        axes: Optional[Sequence[int]] = None,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.include_identity = include_identity
        self.axes = _normalize_spatial_axes(axes)

    def _sample_rotate_ks(self) -> Tuple[int, int, int]:
        if self.axes is None:
            if self.include_identity:
                return (
                    int(self.R.randint(0, 4)),
                    int(self.R.randint(0, 4)),
                    int(self.R.randint(0, 4)),
                )
            return _sample_non_identity_rotate_ks(self.R)
        allowed = [set(plane) <= set(self.axes) for plane in self._PLANES]
        ks: Tuple[int, int, int] = (0, 0, 0)
        for _ in range(8):
            k0 = int(self.R.randint(0, 4)) if allowed[0] else 0
            k1 = int(self.R.randint(0, 4)) if allowed[1] else 0
            k2 = int(self.R.randint(0, 4)) if allowed[2] else 0
            ks = (k0, k1, k2)
            if self.include_identity or any(ks):
                break
        return ks

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.prob <= 0:
            self._do_transform = False
            return data

        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        rotate_ks: Optional[Tuple[int, int, int]] = None
        for key in self.key_iterator(d):
            if key not in d:
                continue
            arr, was_tensor, device = _to_numpy(d[key])
            axes = self.axes if self.axes is not None else [0, 1, 2]
            if _infer_spatial_rank(arr) != 3 or len({arr.shape[-3:][a] for a in axes}) != 1:
                continue
            if rotate_ks is None:
                rotate_ks = self._sample_rotate_ks()
            result = augment_ops.apply_rotate90_all(arr, rotate_ks)
            d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandCopyPasted(RandomizableTransform, MapTransform):
    """Random Copy-Paste — copies transformed objects to non-overlapping regions."""

    def __init__(
        self,
        keys: KeysCollection,
        label_key: str = "label",
        prob: float = 0.5,
        max_obj_ratio: float = 0.7,
        rotation_angles: Sequence[int] = tuple(range(30, 360, 30)),
        border: int = 3,
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.label_key = label_key
        self.max_obj_ratio = max_obj_ratio
        self.rotation_angles = rotation_angles
        self.border = border
        self.dil_struct = self._generate_binary_structure()

    @staticmethod
    def _generate_binary_structure():
        from connectomics.utils.monai_compat import require_optional_packages

        require_optional_packages("RandCopyPasted", [("scipy", "scipy")])
        from scipy.ndimage import generate_binary_structure

        return generate_binary_structure(3, 3)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        if self.label_key not in d:
            return d

        label = d[self.label_key]
        # Foreground fraction; labels may be instance IDs, so binarize first.
        if isinstance(label, torch.Tensor):
            obj_ratio = (label > 0).float().mean().item()
        else:
            obj_ratio = float((label > 0).mean())

        if obj_ratio > self.max_obj_ratio:
            return d

        for key in self.key_iterator(d):
            if key in d and key != self.label_key:
                d[key], d[self.label_key] = self._apply_copy_paste(d[key], label)
        return d

    def _apply_copy_paste(
        self,
        volume: Union[np.ndarray, torch.Tensor],
        label: Union[np.ndarray, torch.Tensor],
    ) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
        """Apply copy-paste augmentation to 3D ``(D, H, W)`` or 4D ``(C, D, H, W)`` volumes."""
        vol_is_numpy = isinstance(volume, np.ndarray)
        lbl_is_numpy = isinstance(label, np.ndarray)

        vol_t: torch.Tensor = (
            torch.from_numpy(volume.copy()) if isinstance(volume, np.ndarray) else volume.clone()
        )
        lbl_t: torch.Tensor = (
            torch.from_numpy(label.copy()) if isinstance(label, np.ndarray) else label.clone()
        )

        label_had_channel = lbl_t.ndim == 4 and lbl_t.shape[0] == 1
        if label_had_channel:
            label_3d_orig = lbl_t[0]
        elif lbl_t.ndim == 3:
            label_3d_orig = lbl_t
        else:
            return volume, label

        if vol_t.ndim not in (3, 4) or tuple(vol_t.shape[-3:]) != tuple(label_3d_orig.shape):
            return volume, label

        label_bool = label_3d_orig > 0
        if not bool(label_bool.any()):
            return volume, label

        label_flipped = label_bool.flip(0)

        if vol_t.ndim == 4:
            neuron_tensor = vol_t * label_bool.unsqueeze(0)
        else:
            neuron_tensor = vol_t * label_bool

        neuron_tensor, label_paste = self._find_best_paste(neuron_tensor, label_bool, label_flipped)

        if vol_t.ndim == 4:
            paste_mask = label_paste.unsqueeze(0)
            vol_out = vol_t * (~paste_mask) + neuron_tensor * paste_mask
        else:
            vol_out = vol_t * (~label_paste) + neuron_tensor * label_paste

        out_label_3d = label_3d_orig.clone()
        # Augmentations run before target generation, so labels may still be
        # instance IDs: give the pasted copy a fresh ID instead of merging it into
        # instance 1. Binary {0, 1} masks keep 1. All pasted objects share the one
        # fresh ID (the paste carries only the foreground mask).
        label_max = out_label_3d.max()
        if out_label_3d.dtype == torch.bool or label_max <= 1:
            out_label_3d[label_paste] = label_max
        else:
            out_label_3d[label_paste] = label_max + 1
        out_label = out_label_3d.unsqueeze(0) if label_had_channel else out_label_3d

        return (
            vol_out.numpy() if vol_is_numpy else vol_out,
            out_label.numpy() if lbl_is_numpy else out_label,
        )

    def _find_best_paste(
        self,
        neuron_tensor: torch.Tensor,
        label_orig: torch.Tensor,
        label_flipped: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find best rotation and position with minimal overlap."""
        labels = torch.stack([label_orig, label_flipped])
        best_overlap = torch.logical_and(label_flipped, label_orig).int().sum()
        best_angle = 0
        best_idx = 1

        for angle in self.rotation_angles:
            rotated = self._rotate_3d(labels, angle)
            overlap0 = torch.logical_and(rotated[0], label_orig).int().sum()
            overlap1 = torch.logical_and(rotated[1], label_orig).int().sum()

            if overlap0 < best_overlap:
                best_overlap = overlap0
                best_angle = angle
                best_idx = 0
            if overlap1 < best_overlap:
                best_overlap = overlap1
                best_angle = angle
                best_idx = 1

        if best_idx == 1:
            neuron_tensor = (
                neuron_tensor.flip(0) if neuron_tensor.ndim == 3 else neuron_tensor.flip(1)
            )

        label_paste = labels[best_idx : best_idx + 1]

        if best_angle != 0:
            label_paste = self._rotate_3d(label_paste, best_angle)
            if neuron_tensor.ndim == 4:
                neuron_tensor = self._rotate_3d(neuron_tensor, best_angle)
            else:
                neuron_tensor = self._rotate_3d(neuron_tensor.unsqueeze(0), best_angle).squeeze(0)

        label_paste = label_paste.squeeze(0)

        from scipy.ndimage import binary_dilation

        gt_dilated = torch.as_tensor(
            binary_dilation(
                label_orig.detach().cpu().numpy(),
                structure=self.dil_struct,
                iterations=self.border,
            ),
            device=label_orig.device,
            dtype=torch.bool,
        )
        overlap_mask = torch.logical_and(label_paste, gt_dilated)
        label_paste[overlap_mask] = False

        if neuron_tensor.ndim == 4:
            neuron_tensor[:, overlap_mask] = 0
        else:
            neuron_tensor[overlap_mask] = 0

        return neuron_tensor, label_paste

    @staticmethod
    def _rotate_3d(tensor: torch.Tensor, angle: float) -> torch.Tensor:
        """Rotate 3D volume around z-axis."""
        if tensor.ndim == 4:  # (C, Z, Y, X)
            c, z, y, x = tensor.shape
            reshaped = tensor.reshape(1, c * z, y, x)
            rotated = tvf.rotate(reshaped, angle)
            return rotated.reshape(c, z, y, x)
        elif tensor.ndim == 5:  # (B, C, Z, Y, X)
            b, c, z, y, x = tensor.shape
            rotated_list = []
            for i in range(b):
                reshaped = tensor[i].reshape(1, c * z, y, x)
                rot = tvf.rotate(reshaped, angle)
                rotated_list.append(rot.reshape(c, z, y, x))
            return torch.stack(rotated_list)
        return tensor

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class ResizeByFactord(MapTransform):
    """Resize images by scale factors using F.interpolate."""

    def __init__(
        self,
        keys: KeysCollection,
        scale_factors: List[float],
        mode: str | Sequence[str] = "bilinear",
        align_corners: Optional[bool] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        from connectomics.utils.monai_compat import ensure_tuple_rep

        super().__init__(keys, allow_missing_keys)
        self.scale_factors = scale_factors
        self.mode = mode
        self._key_modes = ensure_tuple_rep(mode, len(self.keys))
        self.align_corners = align_corners

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key, key_mode in self.key_iterator(d, self._key_modes):
            if key not in d:
                continue
            arr = d[key]
            is_numpy = isinstance(arr, np.ndarray)
            if is_numpy:
                arr = torch.from_numpy(np.ascontiguousarray(arr))

            interp_mode = str(key_mode)
            if interp_mode == "nearest" and not arr.is_floating_point():
                out_t = arr.unsqueeze(0)
                for ax_i, sf in enumerate(self.scale_factors):
                    dim = 2 + ax_i
                    in_n = int(out_t.shape[dim])
                    out_n = max(1, int(math.floor(in_n * float(sf))))
                    if out_n != in_n:
                        idx = torch.floor(
                            torch.arange(out_n, device=out_t.device, dtype=torch.float64)
                            / float(sf)
                        ).to(dtype=torch.long)
                        out_t = torch.index_select(out_t, dim, idx.clamp(0, in_n - 1))
                out = out_t.squeeze(0)
                d[key] = out.numpy() if is_numpy else out
                continue

            inp = arr.unsqueeze(0).float()
            spatial_dims = inp.ndim - 2
            if interp_mode == "bilinear":
                if spatial_dims == 3:
                    interp_mode = "trilinear"
                elif spatial_dims == 1:
                    interp_mode = "linear"

            out = torch.nn.functional.interpolate(
                inp,
                scale_factor=[float(f) for f in self.scale_factors],
                mode=interp_mode,
                align_corners=None if interp_mode == "nearest" else self.align_corners,
            ).squeeze(0)

            d[key] = out.numpy() if is_numpy else out.to(arr.dtype)
        return d


def _reflect_1d_np(x: np.ndarray, size: int) -> np.ndarray:
    """Reflect voxel coordinates in ``[0, size-1]`` matching PyTorch align_corners=False."""
    fsize = np.float32(size)
    c = np.abs(x + np.float32(0.5))
    flips = np.floor(c / fsize)
    extra = c - flips * fsize
    odd = (flips.astype(np.int32) & 1).astype(bool)
    out = np.where(odd, fsize - extra - np.float32(0.5), extra - np.float32(0.5))
    return np.clip(out, np.float32(0.0), np.float32(size - 1))


def _band_toeplitz_1d(kernel: np.ndarray, length: int, scale: float = 1.0) -> np.ndarray:
    """Build ``(length, length)`` zero-padded 1D convolution matrix for ``kernel``."""
    ksize = int(kernel.shape[0])
    pad = ksize // 2
    idx = np.arange(length)
    diff = idx[:, None] - idx[None, :] + pad
    valid = (diff >= 0) & (diff < ksize)
    mat: np.ndarray = np.zeros((length, length), dtype=np.float32)
    mat[valid] = (kernel * np.float32(scale))[diff[valid]]
    return mat


class RandElasticd(MapTransform, RandomizableTransform):
    """Fast elastic deformation matching MONAI's Rand2DElasticd / Rand3DElasticd.

    For 3D CPU volumes, computes the exact MONAI ``GaussianFilter(3, sigma, 3.0)``
    smoothed displacement field ONCE across all keys using separable 2D OpenCV filtering
    plus a BLAS GEMM along Z (with pure-PyTorch 3-axis BLAS fallback), then resamples via
    exact per-slice 3D trilinear/nearest ``cv2.remap`` when per-slice Z displacement is
    small, or float32 OOB-reflected ``F.grid_sample`` otherwise.
    """

    def __init__(
        self,
        keys,
        do_2d: bool = False,
        prob: float = 0.5,
        sigma_range: tuple = (5.0, 8.0),
        magnitude_range: tuple = (50.0, 150.0),
        allow_missing_keys: bool = False,
        mode: str | Sequence[str] = "bilinear",
        padding_mode: str = "reflection",
    ):
        from connectomics.utils.monai_compat import ensure_tuple_rep

        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.do_2d = do_2d
        self.sigma_range = sigma_range
        self.magnitude_range = magnitude_range
        self.mode = ensure_tuple_rep(mode, len(self.keys))
        self.padding_mode = ensure_tuple_rep(padding_mode, len(self.keys))
        self._fast_rng = np.random.Generator(np.random.SFC64(int(self.R.randint(0, 2**31 - 1))))
        self._base_2d_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._base_grid_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}
        self._pending_random_state: tuple[Any, Any] | None = None

    def set_random_state(self, seed=None, state=None):
        super().set_random_state(seed=seed, state=state)
        self._fast_rng = np.random.Generator(np.random.SFC64(int(self.R.randint(0, 2**31 - 1))))
        self._pending_random_state = (seed, state)
        if hasattr(self, "_inner_transform"):
            self._inner_transform.set_random_state(seed=seed, state=state)
        return self

    def _build_inner_transform(self):
        from monai.transforms import Rand2DElasticd, Rand3DElasticd

        if self.do_2d:
            inner = Rand2DElasticd(
                keys=self.keys,
                prob=1.0,
                spacing=self.sigma_range,
                magnitude_range=self.magnitude_range,
                mode=self.mode,
                padding_mode=self.padding_mode,
                allow_missing_keys=self.allow_missing_keys,
            )
            inner.rand_2d_elastic.resampler.dtype = torch.float32
            return inner
        inner = Rand3DElasticd(
            keys=self.keys,
            prob=1.0,
            sigma_range=self.sigma_range,
            magnitude_range=self.magnitude_range,
            mode=self.mode,
            padding_mode=self.padding_mode,
            allow_missing_keys=self.allow_missing_keys,
        )
        inner.rand_3d_elastic.resampler.dtype = torch.float32
        return inner

    def _smooth_displacement_3d(
        self,
        sp_size: Tuple[int, int, int],
        sigma: float,
        magnitude: float,
    ) -> np.ndarray:
        """Compute exact MONAI ``GaussianFilter(3, sigma, 3.0)(offset) * magnitude``."""
        from monai.networks.layers.convutils import gaussian_1d

        D, H, W = sp_size
        # Sample in [-0.5, 0.5] and fuse the 2x factor into Kd alongside magnitude.
        off = self._fast_rng.random((3, D, H, W), dtype=np.float32)
        off -= np.float32(0.5)

        k_t = gaussian_1d(torch.tensor(sigma, dtype=torch.float32), truncated=3.0)
        # Match MONAI GaussianFilter(3, sigma, 3.0), which uses unnormalized gaussian_1d.
        k_np = k_t.numpy().astype(np.float32, copy=False)

        try:
            import cv2

            if cv2.getNumThreads() != 1:
                cv2.setNumThreads(0)
                cv2.ocl.setUseOpenCL(False)

            # All-OpenCV separable 3D Gaussian (XY then Z in-place) avoids spawning
            # OpenMP / OpenBLAS thread pools that can deadlock across DataLoader fork().
            flat = off.reshape(3 * D, H, W)
            for i in range(3 * D):
                cv2.sepFilter2D(
                    flat[i], -1, k_np, k_np, dst=flat[i], borderType=cv2.BORDER_CONSTANT
                )
            k_one = np.array([1.0], dtype=np.float32)
            k_z = (k_np * np.float32(2.0 * magnitude)).astype(np.float32, copy=False)
            zmat = off.reshape(3, D, H * W)
            for c in range(3):
                cv2.sepFilter2D(
                    zmat[c], -1, k_one, k_z, dst=zmat[c], borderType=cv2.BORDER_CONSTANT
                )
            return off
        except ImportError:
            kd_t = torch.from_numpy(_band_toeplitz_1d(k_np, D, scale=2.0 * magnitude))
            kh_t = torch.from_numpy(_band_toeplitz_1d(k_np, H))
            kw_t = torch.from_numpy(_band_toeplitz_1d(k_np, W))
            t = torch.matmul(torch.from_numpy(off), kw_t.T)
            t = torch.matmul(kh_t, t)
            return torch.matmul(kd_t, t.reshape(3, D, H * W)).reshape(3, D, H, W).numpy()

    def _base_2d(self, H: int, W: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (H, W)
        cached = self._base_2d_cache.get(key)
        if cached is None:
            cached = (
                np.arange(H, dtype=np.float32)[:, None],
                np.arange(W, dtype=np.float32)[None, :],
            )
            if len(self._base_2d_cache) < 16:
                self._base_2d_cache[key] = cached
        return cached

    def _base_norm_grid(self, sp_size: Tuple[int, int, int], device: torch.device) -> torch.Tensor:
        D, H, W = sp_size
        key = (D, H, W, str(device))
        cached = self._base_grid_cache.get(key)
        if cached is None:
            gz = torch.linspace(
                -(D - 1) / 2.0, (D - 1) / 2.0, D, device=device, dtype=torch.float32
            ) * (2.0 / max(2, D))
            gy = torch.linspace(
                -(H - 1) / 2.0, (H - 1) / 2.0, H, device=device, dtype=torch.float32
            ) * (2.0 / max(2, H))
            gx = torch.linspace(
                -(W - 1) / 2.0, (W - 1) / 2.0, W, device=device, dtype=torch.float32
            ) * (2.0 / max(2, W))
            base = torch.empty((1, D, H, W, 3), device=device, dtype=torch.float32)
            base[..., 0] = gx.view(1, 1, 1, W)
            base[..., 1] = gy.view(1, 1, H, 1)
            base[..., 2] = gz.view(1, D, 1, 1)
            if len(self._base_grid_cache) < 8:
                self._base_grid_cache[key] = base
            cached = base
        return cached

    def _prepare_cv2_coords(
        self,
        disp: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list[Tuple[int, int, float, float]]]:
        """Convert 3D displacement field in-place into shared per-slice voxel coords + Z bounds."""
        _, D, H, W = disp.shape
        base_y, base_x = self._base_2d(H, W)
        cz_all = disp[0]
        cy_all = disp[1]
        cx_all = disp[2]
        cz_all += np.arange(D, dtype=np.float32)[:, None, None]
        cy_all += base_y[None, :, :]
        cx_all += base_x[None, :, :]
        slice_bounds: list[Tuple[int, int, float, float]] = []
        for d in range(D):
            cz = cz_all[d]
            cmin = float(cz.min())
            cmax = float(cz.max())
            if cmin < 0.0 or cmax > D - 1:
                cz_all[d] = _reflect_1d_np(cz, D)
                cmin = float(cz_all[d].min())
                cmax = float(cz_all[d].max())
            zmin = int(np.floor(cmin))
            zmax_f = int(np.floor(cmax))
            zmax = min(zmax_f + 1, D - 1) if cmax > zmax_f else zmax_f
            slice_bounds.append((zmin, zmax, cmin, cmax))
        return cz_all, cy_all, cx_all, slice_bounds

    def _resample_3d_cv2(
        self,
        arr: np.ndarray,
        coords: Tuple[np.ndarray, np.ndarray, np.ndarray, list[Tuple[int, int, float, float]]],
        mode: str,
    ) -> np.ndarray:
        """Exact 3D trilinear / nearest resampling via per-slice ``cv2.remap`` (BORDER_REFLECT)."""
        import cv2

        if cv2.getNumThreads() != 1:
            cv2.setNumThreads(0)
            cv2.ocl.setUseOpenCL(False)

        C, D, H, W = arr.shape
        cz_all, cy_all, cx_all, slice_bounds = coords

        if mode == "nearest":
            orig_dtype = arr.dtype
            # Pick the narrowest cv2-supported lossless dtype, or direct gather for huge IDs.
            use_gather = False
            if np.issubdtype(orig_dtype, np.integer):
                lo, hi = int(arr.min()), int(arr.max())
                if -32768 <= lo and hi <= 32767:
                    work = np.ascontiguousarray(arr, dtype=np.int16)
                elif 0 <= lo and hi <= 65535:
                    work = np.ascontiguousarray(arr, dtype=np.uint16)
                elif abs(lo) <= (1 << 24) and abs(hi) <= (1 << 24):
                    work = np.ascontiguousarray(arr, dtype=np.float32)
                else:
                    use_gather = True
            elif orig_dtype == np.bool_:
                work = np.ascontiguousarray(arr, dtype=np.uint8)
            else:
                work = np.ascontiguousarray(arr, dtype=np.float32)

            if use_gather:
                cy = (
                    cy_all
                    if (float(cy_all.min()) >= 0.0 and float(cy_all.max()) <= H - 1)
                    else _reflect_1d_np(cy_all, H)
                )
                cx = (
                    cx_all
                    if (float(cx_all.min()) >= 0.0 and float(cx_all.max()) <= W - 1)
                    else _reflect_1d_np(cx_all, W)
                )
                zn = np.rint(cz_all).astype(np.int32)
                yn = np.rint(cy).astype(np.int32)
                xn = np.rint(cx).astype(np.int32)
                return arr[:, zn, yn, xn]

            out_work = np.empty(work.shape, dtype=work.dtype)
            l0 = np.empty((H, W), dtype=work.dtype)
            l1 = np.empty((H, W), dtype=work.dtype)

            for d in range(D):
                mx = cx_all[d]
                my = cy_all[d]
                cz_use = cz_all[d]
                zmin, zmax, cmin, cmax = slice_bounds[d]

                if zmax == zmin:
                    for c in range(C):
                        cv2.remap(
                            work[c, zmin],
                            mx,
                            my,
                            cv2.INTER_NEAREST,
                            dst=out_work[c, d],
                            borderMode=cv2.BORDER_REFLECT,
                        )
                elif zmax == zmin + 1:
                    mid = zmin + 0.5
                    if cmax < mid:
                        for c in range(C):
                            cv2.remap(
                                work[c, zmin],
                                mx,
                                my,
                                cv2.INTER_NEAREST,
                                dst=out_work[c, d],
                                borderMode=cv2.BORDER_REFLECT,
                            )
                    elif cmin > mid:
                        for c in range(C):
                            cv2.remap(
                                work[c, zmax],
                                mx,
                                my,
                                cv2.INTER_NEAREST,
                                dst=out_work[c, d],
                                borderMode=cv2.BORDER_REFLECT,
                            )
                    else:
                        mask_lo = (cz_use <= mid) if (zmin % 2 == 0) else (cz_use < mid)
                        mask_hi = ~mask_lo
                        for c in range(C):
                            cv2.remap(
                                work[c, zmin],
                                mx,
                                my,
                                cv2.INTER_NEAREST,
                                dst=l0,
                                borderMode=cv2.BORDER_REFLECT,
                            )
                            cv2.remap(
                                work[c, zmax],
                                mx,
                                my,
                                cv2.INTER_NEAREST,
                                dst=l1,
                                borderMode=cv2.BORDER_REFLECT,
                            )
                            np.copyto(out_work[c, d], l0, where=mask_lo)
                            np.copyto(out_work[c, d], l1, where=mask_hi)
                else:
                    zn = np.rint(cz_use).astype(np.int32)
                    zn_min, zn_max = int(zn.min()), int(zn.max())
                    for k in range(zn_min, zn_max + 1):
                        mk = zn == k
                        if not mk.any():
                            continue
                        for c in range(C):
                            cv2.remap(
                                work[c, k],
                                mx,
                                my,
                                cv2.INTER_NEAREST,
                                dst=l0,
                                borderMode=cv2.BORDER_REFLECT,
                            )
                            np.copyto(out_work[c, d], l0, where=mk)

            if orig_dtype == np.bool_:
                return out_work.astype(np.bool_, copy=False)
            return out_work.astype(orig_dtype, copy=False)

        # Bilinear (3D trilinear) mode
        work = np.ascontiguousarray(arr, dtype=np.float32)
        out = np.empty(work.shape, dtype=np.float32)
        r0 = np.empty((H, W), dtype=np.float32)
        r1 = np.empty((H, W), dtype=np.float32)

        for d in range(D):
            mx = cx_all[d]
            my = cy_all[d]
            cz_use = cz_all[d]
            zmin, zmax, _cmin, _cmax = slice_bounds[d]

            if zmax == zmin:
                for c in range(C):
                    cv2.remap(
                        work[c, zmin],
                        mx,
                        my,
                        cv2.INTER_LINEAR,
                        dst=out[c, d],
                        borderMode=cv2.BORDER_REFLECT,
                    )
            elif zmax == zmin + 1:
                wz = cz_use - np.float32(zmin)
                for c in range(C):
                    cv2.remap(
                        work[c, zmin],
                        mx,
                        my,
                        cv2.INTER_LINEAR,
                        dst=r0,
                        borderMode=cv2.BORDER_REFLECT,
                    )
                    cv2.remap(
                        work[c, zmax],
                        mx,
                        my,
                        cv2.INTER_LINEAR,
                        dst=r1,
                        borderMode=cv2.BORDER_REFLECT,
                    )
                    np.subtract(r1, r0, out=r1)
                    np.multiply(r1, wz, out=r1)
                    np.add(r0, r1, out=out[c, d])
            else:
                z0 = np.floor(cz_use).astype(np.int32)
                wz = cz_use - z0
                z1 = np.minimum(z0 + 1, D - 1)
                s0 = np.empty((H, W), dtype=np.float32)
                s1 = np.empty((H, W), dtype=np.float32)
                for c in range(C):
                    for k in range(zmin, zmax + 1):
                        m0 = z0 == k
                        m1 = z1 == k
                        if not (m0.any() or m1.any()):
                            continue
                        cv2.remap(
                            work[c, k],
                            mx,
                            my,
                            cv2.INTER_LINEAR,
                            dst=r0,
                            borderMode=cv2.BORDER_REFLECT,
                        )
                        if m0.any():
                            np.copyto(s0, r0, where=m0)
                        if m1.any():
                            np.copyto(s1, r0, where=m1)
                    np.subtract(s1, s0, out=s1)
                    np.multiply(s1, wz, out=s1)
                    np.add(s0, s1, out=out[c, d])
        return out

    def _can_use_fast_3d(self, d: Dict[str, Any]) -> Tuple[bool, Optional[Tuple[int, int, int]]]:
        if self.do_2d:
            return False, None
        sp_size: Optional[Tuple[int, int, int]] = None
        for key, mode, pad_mode in self.key_iterator(d, self.mode, self.padding_mode):
            if key not in d:
                continue
            item = d[key]
            if isinstance(item, torch.Tensor) and item.requires_grad:
                return False, None
            if item.ndim != 4:
                return False, None
            cur_sp = (int(item.shape[1]), int(item.shape[2]), int(item.shape[3]))
            if sp_size is None:
                sp_size = cur_sp
            elif cur_sp != sp_size:
                return False, None
            if str(mode) not in ("bilinear", "nearest"):
                return False, None
            if str(pad_mode) not in ("reflection", "border", "zeros"):
                return False, None
        return (sp_size is not None), sp_size

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        can_fast, sp_size = self._can_use_fast_3d(d)
        if not can_fast or sp_size is None:
            if not hasattr(self, "_inner_transform"):
                self._inner_transform = self._build_inner_transform()
                if self._pending_random_state is not None:
                    seed, state = self._pending_random_state
                    self._inner_transform.set_random_state(seed=seed, state=state)
            return self._inner_transform(d)

        from connectomics.utils.monai_compat import MetaTensor

        from ._fast_transforms import _reflect_norm_grid_oob_, _sample_nearest_int_3d

        sigma = float(self.R.uniform(self.sigma_range[0], self.sigma_range[1]))
        magnitude = float(self.R.uniform(self.magnitude_range[0], self.magnitude_range[1]))
        disp = self._smooth_displacement_3d(sp_size, sigma, magnitude)

        max_dz = float(np.abs(disp[0]).max())
        try:
            import cv2 as _cv2_check  # noqa: F401

            has_cv2 = True
        except ImportError:
            has_cv2 = False

        D, H, W = sp_size
        grid_cache: dict[tuple[str, str], torch.Tensor] = {}
        cv2_coords = None
        key_entries = [
            (key, str(mode), str(pad_mode))
            for key, mode, pad_mode in self.key_iterator(d, self.mode, self.padding_mode)
            if key in d
        ]
        all_cv2 = (
            has_cv2
            and max_dz <= 2.5
            and all(
                pad_str == "reflection"
                and (
                    (not isinstance(d[key], torch.Tensor))
                    or (d[key].device.type == "cpu" and d[key].dtype != torch.bfloat16)
                )
                for key, _mode_str, pad_str in key_entries
            )
        )

        for key, mode_str, pad_str in key_entries:
            item = d[key]
            is_cpu = (not isinstance(item, torch.Tensor)) or item.device.type == "cpu"
            is_bf16 = isinstance(item, torch.Tensor) and item.dtype == torch.bfloat16

            if has_cv2 and is_cpu and not is_bf16 and pad_str == "reflection" and max_dz <= 2.5:
                if cv2_coords is None:
                    cv2_coords = self._prepare_cv2_coords(disp if all_cv2 else disp.copy())
                if isinstance(item, torch.Tensor):
                    src = item.as_tensor() if isinstance(item, MetaTensor) else item
                    arr_np = src.detach().numpy()
                    out_np = self._resample_3d_cv2(arr_np, cv2_coords, mode_str)
                    out_t = torch.from_numpy(out_np)
                    d[key] = (
                        MetaTensor(
                            out_t,
                            meta=item.meta,
                            applied_operations=item.applied_operations,
                        )
                        if isinstance(item, MetaTensor)
                        else out_t
                    )
                else:
                    d[key] = self._resample_3d_cv2(np.ascontiguousarray(item), cv2_coords, mode_str)
                continue

            # Float32 F.grid_sample fallback (large Z displacement, CUDA, bf16, or non-reflection)
            device = item.device if isinstance(item, torch.Tensor) else torch.device("cpu")
            gkey = (str(device), pad_str)
            grid_use = grid_cache.get(gkey)
            if grid_use is None:
                raw_key = (str(device), "__raw__")
                grid_raw = grid_cache.get(raw_key)
                if grid_raw is None:
                    grid_raw = self._base_norm_grid(sp_size, device).clone()
                    disp_t = torch.from_numpy(disp).to(device=device)
                    grid_raw[0, ..., 0].add_(disp_t[2], alpha=2.0 / max(2, W))
                    grid_raw[0, ..., 1].add_(disp_t[1], alpha=2.0 / max(2, H))
                    grid_raw[0, ..., 2].add_(disp_t[0], alpha=2.0 / max(2, D))
                    grid_cache[raw_key] = grid_raw
                if pad_str == "reflection":
                    grid_use = _reflect_norm_grid_oob_(grid_raw.clone())
                else:
                    grid_use = grid_raw
                grid_cache[gkey] = grid_use

            grid_pad = "border" if pad_str == "reflection" else pad_str
            if isinstance(item, torch.Tensor):
                src = item.as_tensor() if isinstance(item, MetaTensor) else item
                orig_dtype = src.dtype
                if mode_str == "nearest" and not orig_dtype.is_floating_point:
                    out_t = _sample_nearest_int_3d(src, grid_use, grid_pad)
                else:
                    out_t = torch.nn.functional.grid_sample(
                        src.to(torch.float32).unsqueeze(0),
                        grid_use,
                        mode=mode_str,
                        padding_mode=grid_pad,
                        align_corners=False,
                    )[0]
                    if orig_dtype == torch.bfloat16:
                        out_t = out_t.to(orig_dtype)
                d[key] = (
                    MetaTensor(
                        out_t,
                        meta=item.meta,
                        applied_operations=item.applied_operations,
                    )
                    if isinstance(item, MetaTensor)
                    else out_t
                )
            else:
                arr = np.ascontiguousarray(item)
                if mode_str == "nearest" and np.issubdtype(arr.dtype, np.integer):
                    out_t = _sample_nearest_int_3d(torch.from_numpy(arr), grid_use, grid_pad)
                    out_np = out_t.numpy()
                else:
                    out_t = torch.nn.functional.grid_sample(
                        torch.from_numpy(arr.astype(np.float32, copy=False)).unsqueeze(0),
                        grid_use,
                        mode=mode_str,
                        padding_mode=grid_pad,
                        align_corners=False,
                    )[0]
                    out_np = out_t.numpy()
                d[key] = out_np

        return d


__all__ = [
    "RandAxisPermuted",
    "RandRotate90Alld",
    "RandCopyPasted",
    "ResizeByFactord",
    "RandElasticd",
]
