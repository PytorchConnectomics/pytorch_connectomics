"""
MONAI-native intensity, normalization and mixing transforms for connectomics augmentation.

Each transform is a thin MONAI wrapper that delegates business logic
to pure functions in augment_ops.py.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from connectomics.utils.monai_compat import KeysCollection, MapTransform, RandomizableTransform

from . import augment_ops
from .transform_utils import from_numpy as _from_numpy
from .transform_utils import to_numpy as _to_numpy


class RandAlignedIntensityd(RandomizableTransform, MapTransform):
    """Intensity jitter for decoded ``aligned-u8`` input (model units = r / divisor).

    In acquisition order, each step with its own probability (ranges in aligned
    intensity r, tissue median r = 1; see AlignedIntensityConfig):
    blur (per-axis Gaussian sigma ~ U(0, max) voxels) -> r * mul + add ->
    r ** gamma -> noise (SD ~ U(0, noise_std_r_max), times sqrt(r) for "shot").
    Output is clipped to [0, 1], the decoded input range.
    """

    def __init__(
        self,
        keys: KeysCollection,
        mul_add_prob: float = 0.5,
        mul_range: Tuple[float, float] = (0.9, 1.1),
        add_range_r: Tuple[float, float] = (-0.1, 0.1),
        noise_prob: float = 0.5,
        noise_std_r_max: float = 0.25,
        divisor: float = 32.0,
        allow_missing_keys: bool = False,
        gamma_prob: float = 0.0,
        gamma_range: Tuple[float, float] = (0.7, 1.4),
        blur_prob: float = 0.0,
        blur_sigma_max_zyx: Sequence[float] = (1.0, 1.5, 1.5),
        noise_model: str = "gaussian",
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, 1.0)
        self.mul_add_prob = float(mul_add_prob)
        self.mul_range = tuple(sorted(float(v) for v in mul_range))
        self.add_range_r = tuple(sorted(float(v) for v in add_range_r))
        self.gamma_prob = float(gamma_prob)
        self.gamma_range = tuple(sorted(float(v) for v in gamma_range))
        if self.gamma_range[0] <= 0:
            raise ValueError(f"gamma_range must be positive, got {gamma_range}")
        self.blur_prob = float(blur_prob)
        self.blur_sigma_max_zyx = tuple(float(v) for v in blur_sigma_max_zyx)
        if len(self.blur_sigma_max_zyx) != 3 or min(self.blur_sigma_max_zyx) < 0:
            raise ValueError(
                f"blur_sigma_max_zyx needs 3 non-negative values, got {blur_sigma_max_zyx}"
            )
        self.noise_prob = float(noise_prob)
        self.noise_std_r_max = float(noise_std_r_max)
        if noise_model not in ("gaussian", "shot"):
            raise ValueError(f"noise_model must be 'gaussian' or 'shot', got {noise_model!r}")
        self.noise_model = noise_model
        self.divisor = float(divisor)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        from scipy.ndimage import gaussian_filter

        d = dict(data)
        # Draw every parameter unconditionally so the RNG stream does not depend on
        # which steps fire.
        do_blur = self.R.rand() < self.blur_prob
        sigma = tuple(float(self.R.uniform(0.0, m)) for m in self.blur_sigma_max_zyx)
        do_mul_add = self.R.rand() < self.mul_add_prob
        mul = float(self.R.uniform(*self.mul_range))
        add_r = float(self.R.uniform(*self.add_range_r))
        do_gamma = self.R.rand() < self.gamma_prob
        gamma = float(self.R.uniform(*self.gamma_range))
        do_noise = self.R.rand() < self.noise_prob
        std_r = float(self.R.uniform(0.0, self.noise_std_r_max))
        if not (do_blur or do_mul_add or do_gamma or do_noise):
            return d
        for key in self.key_iterator(d):
            arr, was_tensor, device = _to_numpy(d[key])
            r = arr.astype(np.float32, copy=True) * np.float32(self.divisor)  # aligned units
            spatial = r.shape[-3:]
            if do_blur and max(sigma) > 0:
                r = gaussian_filter(
                    r.reshape(-1, *spatial), sigma=(0.0, *sigma), mode="reflect"
                ).reshape(r.shape)
            if do_mul_add:
                r = r * np.float32(mul) + np.float32(add_r)
            if do_gamma:
                r = np.power(np.clip(r, 0.0, None), np.float32(gamma))
            if do_noise and std_r > 0:
                noise = self.R.normal(0.0, std_r, size=r.shape).astype(np.float32)
                if self.noise_model == "shot":
                    noise *= np.sqrt(np.clip(r, 0.0, None))
                r = r + noise
            result = np.clip(r / np.float32(self.divisor), 0.0, 1.0).astype(np.float32)
            d[key] = _from_numpy(result, was_tensor, device)
        return d


def _label_boundary_distance(label: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Distance (in spacing units) from each voxel to the nearest voxel of a different label.

    Label 0 counts as a label. A voxel adjacent to another label is one spacing away; the patch
    edge is not a boundary. Uses seung-lab ``edt`` when installed; the scipy fallback measures to
    the nearest boundary voxel of the same label plus the smallest spacing (exact for boundaries
    along the finest axis, slightly short otherwise).
    """
    lab = np.ascontiguousarray(label)
    try:
        import edt as _edt

        return _edt.edt(
            lab, anisotropy=tuple(float(s) for s in spacing), black_border=False
        ).astype(np.float32)
    except ImportError:
        from scipy.ndimage import distance_transform_edt

        boundary = np.zeros(lab.shape, dtype=bool)
        for ax in range(lab.ndim):
            diff = np.diff(lab, axis=ax) != 0
            lo = [slice(None)] * lab.ndim
            hi = [slice(None)] * lab.ndim
            lo[ax] = slice(0, -1)
            hi[ax] = slice(1, None)
            boundary[tuple(lo)] |= diff
            boundary[tuple(hi)] |= diff
        if not boundary.any():
            return np.full(lab.shape, np.inf, dtype=np.float32)
        dist = distance_transform_edt(~boundary, sampling=tuple(float(s) for s in spacing))
        return (dist + float(min(spacing))).astype(np.float32)


def _gaussian_nm(r: np.ndarray, sigma_nm: float, spacing: Sequence[float]) -> np.ndarray:
    """Gaussian blur with an isotropic sigma in nm on an anisotropic grid.

    Wide kernels (sigma >= 4 voxels on every axis) are run on a block-mean grid and linearly
    upsampled: the blurred field has no detail at that scale, and this keeps the op cheap.
    """
    from scipy.ndimage import gaussian_filter, zoom

    sig = np.array([sigma_nm / float(s) for s in spacing], dtype=np.float64)
    f = int(max(1, np.floor(sig.min() / 2.0)))
    if f < 2 or min(r.shape) < 4 * f:
        return gaussian_filter(r, sigma=tuple(sig), mode="reflect", truncate=3.0)
    crop = tuple(n // f * f for n in r.shape)
    small = r[tuple(slice(0, n) for n in crop)]
    small = small.reshape(crop[0] // f, f, crop[1] // f, f, crop[2] // f, f).mean(axis=(1, 3, 5))
    small = gaussian_filter(small, sigma=tuple(sig / f), mode="reflect", truncate=3.0)
    up = zoom(
        small,
        zoom=[n / s for n, s in zip(r.shape, small.shape)],
        order=1,
        mode="nearest",
        grid_mode=True,
    )
    return up.astype(np.float32, copy=False)


class RandLabelAppearanced(RandomizableTransform, MapTransform):
    """Label-conditioned appearance family for decoded aligned microscopy input (model units r / divisor).

    Randomises appearance around the training volume instead of fitting one forward model to a
    target (see LabelAppearanceConfig for the ops, their order and the reasoning). Needs the
    instance label of the same patch under ``label_key``; the label itself is never modified.
    Every random draw is made unconditionally so the RNG stream does not depend on which ops fire.
    Output is clipped to [0, 1].
    """

    def __init__(
        self,
        keys: KeysCollection,
        voxel_size_zyx_nm: Sequence[float] | None,
        label_key: str = "label",
        divisor: float = 32.0,
        interior_prob: float = 0.5,
        interior_gain_range: Tuple[float, float] = (0.75, 1.5),
        interior_depth_nm_range: Tuple[float, float] = (30.0, 60.0),
        interior_object_prob: float = 0.7,
        interior_object_jitter: float = 0.1,
        rim_prob: float = 0.5,
        rim_gain_range: Tuple[float, float] = (0.8, 1.3),
        rim_width_nm: Optional[float] = None,
        puncta_prob: float = 0.5,
        puncta_knee_pct_range: Tuple[float, float] = (99.0, 99.9),
        puncta_slope_range: Tuple[float, float] = (0.1, 0.5),
        haze_prob: float = 0.5,
        haze_weight_range: Tuple[float, float] = (0.0, 0.6),
        haze_sigma_nm_range: Tuple[float, float] = (50.0, 300.0),
        haze_offset_r_range: Tuple[float, float] = (0.0, 0.3),
        zblur_prob: float = 0.5,
        zblur_sigma_nm_range: Tuple[float, float] = (36.0, 72.0),
        znoise_prob: float = 0.5,
        znoise_std_r_max: float = 0.05,
        znoise_corr_z_range: Tuple[float, float] = (2.0, 3.0),
        znoise_corr_xy: float = 0.5,
        znoise_model: str = "shot",
        haze_sigma_z_planes_range: Optional[Tuple[float, float]] = None,
        psf_prob: float = 0.0,
        psf_sigma_xy_nm_range: Tuple[float, float] = (0.0, 0.0),
        psf_sigma_z_nm_range: Tuple[float, float] = (0.0, 0.0),
        psf_vary_prob: float = 0.0,
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, 1.0)
        if voxel_size_zyx_nm is None or len(voxel_size_zyx_nm) != 3 or min(voxel_size_zyx_nm) <= 0:
            raise ValueError(f"voxel_size_zyx_nm needs 3 positive values, got {voxel_size_zyx_nm}")
        self.spacing = tuple(float(v) for v in voxel_size_zyx_nm)
        self.label_key = label_key
        self.divisor = float(divisor)

        def rng(v, name, lo=None, hi=None):
            a, b = sorted(float(x) for x in v)
            if (lo is not None and a < lo) or (hi is not None and b > hi):
                raise ValueError(f"{name} must lie in [{lo}, {hi}], got {v}")
            return a, b

        self.interior_prob = float(interior_prob)
        self.interior_gain_range = rng(interior_gain_range, "interior_gain_range", lo=0.0)
        self.interior_depth_nm_range = rng(
            interior_depth_nm_range, "interior_depth_nm_range", lo=1e-6
        )
        self.interior_object_prob = float(interior_object_prob)
        self.interior_object_jitter = float(interior_object_jitter)
        if not 0.0 <= self.interior_object_jitter < 1.0:
            raise ValueError(
                f"interior_object_jitter must be in [0, 1), got {interior_object_jitter}"
            )
        self.rim_prob = float(rim_prob)
        self.rim_gain_range = rng(rim_gain_range, "rim_gain_range", lo=0.0)
        self.rim_width_nm = (
            float(rim_width_nm) if rim_width_nm is not None else max(self.spacing[1:])
        )
        self.puncta_prob = float(puncta_prob)
        self.puncta_knee_pct_range = rng(
            puncta_knee_pct_range, "puncta_knee_pct_range", lo=0.0, hi=100.0
        )
        self.puncta_slope_range = rng(puncta_slope_range, "puncta_slope_range", lo=0.0, hi=1.0)
        self.haze_prob = float(haze_prob)
        self.haze_weight_range = rng(haze_weight_range, "haze_weight_range", lo=0.0, hi=1.0)
        self.haze_sigma_nm_range = rng(haze_sigma_nm_range, "haze_sigma_nm_range", lo=0.0)
        self.haze_offset_r_range = rng(haze_offset_r_range, "haze_offset_r_range")
        self.zblur_prob = float(zblur_prob)
        self.zblur_sigma_nm_range = rng(zblur_sigma_nm_range, "zblur_sigma_nm_range", lo=0.0)
        self.znoise_prob = float(znoise_prob)
        self.znoise_std_r_max = float(znoise_std_r_max)
        self.znoise_corr_z_range = rng(znoise_corr_z_range, "znoise_corr_z_range", lo=0.0)
        self.znoise_corr_xy = float(znoise_corr_xy)
        if znoise_model not in ("gaussian", "shot"):
            raise ValueError(f"znoise_model must be 'gaussian' or 'shot', got {znoise_model!r}")
        self.znoise_model = znoise_model
        self.haze_sigma_z_planes_range = (
            rng(haze_sigma_z_planes_range, "haze_sigma_z_planes_range", lo=0.0)
            if haze_sigma_z_planes_range is not None
            else None
        )
        self.psf_prob = float(psf_prob)
        self.psf_sigma_xy_nm_range = rng(psf_sigma_xy_nm_range, "psf_sigma_xy_nm_range", lo=0.0)
        self.psf_sigma_z_nm_range = rng(psf_sigma_z_nm_range, "psf_sigma_z_nm_range", lo=0.0)
        self.psf_vary_prob = float(psf_vary_prob)

    def _psf_blur(self, r: np.ndarray, s_z_nm: float, s_xy_nm: float) -> np.ndarray:
        """Anisotropic Gaussian PSF on [C, Z, Y, X] r, sigmas in nm."""
        from scipy.ndimage import gaussian_filter

        sig = (0.0, s_z_nm / self.spacing[0], s_xy_nm / self.spacing[1], s_xy_nm / self.spacing[2])
        return gaussian_filter(r, sigma=sig, mode="reflect", truncate=3.0)

    @staticmethod
    def _spatial_label(label: Any, spatial: Tuple[int, ...]) -> np.ndarray:
        arr, _, _ = _to_numpy(label)
        arr = np.asarray(arr)
        while arr.ndim > 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.shape != tuple(spatial):
            raise ValueError(
                f"label spatial shape {arr.shape} does not match image {tuple(spatial)}"
            )
        if (
            not np.issubdtype(arr.dtype, np.integer)
            or arr.dtype.itemsize > 4
            or np.issubdtype(arr.dtype, np.signedinteger)
        ):
            # Float or wide ids from the loader: compact to uint32, keeping 0 as background.
            ids, inv = np.unique(arr, return_inverse=True)
            inv = inv.reshape(arr.shape).astype(np.uint32)
            if ids.size and ids[0] != 0:
                inv += 1
            arr = inv
        return arr

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        from scipy.ndimage import gaussian_filter, gaussian_filter1d

        d = dict(data)
        R = self.R
        do_int = R.rand() < self.interior_prob
        g_int = float(R.uniform(*self.interior_gain_range))
        depth = float(R.uniform(*self.interior_depth_nm_range))
        do_rim = R.rand() < self.rim_prob
        g_rim = float(R.uniform(*self.rim_gain_range))
        do_pun = R.rand() < self.puncta_prob
        knee_pct = float(R.uniform(*self.puncta_knee_pct_range))
        slope = float(R.uniform(*self.puncta_slope_range))
        do_haze = R.rand() < self.haze_prob
        w_haze = float(R.uniform(*self.haze_weight_range))
        s_haze = float(R.uniform(*self.haze_sigma_nm_range))
        b_haze = float(R.uniform(*self.haze_offset_r_range))
        do_zb = R.rand() < self.zblur_prob
        s_zb = float(R.uniform(*self.zblur_sigma_nm_range))
        do_zn = R.rand() < self.znoise_prob
        sd_zn = float(R.uniform(0.0, self.znoise_std_r_max))
        corr_z = float(R.uniform(*self.znoise_corr_z_range))
        sub_seed = int(R.randint(0, 2**31 - 1))  # per-object draws and noise fields
        # Drawn after everything above, so configs without these ops keep their old RNG stream.
        hz_lo, hz_hi = self.haze_sigma_z_planes_range or (0.0, 0.0)
        s_haze_z = float(R.uniform(hz_lo, hz_hi))
        do_psf = R.rand() < self.psf_prob
        psf_xy = [float(R.uniform(*self.psf_sigma_xy_nm_range)) for _ in range(2)]
        psf_z = [float(R.uniform(*self.psf_sigma_z_nm_range)) for _ in range(2)]
        do_vary = R.rand() < self.psf_vary_prob
        ramp_dir = R.normal(size=3)
        if not (do_int or do_rim or do_pun or do_haze or do_zb or do_zn or do_psf):
            return d

        need_label = (do_int and g_int != 1.0) or (do_rim and g_rim != 1.0)
        sub = np.random.default_rng(sub_seed)
        for key in self.key_iterator(d):
            arr, was_tensor, device = _to_numpy(d[key])
            r = np.asarray(arr, dtype=np.float32) * np.float32(self.divisor)
            shape = r.shape
            spatial = shape[-3:]
            r = r.reshape(-1, *spatial).copy()
            if need_label:
                lab = self._spatial_label(d[self.label_key], spatial)
                fg = lab > 0
                if fg.any():
                    dist = _label_boundary_distance(lab, self.spacing)
                    factor = np.ones(spatial, dtype=np.float32)
                    if do_int and g_int != 1.0:
                        ids, inv = np.unique(lab, return_inverse=True)
                        inv = inv.reshape(spatial)
                        touched = sub.random(ids.size) < self.interior_object_prob
                        jit = sub.uniform(
                            1.0 - self.interior_object_jitter,
                            1.0 + self.interior_object_jitter,
                            ids.size,
                        )
                        g_obj = np.where(touched & (ids > 0), g_int * jit, 1.0).astype(np.float32)
                        ramp = np.clip(dist / np.float32(depth), 0.0, 1.0)
                        factor *= 1.0 + (g_obj[inv] - 1.0) * ramp
                    if do_rim and g_rim != 1.0:
                        rim = fg & (dist <= np.float32(self.rim_width_nm * 1.001))
                        factor[rim] *= np.float32(g_rim)
                    r *= factor[None]
            if do_pun:
                for c in range(r.shape[0]):
                    knee = np.float32(
                        np.percentile(r[c].ravel()[:: max(1, r[c].size // 500_000)], knee_pct)
                    )
                    hi = r[c] > knee
                    r[c][hi] = knee + np.float32(slope) * (r[c][hi] - knee)
            if do_haze and w_haze > 0:
                for c in range(r.shape[0]):
                    if self.haze_sigma_z_planes_range is None:
                        blur = _gaussian_nm(r[c], s_haze, self.spacing)
                    else:  # out-of-focus light of a thick sheet: Z extent in planes, XY in nm
                        blur = gaussian_filter(
                            r[c],
                            sigma=(s_haze_z, s_haze / self.spacing[1], s_haze / self.spacing[2]),
                            mode="reflect",
                            truncate=3.0,
                        )
                    r[c] = (1.0 - w_haze) * r[c] + w_haze * blur
            if do_haze and b_haze != 0:
                r += np.float32(b_haze)
            if do_zb and s_zb > 0:
                r = gaussian_filter1d(r, s_zb / self.spacing[0], axis=1, mode="reflect")
            if (
                do_psf
                and max(
                    psf_xy[0], psf_z[0], psf_xy[1] if do_vary else 0.0, psf_z[1] if do_vary else 0.0
                )
                > 0
            ):
                a = self._psf_blur(r, psf_z[0], psf_xy[0])
                if do_vary:
                    # Two PSFs blended along a random direction: the PSF changes across the patch
                    # (fused multi-camera light-sheet; sheet waist), not only between patches.
                    b = self._psf_blur(r, psf_z[1], psf_xy[1])
                    u = ramp_dir / max(float(np.linalg.norm(ramp_dir)), 1e-6)
                    axes = [np.linspace(-0.5, 0.5, n, dtype=np.float32) for n in spatial]
                    t = (
                        u[0] * axes[0][:, None, None]
                        + u[1] * axes[1][None, :, None]
                        + u[2] * axes[2][None, None, :]
                    )
                    t = (t - t.min()) / max(float(t.max() - t.min()), 1e-6)
                    r = (1.0 - t)[None] * a + t[None] * b
                else:
                    r = a
            if do_zn and sd_zn > 0:
                noise = sub.standard_normal(r.shape, dtype=np.float32)
                noise = gaussian_filter(
                    noise,
                    sigma=(0.0, corr_z, self.znoise_corr_xy, self.znoise_corr_xy),
                    mode="reflect",
                )
                noise /= max(float(noise.std()), 1e-6)
                noise *= np.float32(sd_zn)
                if self.znoise_model == "shot":
                    noise *= np.sqrt(np.clip(r, 0.0, None))
                r += noise
            result = np.clip(r.reshape(shape) / np.float32(self.divisor), 0.0, 1.0).astype(
                np.float32
            )
            d[key] = _from_numpy(result, was_tensor, device)
        return d


class RandMulAddIntensityd(RandomizableTransform, MapTransform):
    """BANIS-style joint multiplicative and additive intensity jitter."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.5,
        mul_range: Tuple[float, float] = (0.9, 1.1),
        add_range: Tuple[float, float] = (-0.1, 0.1),
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.mul_range = tuple(float(v) for v in mul_range)
        self.add_range = tuple(float(v) for v in add_range)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if self.prob <= 0:
            self._do_transform = False
            return data

        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        mul_low, mul_high = self.mul_range
        add_low, add_high = self.add_range
        if mul_high < mul_low:
            mul_low, mul_high = mul_high, mul_low
        if add_high < add_low:
            add_low, add_high = add_high, add_low

        mul = float(self.R.uniform(mul_low, mul_high))
        add = float(self.R.uniform(add_low, add_high))

        for key in self.key_iterator(d):
            if key not in d:
                continue
            arr, was_tensor, device = _to_numpy(d[key])
            result = arr.astype(np.float32, copy=False) * mul + add
            d[key] = _from_numpy(result, was_tensor, device)
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob


class RandMixupd(RandomizableTransform, MapTransform):
    """Random Mixup — linear interpolation between batch samples.

    Warning: This transform requires a batch dimension (ndim >= 4) and at least
    2 samples along that dimension. In standard per-sample MONAI pipelines
    (where each dict is one sample with ndim=3), this is a no-op. For true
    cross-sample mixup, use a collate-level or batch-level transform instead.
    """

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.5,
        alpha_range: Tuple[float, float] = (0.7, 0.9),
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        self.alpha_range = alpha_range

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            if key in d:
                d[key] = self._apply_mixup(d[key])
        return d

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob

    def _apply_mixup(
        self, volume: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        """Apply mixup to a batched 3D volume ``(B, C, D, H, W)``.

        Single-sample 3D ``(D, H, W)`` and 4D channel-first ``(C, D, H, W)``
        volumes (including multi-channel/dual-view ``C >= 2`` inputs) are
        returned unchanged so channels are never mixed with each other.
        """
        if volume.ndim < 5:
            return volume

        is_numpy = isinstance(volume, np.ndarray)
        vol_t: torch.Tensor = torch.from_numpy(volume) if is_numpy else volume

        batch_size = vol_t.shape[0]
        if batch_size < 2:
            return vol_t.numpy() if is_numpy else vol_t

        alpha = self.R.uniform(*self.alpha_range)
        indices = torch.randperm(batch_size, device=vol_t.device)
        mixed = alpha * vol_t + (1 - alpha) * vol_t[indices]
        return mixed.numpy() if is_numpy else mixed


class NormalizeLabelsd(MapTransform):
    """Convert labels to binary {0, 1} integers."""

    def __init__(
        self,
        keys: KeysCollection,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                if isinstance(d[key], np.ndarray):
                    d[key] = (d[key] > 0).astype(np.int32)
                elif isinstance(d[key], torch.Tensor):
                    d[key] = (d[key] > 0).int()
        return d


class SmartNormalizeIntensityd(MapTransform):
    """Smart intensity normalization with multiple modes and percentile clipping.

    Modes: "none", "normal" (z-score), "0-1" (min-max), "divide-K" (divide by K),
    "aligned-u8" / "aligned-u10" (decode the fixed aligned-intensity code table to
    float32 [0, 1] using its fixed maximum, without per-patch statistics).
    """

    def __init__(
        self,
        keys: KeysCollection,
        mode: str = "0-1",
        clip_percentile_low: float = 0.0,
        clip_percentile_high: float = 1.0,
        channelwise: bool = False,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)

        self.divide_value = None
        if mode.startswith("divide-"):
            try:
                self.divide_value = float(mode.split("-", 1)[1])
                self.mode = "divide"
            except ValueError as err:
                raise ValueError(
                    f"Invalid divide mode '{mode}'. Format should be 'divide-K' "
                    f"where K is a number (e.g., 'divide-255')"
                ) from err
        elif mode not in ["none", "normal", "0-1", "aligned-u8", "aligned-u10"]:
            raise ValueError(
                f"Invalid mode '{mode}'. Must be 'none', 'normal', '0-1', 'divide-K', "
                "'aligned-u8' or 'aligned-u10'"
            )
        else:
            self.mode = mode

        augment_ops.check_normalize_clipping(mode, clip_percentile_low, clip_percentile_high)
        self.clip_percentile_low = clip_percentile_low
        self.clip_percentile_high = clip_percentile_high
        self.channelwise = bool(channelwise)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            if key in d:
                arr, was_tensor, device = _to_numpy(d[key])
                result = augment_ops.smart_normalize(
                    arr,
                    self.mode,
                    self.divide_value,
                    self.clip_percentile_low,
                    self.clip_percentile_high,
                    self.channelwise,
                )
                d[key] = _from_numpy(result, was_tensor, device)
        return d


class RandViewDropoutd(RandomizableTransform, MapTransform):
    """Set one complete CZYX view channel to a constant value."""

    def __init__(
        self,
        keys: KeysCollection,
        prob: float = 0.0,
        channels: Sequence[int] = (0, 1),
        fill_value: float = 0.0,
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)
        if len(channels) != 2 or channels[0] == channels[1]:
            raise ValueError("view dropout requires two distinct channel indices")
        self.channels = tuple(int(c) for c in channels)
        self.fill_value = float(fill_value)
        self.channel_to_drop = self.channels[0]

    def randomize(self, _: Any = None) -> None:
        self._do_transform = self.R.rand() < self.prob
        self.channel_to_drop = int(self.channels[int(self.R.randint(0, 2))])

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d
        for key in self.key_iterator(d):
            arr, was_tensor, device = _to_numpy(d[key])
            if arr.ndim < 4:
                raise ValueError(
                    f"view dropout expects channel-first volumetric data, got {arr.shape}"
                )
            if self.channel_to_drop >= arr.shape[0]:
                raise ValueError(
                    f"view channel {self.channel_to_drop} is absent from shape {arr.shape}"
                )
            result = arr.copy()
            result[self.channel_to_drop] = self.fill_value
            d[key] = _from_numpy(result, was_tensor, device)
        return d


__all__ = [
    "RandAlignedIntensityd",
    "RandLabelAppearanced",
    "RandMulAddIntensityd",
    "RandMixupd",
    "NormalizeLabelsd",
    "SmartNormalizeIntensityd",
    "RandViewDropoutd",
]
