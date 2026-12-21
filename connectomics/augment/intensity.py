"""GPU-first batched radiometric & EM/FIB-SEM image degradation transforms.

All transforms are fully vectorized over ``(B, C, D, H, W)`` on CUDA or CPU
with independent per-sample parameters and zero host-device synchronization.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch

from .spec import BatchSample, BatchTransform, Shape3D


class BrightnessContrastGamma(BatchTransform):
    """Fused batched intensity transform: mul-add, shift, contrast gamma, clamp.

    Supports both DeepEM/SNEMI style (``shift_prob`` + ``contrast_prob`` gamma)
    and BANIS style (``mul_add_prob`` with ``x * mul + add``) in one GPU pass.
    """

    def __init__(
        self,
        *,
        mul_add_prob: float = 0.0,
        mul_range: Tuple[float, float] = (0.9, 1.1),
        add_range: Tuple[float, float] = (-0.1, 0.1),
        shift_prob: float = 0.0,
        shift_offset: float = 0.2,
        contrast_prob: float = 0.0,
        contrast_range: Tuple[float, float] = (0.5, 1.5),
        per_slice_2d_prob: float = 0.0,
        clip_range: Tuple[float, float] | None = (0.0, 1.0),
        image_keys: Sequence[str] = ("image",),
    ) -> None:
        self.mul_add_prob = float(mul_add_prob)
        self.mul_range = (float(mul_range[0]), float(mul_range[1]))
        self.add_range = (float(add_range[0]), float(add_range[1]))
        self.shift_prob = float(shift_prob)
        self.shift_offset = float(shift_offset)
        self.contrast_prob = float(contrast_prob)
        self.contrast_range = (float(contrast_range[0]), float(contrast_range[1]))
        self.per_slice_2d_prob = float(per_slice_2d_prob)
        self.clip_range = clip_range
        self.image_keys = tuple(image_keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        d = in_shape[0]
        use_2d = (
            rng.random(batch_size) < self.per_slice_2d_prob
            if self.per_slice_2d_prob > 0.0
            else np.zeros(batch_size, dtype=bool)
        )
        z_dim = d if bool(use_2d.any()) else 1

        mul: np.ndarray = np.ones((batch_size, 1, z_dim, 1, 1), dtype=np.float32)
        add: np.ndarray = np.zeros((batch_size, 1, z_dim, 1, 1), dtype=np.float32)
        gamma: np.ndarray = np.ones((batch_size, 1, z_dim, 1, 1), dtype=np.float32)
        active_slices: np.ndarray = np.zeros((batch_size, 1, z_dim, 1, 1), dtype=bool)

        any_mul_add = False
        any_gamma = False

        for b in range(batch_size):
            zd = d if (z_dim > 1 and use_2d[b]) else 1
            if self.mul_add_prob > 0.0:
                fire = rng.random((1, 1, zd, 1, 1)) < self.mul_add_prob
                if fire.any():
                    any_mul_add = True
                    active_slices[b : b + 1] |= fire
                    m = rng.uniform(self.mul_range[0], self.mul_range[1], size=fire.shape).astype(
                        np.float32
                    )
                    a = rng.uniform(self.add_range[0], self.add_range[1], size=fire.shape).astype(
                        np.float32
                    )
                    mul[b : b + 1] = np.where(fire, m, mul[b : b + 1])
                    add[b : b + 1] = np.where(fire, a, add[b : b + 1])

            if self.shift_prob > 0.0 and self.shift_offset > 0.0:
                fire = rng.random((1, 1, zd, 1, 1)) < self.shift_prob
                if fire.any():
                    any_mul_add = True
                    active_slices[b : b + 1] |= fire
                    s = rng.uniform(-self.shift_offset, self.shift_offset, size=fire.shape).astype(
                        np.float32
                    )
                    add[b : b + 1] = np.where(fire, add[b : b + 1] + s, add[b : b + 1])

            if self.contrast_prob > 0.0:
                fire = rng.random((1, 1, zd, 1, 1)) < self.contrast_prob
                if fire.any():
                    any_gamma = True
                    active_slices[b : b + 1] |= fire
                    g = rng.uniform(
                        self.contrast_range[0], self.contrast_range[1], size=fire.shape
                    ).astype(np.float32)
                    gamma[b : b + 1] = np.where(fire, g, gamma[b : b + 1])

        return {
            "any_mul_add": any_mul_add,
            "any_gamma": any_gamma,
            "active_samples": active_slices,
            "mul": mul,
            "add": add,
            "gamma": gamma,
        }

    def apply(self, batch: BatchSample, params: Dict[str, Any]) -> BatchSample:
        if not params["any_mul_add"] and not params["any_gamma"]:
            return batch
        sample = dict(batch)
        device = sample["image"].device
        active_t = torch.as_tensor(params["active_samples"], device=device, dtype=torch.bool)
        for k in self.image_keys:
            if k not in sample or sample[k] is None:
                continue
            orig = sample[k].float()
            x = orig
            if params["any_mul_add"]:
                mul_t = torch.as_tensor(params["mul"], device=device, dtype=torch.float32)
                add_t = torch.as_tensor(params["add"], device=device, dtype=torch.float32)
                x = x * mul_t + add_t
            if params["any_gamma"]:
                gamma_t = torch.as_tensor(params["gamma"], device=device, dtype=torch.float32)
                lo = x.amin(dim=(1, 2, 3, 4), keepdim=True)
                hi = x.amax(dim=(1, 2, 3, 4), keepdim=True)
                span = (hi - lo).clamp_min(1e-7)
                norm = ((x - lo) / span).clamp(min=1e-7, max=1.0)
                x = torch.exp(torch.log(norm) * gamma_t) * span + lo
            if self.clip_range is not None:
                # Clip ONLY samples/slices where intensity augmentation actually fired.
                x = torch.where(active_t, x.clamp(self.clip_range[0], self.clip_range[1]), orig)
            else:
                x = torch.where(active_t, x, orig)
            sample[k] = x
        return sample


class GaussianNoise(BatchTransform):
    """Batched GPU additive Gaussian noise with per-sample probability & std."""

    def __init__(
        self,
        *,
        prob: float = 0.5,
        std: float = 0.1,
        uniform_std: bool = False,
        clip_range: Tuple[float, float] | None = None,
        image_keys: Sequence[str] = ("image",),
    ) -> None:
        self.prob = float(prob)
        self.std = float(std)
        self.uniform_std = bool(uniform_std)
        self.clip_range = clip_range
        self.image_keys = tuple(image_keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        fire = rng.random(batch_size) < self.prob
        if not fire.any() or self.std <= 0.0:
            return {"active": False}
        if self.uniform_std:
            stds = rng.uniform(0.0, self.std, size=batch_size).astype(np.float32)
        else:
            stds = np.full(batch_size, self.std, dtype=np.float32)
        stds = np.where(fire, stds, 0.0).astype(np.float32)
        return {
            "active": True,
            "active_samples": fire.reshape(batch_size, 1, 1, 1, 1),
            "stds": stds.reshape(batch_size, 1, 1, 1, 1),
            "seed": int(rng.integers(0, 2**31 - 1)),
        }

    def apply(self, batch: BatchSample, params: Dict[str, Any]) -> BatchSample:
        if not params["active"]:
            return batch
        sample = dict(batch)
        device = sample["image"].device
        gen = torch.Generator(device=device)
        gen.manual_seed(params["seed"])
        stds_t = torch.as_tensor(params["stds"], device=device, dtype=torch.float32)
        active_t = torch.as_tensor(params["active_samples"], device=device, dtype=torch.bool)
        for k in self.image_keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k].float()
            noise = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
            out = x + noise * stds_t
            if self.clip_range is not None:
                out = torch.where(active_t, out.clamp(self.clip_range[0], self.clip_range[1]), x)
            sample[k] = out
        return sample


class FIBSEMDegradation(BatchTransform):
    """ZettaAI 2026-inspired low-SNR EM/FIB-SEM degradation on GPU.

    Combines contrast compression (squeezing dynamic range toward a midpoint),
    signal-dependent shot noise (Poisson-Gaussian approximation ``sqrt(x / peak)``),
    and additive electronic readout noise in a single vectorized GPU pass.
    """

    def __init__(
        self,
        *,
        prob: float = 0.5,
        contrast_compress_range: Tuple[float, float] = (0.4, 1.0),
        peak_electrons_range: Tuple[float, float] = (50.0, 250.0),
        readout_std_range: Tuple[float, float] = (0.01, 0.08),
        clip_range: Tuple[float, float] | None = (0.0, 1.0),
        image_keys: Sequence[str] = ("image",),
    ) -> None:
        self.prob = float(prob)
        self.contrast_compress_range = (
            float(contrast_compress_range[0]),
            float(contrast_compress_range[1]),
        )
        self.peak_electrons_range = (
            float(peak_electrons_range[0]),
            float(peak_electrons_range[1]),
        )
        self.readout_std_range = (float(readout_std_range[0]), float(readout_std_range[1]))
        self.clip_range = clip_range
        self.image_keys = tuple(image_keys)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        fire = rng.random(batch_size) < self.prob
        if not fire.any():
            return {"active": False}
        comp = np.where(
            fire, rng.uniform(*self.contrast_compress_range, size=batch_size), 1.0
        ).astype(np.float32)
        mid = rng.uniform(0.35, 0.65, size=batch_size).astype(np.float32)
        inv_sqrt_peak = np.where(
            fire,
            1.0
            / np.sqrt(np.maximum(rng.uniform(*self.peak_electrons_range, size=batch_size), 1.0)),
            0.0,
        ).astype(np.float32)
        read_std = np.where(
            fire, rng.uniform(*self.readout_std_range, size=batch_size), 0.0
        ).astype(np.float32)
        return {
            "active": True,
            "active_samples": fire.reshape(batch_size, 1, 1, 1, 1),
            "comp": comp.reshape(batch_size, 1, 1, 1, 1),
            "mid": mid.reshape(batch_size, 1, 1, 1, 1),
            "inv_sqrt_peak": inv_sqrt_peak.reshape(batch_size, 1, 1, 1, 1),
            "read_std": read_std.reshape(batch_size, 1, 1, 1, 1),
            "seed": int(rng.integers(0, 2**31 - 1)),
        }

    def apply(self, batch: BatchSample, params: Dict[str, Any]) -> BatchSample:
        if not params["active"]:
            return batch
        sample = dict(batch)
        device = sample["image"].device
        gen = torch.Generator(device=device)
        gen.manual_seed(params["seed"])
        active_t = torch.as_tensor(params["active_samples"], device=device, dtype=torch.bool)
        comp_t = torch.as_tensor(params["comp"], device=device, dtype=torch.float32)
        mid_t = torch.as_tensor(params["mid"], device=device, dtype=torch.float32)
        shot_t = torch.as_tensor(params["inv_sqrt_peak"], device=device, dtype=torch.float32)
        read_t = torch.as_tensor(params["read_std"], device=device, dtype=torch.float32)
        for k in self.image_keys:
            if k not in sample or sample[k] is None:
                continue
            orig = sample[k].float()
            x = mid_t + (orig - mid_t) * comp_t
            shot_sigma = torch.sqrt(x.clamp_min(0.0)) * shot_t
            total_sigma = torch.sqrt(shot_sigma * shot_sigma + read_t * read_t)
            noise = torch.randn(x.shape, generator=gen, device=device, dtype=torch.float32)
            out = x + noise * total_sigma
            if self.clip_range is not None:
                out = torch.where(active_t, out.clamp(self.clip_range[0], self.clip_range[1]), orig)
            sample[k] = out
        return sample


__all__ = [
    "BrightnessContrastGamma",
    "FIBSEMDegradation",
    "GaussianNoise",
]
