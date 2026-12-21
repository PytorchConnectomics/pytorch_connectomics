"""Core interfaces for the standalone GPU-first 3D EM augmentor.

Zero external framework dependencies: only Python stdlib, NumPy, and PyTorch.
All transforms operate on batched ``(B, C, D, H, W)`` tensors (CUDA or CPU)
and expose a stateless ``plan -> apply`` contract plus ``required_margin()``
for demand-driven over-cropping without reflection border artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

BatchSample = Dict[str, torch.Tensor]
Shape3D = Tuple[int, int, int]


@dataclass(frozen=True)
class CropMargin:
    """Symmetric per-axis voxel halo ``(mz, my, mx)`` added on each side of a crop.

    When a dataset reads ``(D + 2*mz, H + 2*my, W + 2*mx)``, spatial transforms
    (warps, misalignments, lost sections) sample real border tissue rather than
    fabricating reflected or zero-filled edges, and crop back to ``(D, H, W)``.
    """

    z: int = 0
    y: int = 0
    x: int = 0

    def __post_init__(self) -> None:
        if self.z < 0 or self.y < 0 or self.x < 0:
            raise ValueError(f"CropMargin must be non-negative, got {(self.z, self.y, self.x)}")

    def as_tuple(self) -> Shape3D:
        return (self.z, self.y, self.x)

    def is_zero(self) -> bool:
        return self.z == 0 and self.y == 0 and self.x == 0

    def expand_shape(self, patch_size: Sequence[int]) -> Shape3D:
        if len(patch_size) != 3:
            raise ValueError(f"Expected 3D patch_size (D, H, W), got {tuple(patch_size)}")
        return (
            int(patch_size[0]) + 2 * self.z,
            int(patch_size[1]) + 2 * self.y,
            int(patch_size[2]) + 2 * self.x,
        )

    def __add__(self, other: CropMargin) -> CropMargin:
        return CropMargin(self.z + other.z, self.y + other.y, self.x + other.x)

    def elementwise_max(self, other: CropMargin) -> CropMargin:
        return CropMargin(max(self.z, other.z), max(self.y, other.y), max(self.x, other.x))


def make_rng(seed: Optional[int] = None) -> np.random.Generator:
    """Create a fast, fork-safe SFC64 NumPy Generator."""
    return np.random.Generator(np.random.SFC64(seed))


def center_crop_5d(tensor: torch.Tensor, out_shape: Shape3D) -> torch.Tensor:
    """Center-crop a ``(B, C, D, H, W)`` tensor to ``out_shape`` (no-op if equal)."""
    in_shape = (int(tensor.shape[-3]), int(tensor.shape[-2]), int(tensor.shape[-1]))
    if in_shape == out_shape:
        return tensor
    if any(i < o for i, o in zip(in_shape, out_shape)):
        raise ValueError(
            f"Cannot center-crop tensor of spatial shape {in_shape} to larger {out_shape}"
        )
    sz = (in_shape[0] - out_shape[0]) // 2
    sy = (in_shape[1] - out_shape[1]) // 2
    sx = (in_shape[2] - out_shape[2]) // 2
    return tensor[
        ...,
        sz : sz + out_shape[0],
        sy : sy + out_shape[1],
        sx : sx + out_shape[2],
    ]


class BatchTransform:
    """Stateless GPU-first batched augmentation transform.

    Subclasses never mutate ``self`` during execution. Random parameters for an
    entire batch of size ``B`` are sampled in ``plan()`` using an explicit
    ``np.random.Generator`` and applied in ``apply()`` using vectorized PyTorch
    operations (running on CUDA or CPU).
    """

    def required_margin(self, patch_size: Shape3D) -> CropMargin:
        """Return symmetric halo ``(mz, my, mx)`` desired before this transform."""
        return CropMargin(0, 0, 0)

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> Any:
        """Draw per-sample parameters for a batch without touching tensors."""
        return None

    def apply(self, batch: BatchSample, params: Any) -> BatchSample:
        """Apply planned transform to a batch dict of ``(B, C, D, H, W)`` tensors."""
        raise NotImplementedError

    def __call__(
        self,
        batch: BatchSample,
        *,
        out_shape: Optional[Shape3D] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> BatchSample:
        img = batch["image"]
        if img.ndim != 5:
            raise ValueError(f"Expected 5D (B, C, D, H, W) tensor for 'image', got {img.shape}")
        b = int(img.shape[0])
        in_shape = (int(img.shape[2]), int(img.shape[3]), int(img.shape[4]))
        target_shape = in_shape if out_shape is None else out_shape
        gen = make_rng() if rng is None else rng
        params = self.plan(b, in_shape, target_shape, gen)
        return self.apply(batch, params)


class Compose(BatchTransform):
    """Sequential composition of :class:`BatchTransform` modules.

    Computes the combined ``CropMargin`` across all spatial transforms and
    automatically center-crops back to ``out_shape`` if a transform did not
    already consume the halo (e.g., when a continuous warp is inactive).
    """

    def __init__(self, transforms: Sequence[BatchTransform]) -> None:
        self.transforms: List[BatchTransform] = list(transforms)

    def required_margin(self, patch_size: Shape3D) -> CropMargin:
        margin = CropMargin(0, 0, 0)
        for tfm in reversed(self.transforms):
            if getattr(tfm, "symmetry", None) == "iso3d" and (
                patch_size[0] == patch_size[1] == patch_size[2]
            ):
                m_iso = max(margin.z, margin.y, margin.x)
                margin = CropMargin(m_iso, m_iso, m_iso)
            elif getattr(tfm, "symmetry", None) == "aniso2d" and patch_size[1] == patch_size[2]:
                m_xy = max(margin.y, margin.x)
                margin = CropMargin(margin.z, m_xy, m_xy)
            margin = margin + tfm.required_margin(margin.expand_shape(patch_size))
        return margin

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> Tuple[List[Any], Shape3D]:
        n = len(self.transforms)
        suffix_margins: List[CropMargin] = [CropMargin(0, 0, 0)] * (n + 1)
        for i in range(n - 1, -1, -1):
            next_m = suffix_margins[i + 1]
            tfm_i = self.transforms[i]
            if getattr(tfm_i, "symmetry", None) == "iso3d" and (
                out_shape[0] == out_shape[1] == out_shape[2]
            ):
                m_iso = max(next_m.z, next_m.y, next_m.x)
                next_m = CropMargin(m_iso, m_iso, m_iso)
                suffix_margins[i + 1] = next_m
            elif getattr(tfm_i, "symmetry", None) == "aniso2d" and out_shape[1] == out_shape[2]:
                m_xy = max(next_m.y, next_m.x)
                next_m = CropMargin(next_m.z, m_xy, m_xy)
                suffix_margins[i + 1] = next_m
            m = tfm_i.required_margin(next_m.expand_shape(out_shape))
            suffix_margins[i] = m + next_m

        plans: List[Any] = []
        cur_shape = in_shape
        for i, tfm in enumerate(self.transforms):
            if getattr(tfm, "consumes_margin", False):
                desired = suffix_margins[i + 1].expand_shape(out_shape)
                step_out: Shape3D = (
                    min(cur_shape[0], desired[0]),
                    min(cur_shape[1], desired[1]),
                    min(cur_shape[2], desired[2]),
                )
                if getattr(tfm, "symmetry", None) == "iso3d" and (
                    out_shape[0] == out_shape[1] == out_shape[2]
                ):
                    side = min(step_out)
                    step_out = (side, side, side)
                elif getattr(tfm, "symmetry", None) == "aniso2d" and out_shape[1] == out_shape[2]:
                    side_xy = min(step_out[1], step_out[2])
                    step_out = (step_out[0], side_xy, side_xy)
            else:
                step_out = cur_shape
            p = tfm.plan(batch_size, cur_shape, step_out, rng)
            plans.append(p)
            cur_shape = step_out
        return plans, out_shape

    def apply(self, batch: BatchSample, params: Tuple[List[Any], Shape3D]) -> BatchSample:
        plans, out_shape = params
        sample = dict(batch)
        for tfm, p in zip(self.transforms, plans):
            sample = tfm.apply(sample, p)
        # Ensure final output matches requested out_shape even if no transform cropped.
        img = sample["image"]
        if (int(img.shape[-3]), int(img.shape[-2]), int(img.shape[-1])) != out_shape:
            for k, v in list(sample.items()):
                if torch.is_tensor(v) and v.ndim == 5:
                    sample[k] = center_crop_5d(v, out_shape)
        return sample


class OneOf(BatchTransform):
    """Per-sample mutually exclusive selection over a group of transforms.

    Matches DeepEM's ``Blend`` / PyTC's ``defect_mutex``: each sample ``b`` in
    the batch independently selects at most one transform from ``transforms``
    (or skips with probability ``1 - prob``).
    """

    def __init__(
        self,
        transforms: Sequence[BatchTransform],
        *,
        weights: Optional[Sequence[float]] = None,
        prob: float = 1.0,
    ) -> None:
        if not transforms:
            raise ValueError("OneOf requires at least one transform")
        self.transforms: List[BatchTransform] = list(transforms)
        w: np.ndarray
        if weights is None:
            w = np.ones(len(self.transforms), dtype=np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.shape != (len(self.transforms),) or np.any(w < 0) or w.sum() <= 0:
                raise ValueError(f"Invalid OneOf weights: {weights}")
        self.probs = w / w.sum()
        self.prob = float(prob)

    def required_margin(self, patch_size: Shape3D) -> CropMargin:
        margin = CropMargin(0, 0, 0)
        for tfm in self.transforms:
            margin = margin.elementwise_max(tfm.required_margin(patch_size))
        return margin

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        fire = rng.random(batch_size) < self.prob
        choices = rng.choice(len(self.transforms), size=batch_size, p=self.probs)
        # Group sample indices by selected transform so each transform only runs
        # on the subset of batch elements that chose it.
        groups: Dict[int, Tuple[List[int], Any]] = {}
        for idx, tfm in enumerate(self.transforms):
            members = [b for b in range(batch_size) if fire[b] and int(choices[b]) == idx]
            if members:
                sub_plan = tfm.plan(len(members), in_shape, out_shape, rng)
                groups[idx] = (members, sub_plan)
        return {"groups": groups}

    def apply(self, batch: BatchSample, params: Dict[str, Any]) -> BatchSample:
        groups: Dict[int, Tuple[List[int], Any]] = params["groups"]
        if not groups:
            return batch
        # Clone mutated tensors once so subset writes never alias caller inputs.
        out: BatchSample = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        for idx, (members, sub_plan) in groups.items():
            sub_idx = torch.tensor(members, dtype=torch.long, device=out["image"].device)
            sub_batch: BatchSample = {
                k: (v.index_select(0, sub_idx) if torch.is_tensor(v) and v.ndim >= 1 else v)
                for k, v in out.items()
            }
            transformed = self.transforms[idx].apply(sub_batch, sub_plan)
            for k, v in transformed.items():
                if torch.is_tensor(v) and k in out and torch.is_tensor(out[k]):
                    out[k].index_copy_(0, sub_idx, v)
                else:
                    out[k] = v
        return out


__all__ = [
    "BatchSample",
    "BatchTransform",
    "Compose",
    "CropMargin",
    "OneOf",
    "Shape3D",
    "center_crop_5d",
    "make_rng",
]
