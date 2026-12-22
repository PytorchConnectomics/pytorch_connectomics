"""GPU-first single-pass fused 3D geometric transforms.

Composes exact discrete symmetries (16 anisotropic or 48 isotropic cube
symmetries), continuous 3D affine (rotate/scale/shear), and smooth elastic /
multi-octave simplex-style displacement fields into **one** ``F.grid_sample``
pass per tensor key, sampling directly from the ``CropMargin``-expanded crop
into the final output patch size (eliminating reflection border artifacts).

When neither affine nor elastic fires for any sample in the batch, executes a
zero-resample fast path (center-crop + exact permute/flip).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .spec import BatchSample, BatchTransform, CropMargin, Shape3D, center_crop_5d

SymmetryMode = Literal["none", "aniso2d", "iso3d"]
ElasticMode = Literal["coarse", "simplex"]


def _build_aniso_16_symmetries() -> Tuple[Tuple[Tuple[int, int, int], Tuple[int, int, int]], ...]:
    """All 16 anisotropic EM symmetries: {id, swap YX} x {flip Z} x {flip Y} x {flip X}."""
    out: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
    for perm in ((0, 1, 2), (0, 2, 1)):
        for s0, s1, s2 in itertools.product((1, -1), repeat=3):
            out.append((perm, (s0, s1, s2)))
    return tuple(out)


def _build_iso_48_symmetries() -> Tuple[Tuple[Tuple[int, int, int], Tuple[int, int, int]], ...]:
    """All 48 3D octahedral cube symmetries: 6 axis permutations x 8 sign flips."""
    out: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
    for p0, p1, p2 in itertools.permutations((0, 1, 2)):
        for s0, s1, s2 in itertools.product((1, -1), repeat=3):
            out.append(((p0, p1, p2), (s0, s1, s2)))
    return tuple(out)


ANISO_16_SYMMETRIES = _build_aniso_16_symmetries()
ISO_48_SYMMETRIES = _build_iso_48_symmetries()


def _symmetry_to_matrix(perm: Tuple[int, int, int], signs: Tuple[int, int, int]) -> np.ndarray:
    """3x3 signed permutation matrix mapping output (z, y, x) -> source (z, y, x)."""
    mat: np.ndarray = np.zeros((3, 3), dtype=np.float32)
    for out_ax, (src_ax, sgn) in enumerate(zip(perm, signs)):
        mat[src_ax, out_ax] = float(sgn)
    return mat


def _build_affine_matrix_3d(
    angles: Tuple[float, float, float],
    scales: Tuple[float, float, float],
    shears: Sequence[float],
) -> np.ndarray:
    """Build 3x3 linear transform in (z, y, x) coordinates.

    Matches the CPU convention:
    - ``angles = (rz, ry, rx)``: ``rz`` rotates in the YX plane around Z,
      ``ry`` in ZX around Y, ``rx`` in ZY around X.
    - ``scales = (sz, sy, sx)``: multiplicative zoom factors (``1 / scale``
      in pull coordinates so ``scale > 1`` zooms in).
    - ``shears``: 3 values ``(s_zy, s_zx, s_yz)`` or 6 values
      ``(s_zy, s_zx, s_yz, s_yx, s_xz, s_xy)``.
    """
    rz, ry, rx = angles
    cz, sz = math.cos(rz), math.sin(rz)
    cy, sy = math.cos(ry), math.sin(ry)
    cx, sx = math.cos(rx), math.sin(rx)

    # Rotation around Z (rotates YX plane), Y (rotates ZX), X (rotates ZY)
    rot_z = np.array([[1.0, 0.0, 0.0], [0.0, cz, -sz], [0.0, sz, cz]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_x = np.array([[cx, -sx, 0.0], [sx, cx, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = rot_z @ rot_y @ rot_x

    sh: np.ndarray = np.eye(3, dtype=np.float64)
    if len(shears) == 3:
        sh[0, 1], sh[0, 2], sh[1, 0] = shears[0], shears[1], shears[2]
    elif len(shears) == 6:
        sh[0, 1], sh[0, 2] = shears[0], shears[1]
        sh[1, 0], sh[1, 2] = shears[2], shears[3]
        sh[2, 0], sh[2, 1] = shears[4], shears[5]
    elif len(shears) != 0:
        raise ValueError(f"shear_range must have 0, 3, or 6 elements, got {len(shears)}")

    sc = np.diag([1.0 / scales[0], 1.0 / scales[1], 1.0 / scales[2]])
    return (rot @ sh @ sc).astype(np.float32)


def _apply_exact_symmetry_sample(
    tensor: torch.Tensor,
    perm: Tuple[int, int, int],
    signs: Tuple[int, int, int],
) -> torch.Tensor:
    """Zero-resample exact symmetry on a single ``(C, D, H, W)`` tensor."""
    x = tensor
    if perm != (0, 1, 2):
        # Map output axis i to source axis perm[i] (channel stays at dim 0)
        x = x.permute(0, perm[0] + 1, perm[1] + 1, perm[2] + 1)
    flip_dims = [ax + 1 for ax, sgn in enumerate(signs) if sgn < 0]
    if flip_dims:
        x = torch.flip(x, dims=flip_dims)
    return x


def _sample_nearest_int_5d(
    x: torch.Tensor,
    grid: torch.Tensor,
    *,
    oob_fill: int | float = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lossless integer nearest-neighbor 5D sampling (align_corners=False) with OOB mask.

    Never casts integer IDs through ``float32``, so 64-bit segment IDs (> 2^24)
    are preserved losslessly. Returns ``(warped, oob_mask)`` where ``oob_mask``
    has shape ``(B, D_out, H_out, W_out)`` and marks voxels whose source coordinate
    fell outside ``[0, N_in - 1]``.
    """
    b, c, d_in, h_in, w_in = x.shape
    d_out, h_out, w_out = int(grid.shape[1]), int(grid.shape[2]), int(grid.shape[3])

    ix = torch.round(((grid[..., 0] + 1.0) * float(w_in) - 1.0) * 0.5).to(torch.int64)
    iy = torch.round(((grid[..., 1] + 1.0) * float(h_in) - 1.0) * 0.5).to(torch.int64)
    iz = torch.round(((grid[..., 2] + 1.0) * float(d_in) - 1.0) * 0.5).to(torch.int64)

    oob = (ix < 0) | (ix >= w_in) | (iy < 0) | (iy >= h_in) | (iz < 0) | (iz >= d_in)

    ix = ix.clamp(0, w_in - 1)
    iy = iy.clamp(0, h_in - 1)
    iz = iz.clamp(0, d_in - 1)
    flat_idx = (iz * (h_in * w_in) + iy * w_in + ix).reshape(b, 1, -1).expand(b, c, -1)
    out = torch.gather(x.contiguous().reshape(b, c, -1), 2, flat_idx).reshape(
        b, c, d_out, h_out, w_out
    )

    orig_dtype = out.dtype
    uint16_dtype = getattr(torch, "uint16", None)
    if oob_fill < 0 and (
        orig_dtype in (torch.bool, torch.uint8)
        or (uint16_dtype is not None and orig_dtype == uint16_dtype)
    ):
        # Promote bool / unsigned integer segmentations to signed int32 so -1 ignore
        # sentinel is represented accurately without wrapping or becoming False/0.
        out = out.to(torch.int32)
        out = out.masked_fill(oob.unsqueeze(1), int(oob_fill))
    elif uint16_dtype is not None and orig_dtype == uint16_dtype:
        # PyTorch CPU does not implement masked_fill for uint16; fill via int32.
        out = out.to(torch.int32).masked_fill(oob.unsqueeze(1), int(oob_fill)).to(orig_dtype)
    else:
        fill_val: Any = bool(oob_fill) if out.dtype == torch.bool else oob_fill
        out = out.masked_fill(oob.unsqueeze(1), fill_val)
    return out, oob


class FusedSpatialWarp(BatchTransform):
    """Single-pass GPU spatial augmentation: symmetry + affine + elastic + crop.

    Consumes the ``CropMargin`` halo added by the dataset sampler so output
    voxels sample real EM tissue with zero reflection/zero-fill border artifacts.
    """

    consumes_margin: bool = True

    def __init__(
        self,
        *,
        symmetry: SymmetryMode = "none",
        symmetry_prob: float = 1.0,
        flip_prob: float = 0.0,
        flip_axes: Sequence[int] = (0, 1, 2),
        rotate90_prob: float = 0.0,
        rotate90_axes: Tuple[int, int] = (1, 2),
        permute_prob: float = 0.0,
        permute_axes: Sequence[int] | None = None,
        permute_include_identity: bool = True,
        rotate90_all_prob: float = 0.0,
        rotate90_all_axes: Sequence[int] | None = None,
        rotate90_all_include_identity: bool = True,
        affine_prob: float = 0.0,
        rotate_range: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale_range: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        shear_range: Sequence[float] = (0.0, 0.0, 0.0),
        elastic_prob: float = 0.0,
        elastic_mode: ElasticMode = "coarse",
        elastic_grid_size: Tuple[int, int, int] = (4, 8, 8),
        elastic_magnitude_range: Tuple[float, float] = (8.0, 16.0),
        elastic_in_plane_only: bool = False,
        simplex_octaves: int = 3,
        simplex_gain: float = 0.5,
        max_margin: Tuple[int, int, int] = (8, 32, 32),
        image_keys: Sequence[str] = ("image",),
        label_keys: Sequence[str] = ("label", "mask"),
        continuous_aux_keys: Sequence[str] = ("label_aux",),
    ) -> None:
        if symmetry not in ("none", "aniso2d", "iso3d"):
            raise ValueError(f"Unsupported symmetry mode: {symmetry!r}")
        if elastic_mode not in ("coarse", "simplex"):
            raise ValueError(f"Unsupported elastic_mode: {elastic_mode!r}")

        self.symmetry: SymmetryMode = symmetry
        self.symmetry_prob = float(symmetry_prob)
        self.flip_prob = float(flip_prob)
        self.flip_axes = tuple(int(a) for a in flip_axes)
        self.rotate90_prob = float(rotate90_prob)
        self.rotate90_axes = (int(rotate90_axes[0]), int(rotate90_axes[1]))
        self.permute_prob = float(permute_prob)
        self.permute_axes = (
            tuple(int(a) for a in permute_axes) if permute_axes is not None else None
        )
        self.permute_include_identity = bool(permute_include_identity)
        self.rotate90_all_prob = float(rotate90_all_prob)
        self.rotate90_all_axes = (
            tuple(int(a) for a in rotate90_all_axes) if rotate90_all_axes is not None else None
        )
        self.rotate90_all_include_identity = bool(rotate90_all_include_identity)

        self.affine_prob = float(affine_prob)
        self.rotate_range = tuple(float(v) for v in rotate_range)
        self.scale_range = tuple(float(v) for v in scale_range)
        self.shear_range = tuple(float(v) for v in shear_range)

        self.elastic_prob = float(elastic_prob)
        self.elastic_mode: ElasticMode = elastic_mode
        self.elastic_grid_size = tuple(int(v) for v in elastic_grid_size)
        self.elastic_magnitude_range = (
            float(elastic_magnitude_range[0]),
            float(elastic_magnitude_range[1]),
        )
        self.elastic_in_plane_only = bool(elastic_in_plane_only)
        self.simplex_octaves = int(simplex_octaves)
        self.simplex_gain = float(simplex_gain)
        self.max_margin = (int(max_margin[0]), int(max_margin[1]), int(max_margin[2]))

        self.image_keys = tuple(image_keys)
        self.label_keys = tuple(label_keys)
        self.continuous_aux_keys = tuple(continuous_aux_keys)

    def required_margin(self, patch_size: Shape3D) -> CropMargin:
        mz, my, mx = 0, 0, 0
        if self.elastic_prob > 0.0 and self.elastic_magnitude_range[1] > 0.0:
            # Control-point Gaussian displacement is mostly within ~1.25 * mag.
            emag = int(math.ceil(self.elastic_magnitude_range[1]))
            if not self.elastic_in_plane_only:
                mz += min(emag, max(2, patch_size[0] // 8))
            my += emag
            mx += emag

        if self.affine_prob > 0.0:
            d, h, w = patch_size
            # Conservative expansion for zoom-out (1 / (1 - s)) + small rotation/shear.
            sz, sy, sx = self.scale_range
            rz, ry, rx = self.rotate_range
            sh_max = max((abs(v) for v in self.shear_range), default=0.0)
            # Only add rotation margin for small/moderate rotations; full 180-deg
            # BANIS cubes cap via max_margin to keep crop size bounded.
            mz += int(
                math.ceil(
                    0.5 * d * (sz / max(1.0 - sz, 0.5) + min(abs(ry) + abs(rx), 0.5) + 0.5 * sh_max)
                )
            )
            my += int(
                math.ceil(
                    0.5 * h * (sy / max(1.0 - sy, 0.5) + min(abs(rz) + abs(rx), 0.5) + 0.5 * sh_max)
                )
            )
            mx += int(
                math.ceil(
                    0.5 * w * (sx / max(1.0 - sx, 0.5) + min(abs(rz) + abs(ry), 0.5) + 0.5 * sh_max)
                )
            )

        return CropMargin(
            min(mz, self.max_margin[0]),
            min(my, self.max_margin[1]),
            min(mx, self.max_margin[2]),
        )

    def _sample_symmetry(
        self, rng: np.random.Generator, out_shape: Shape3D
    ) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        if self.symmetry == "iso3d":
            if out_shape[0] != out_shape[1] or out_shape[1] != out_shape[2]:
                raise ValueError(f"symmetry='iso3d' requires cubic output shape, got {out_shape}")
            if rng.random() < self.symmetry_prob:
                return ISO_48_SYMMETRIES[int(rng.integers(0, 48))]
            return (0, 1, 2), (1, 1, 1)

        if self.symmetry == "aniso2d":
            if out_shape[1] != out_shape[2]:
                raise ValueError(f"symmetry='aniso2d' requires square XY shape, got {out_shape}")
            if rng.random() < self.symmetry_prob:
                return ANISO_16_SYMMETRIES[int(rng.integers(0, 16))]
            return (0, 1, 2), (1, 1, 1)

        # Explicit canonical order when symmetry='none':
        # 1) axis_permute -> 2) rotate90_all -> 3) flip -> 4) rotate90
        perm = [0, 1, 2]
        signs = [1, 1, 1]

        def _apply_rot90(a0: int, a1: int, k: int) -> None:
            k_mod = k % 4
            if k_mod == 1:
                perm[a0], perm[a1] = perm[a1], perm[a0]
                signs[a0], signs[a1] = -signs[a1], signs[a0]
            elif k_mod == 2:
                signs[a0] *= -1
                signs[a1] *= -1
            elif k_mod == 3:
                perm[a0], perm[a1] = perm[a1], perm[a0]
                signs[a0], signs[a1] = signs[a1], -signs[a0]

        if self.permute_prob > 0.0 and rng.random() < self.permute_prob:
            cand_axes = (
                sorted(set(self.permute_axes)) if self.permute_axes is not None else [0, 1, 2]
            )
            if len(cand_axes) >= 2 and len({out_shape[a] for a in cand_axes}) == 1:
                if self.permute_include_identity:
                    cand_perms = list(itertools.permutations(cand_axes))
                else:
                    cand_perms = [
                        p for p in itertools.permutations(cand_axes) if list(p) != cand_axes
                    ]
                if cand_perms:
                    chosen_p = cand_perms[int(rng.integers(0, len(cand_perms)))]
                    new_perm = list(perm)
                    new_signs = list(signs)
                    for dst_ax, src_ax in zip(cand_axes, chosen_p):
                        new_perm[dst_ax] = perm[src_ax]
                        new_signs[dst_ax] = signs[src_ax]
                    perm = new_perm
                    signs = new_signs

        if self.rotate90_all_prob > 0.0 and rng.random() < self.rotate90_all_prob:
            cand_axes = (
                sorted(set(self.rotate90_all_axes))
                if self.rotate90_all_axes is not None
                else [0, 1, 2]
            )
            if len(cand_axes) >= 2 and len({out_shape[a] for a in cand_axes}) == 1:
                planes = ((2, 1), (2, 0), (1, 0))
                cand_set = set(cand_axes)
                allowed_planes = [p for p in planes if p[0] in cand_set and p[1] in cand_set]
                if allowed_planes:
                    if self.rotate90_all_include_identity:
                        ks = [int(rng.integers(0, 4)) for _ in allowed_planes]
                    else:
                        non_id_ks = [
                            tup
                            for tup in itertools.product(range(4), repeat=len(allowed_planes))
                            if any(tup)
                        ]
                        ks = list(non_id_ks[int(rng.integers(0, len(non_id_ks)))])
                    for (a0, a1), k in zip(allowed_planes, ks):
                        if k:
                            _apply_rot90(a0, a1, k)

        if self.flip_prob > 0.0:
            for ax in self.flip_axes:
                norm_ax = ax + 3 if ax < 0 else ax
                if 0 <= norm_ax < 3 and rng.random() < self.flip_prob:
                    signs[norm_ax] *= -1

        if self.rotate90_prob > 0.0 and rng.random() < self.rotate90_prob:
            a0, a1 = self.rotate90_axes
            if out_shape[a0] == out_shape[a1]:
                k = int(rng.integers(1, 4))
                _apply_rot90(a0, a1, k)

        return (perm[0], perm[1], perm[2]), (signs[0], signs[1], signs[2])

    def plan(
        self,
        batch_size: int,
        in_shape: Shape3D,
        out_shape: Shape3D,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        perms: List[Tuple[int, int, int]] = []
        signs_list: List[Tuple[int, int, int]] = []
        matrices: np.ndarray = np.zeros((batch_size, 3, 3), dtype=np.float32)
        affine_active: np.ndarray = np.zeros(batch_size, dtype=bool)
        elastic_active: np.ndarray = np.zeros(batch_size, dtype=bool)
        elastic_mags: np.ndarray = np.zeros(batch_size, dtype=np.float32)

        for b in range(batch_size):
            perm, signs = self._sample_symmetry(rng, out_shape)
            perms.append(perm)
            signs_list.append(signs)
            p_mat = _symmetry_to_matrix(perm, signs)

            if self.affine_prob > 0.0 and rng.random() < self.affine_prob:
                affine_active[b] = True
                r0, r1, r2 = self.rotate_range
                angles: Tuple[float, float, float] = (
                    float(rng.uniform(-r0, r0)) if r0 > 0.0 else 0.0,
                    float(rng.uniform(-r1, r1)) if r1 > 0.0 else 0.0,
                    float(rng.uniform(-r2, r2)) if r2 > 0.0 else 0.0,
                )
                s0, s1, s2 = self.scale_range
                scales: Tuple[float, float, float] = (
                    float(rng.uniform(max(0.1, 1.0 - s0), 1.0 + s0)) if s0 > 0.0 else 1.0,
                    float(rng.uniform(max(0.1, 1.0 - s1), 1.0 + s1)) if s1 > 0.0 else 1.0,
                    float(rng.uniform(max(0.1, 1.0 - s2), 1.0 + s2)) if s2 > 0.0 else 1.0,
                )
                shears = tuple(
                    float(rng.uniform(-s, s)) if s > 0.0 else 0.0 for s in self.shear_range
                )
                a_mat = _build_affine_matrix_3d(angles, scales, shears)
                matrices[b] = p_mat @ a_mat
            else:
                matrices[b] = p_mat

            if self.elastic_prob > 0.0 and rng.random() < self.elastic_prob:
                elastic_active[b] = True
                lo, hi = self.elastic_magnitude_range
                elastic_mags[b] = float(rng.uniform(lo, hi)) if hi > lo else lo

        # Deterministic torch seed derived from rng so elastic control points are
        # reproducible on both CPU and CUDA without transferring large noise fields.
        elastic_seed = int(rng.integers(0, 2**31 - 1))

        return {
            "in_shape": in_shape,
            "out_shape": out_shape,
            "perms": perms,
            "signs": signs_list,
            "matrices": matrices,
            "any_continuous": bool(affine_active.any() or elastic_active.any()),
            "any_elastic": bool(elastic_active.any()),
            "elastic_active": elastic_active,
            "elastic_mags": elastic_mags,
            "elastic_seed": elastic_seed,
        }

    def _build_elastic_displacement(
        self,
        batch_size: int,
        out_shape: Shape3D,
        elastic_active: np.ndarray,
        elastic_mags: np.ndarray,
        seed: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Build smooth ``(B, 3, D_out, H_out, W_out)`` voxel displacement on device."""
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        gz, gy, gx = self.elastic_grid_size
        active_t = torch.as_tensor(elastic_active, device=device, dtype=torch.float32)
        mags_t = torch.as_tensor(elastic_mags, device=device, dtype=torch.float32) * active_t
        scale = mags_t.view(batch_size, 1, 1, 1, 1)

        if self.elastic_mode == "coarse":
            ctrl = torch.randn(
                (batch_size, 3, gz, gy, gx), generator=gen, device=device, dtype=torch.float32
            ).clamp_(-3.0, 3.0)
            # Normalize std so magnitude directly controls typical voxel displacement.
            ctrl = ctrl * (scale * 0.5)
            if self.elastic_in_plane_only:
                ctrl[:, 0].zero_()
            return F.interpolate(ctrl, size=out_shape, mode="trilinear", align_corners=True)

        # Multi-octave fractal displacement field (Simplex-style smooth multi-scale fBm)
        disp = torch.zeros((batch_size, 3, *out_shape), device=device, dtype=torch.float32)
        amp = 1.0
        amp_sum = 0.0
        for octave in range(max(1, self.simplex_octaves)):
            freq = 1 << octave
            ogz = max(2, min(out_shape[0], gz * freq))
            ogy = max(2, min(out_shape[1], gy * freq))
            ogx = max(2, min(out_shape[2], gx * freq))
            ctrl = torch.randn(
                (batch_size, 3, ogz, ogy, ogx), generator=gen, device=device, dtype=torch.float32
            ).clamp_(-3.0, 3.0)
            if self.elastic_in_plane_only:
                ctrl[:, 0].zero_()
            up = F.interpolate(ctrl, size=out_shape, mode="trilinear", align_corners=True)
            disp.add_(up, alpha=amp)
            amp_sum += amp
            amp *= self.simplex_gain
        disp.mul_(scale * (0.5 / max(amp_sum, 1e-6)))
        return disp

    def _build_sampling_grid(
        self,
        params: Dict[str, Any],
        device: torch.device,
    ) -> torch.Tensor:
        """Build ``(B, D_out, H_out, W_out, 3)`` normalized grid for ``F.grid_sample``."""
        d_in, h_in, w_in = params["in_shape"]
        d_out, h_out, w_out = params["out_shape"]
        mats = torch.as_tensor(params["matrices"], device=device, dtype=torch.float32)  # (B, 3, 3)
        b = mats.shape[0]

        oz = torch.arange(d_out, device=device, dtype=torch.float32) - 0.5 * (d_out - 1)
        oy = torch.arange(h_out, device=device, dtype=torch.float32) - 0.5 * (h_out - 1)
        ox = torch.arange(w_out, device=device, dtype=torch.float32) - 0.5 * (w_out - 1)

        # Separable affine coordinate evaluation (B, D, H, W)
        # m[b, r, 0]*oz + m[b, r, 1]*oy + m[b, r, 2]*ox
        oz_v = oz.view(1, d_out, 1, 1)
        oy_v = oy.view(1, 1, h_out, 1)
        ox_v = ox.view(1, 1, 1, w_out)

        sz = (
            mats[:, 0, 0].view(b, 1, 1, 1) * oz_v
            + mats[:, 0, 1].view(b, 1, 1, 1) * oy_v
            + mats[:, 0, 2].view(b, 1, 1, 1) * ox_v
        )
        sy = (
            mats[:, 1, 0].view(b, 1, 1, 1) * oz_v
            + mats[:, 1, 1].view(b, 1, 1, 1) * oy_v
            + mats[:, 1, 2].view(b, 1, 1, 1) * ox_v
        )
        sx = (
            mats[:, 2, 0].view(b, 1, 1, 1) * oz_v
            + mats[:, 2, 1].view(b, 1, 1, 1) * oy_v
            + mats[:, 2, 2].view(b, 1, 1, 1) * ox_v
        )

        if params["any_elastic"]:
            disp = self._build_elastic_displacement(
                b,
                params["out_shape"],
                params["elastic_active"],
                params["elastic_mags"],
                params["elastic_seed"],
                device,
            )
            sz = sz + disp[:, 0]
            sy = sy + disp[:, 1]
            sx = sx + disp[:, 2]

        # Exact align_corners=False normalization:
        # idx = offset + (N_in - 1)/2  =>  u = 2*(idx + 0.5)/N_in - 1 = 2*offset/N_in
        # If (N_in - N_out) is odd, align to the same floor-center slice as center_crop_5d.
        off_z = -0.5 if ((d_in - d_out) & 1) else 0.0
        off_y = -0.5 if ((h_in - h_out) & 1) else 0.0
        off_x = -0.5 if ((w_in - w_out) & 1) else 0.0

        gz = (sz + off_z) * (2.0 / float(d_in))
        gy = (sy + off_y) * (2.0 / float(h_in))
        gx = (sx + off_x) * (2.0 / float(w_in))

        # PyTorch 5D grid_sample expects last dim ordered (x, y, z)
        return torch.stack((gx, gy, gz), dim=-1)

    def apply(self, batch: BatchSample, params: Dict[str, Any]) -> BatchSample:
        out_shape: Shape3D = params["out_shape"]
        sample = dict(batch)
        device = sample["image"].device

        if not params["any_continuous"]:
            # Zero-resample fast path: exact center-crop + per-sample permute/flip
            perms = params["perms"]
            signs_list = params["signs"]
            all_identity = all(p == (0, 1, 2) and s == (1, 1, 1) for p, s in zip(perms, signs_list))
            for k in self.image_keys + self.label_keys + self.continuous_aux_keys:
                if k not in sample or sample[k] is None:
                    continue
                x = center_crop_5d(sample[k], out_shape)
                if not all_identity:
                    x = torch.stack(
                        [
                            _apply_exact_symmetry_sample(x[b], perms[b], signs_list[b])
                            for b in range(x.shape[0])
                        ],
                        dim=0,
                    )
                sample[k] = x
            return sample

        grid = self._build_sampling_grid(params, device)

        for k in self.image_keys + self.continuous_aux_keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k]
            orig_dtype = x.dtype
            warped = F.grid_sample(
                x.float(),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            sample[k] = warped.to(dtype=orig_dtype) if orig_dtype != torch.float32 else warped

        for k in self.label_keys:
            if k not in sample or sample[k] is None:
                continue
            x = sample[k]
            # Label OOB voxels MUST receive the -1 ignore sentinel (even for boolean
            # labels, which are promoted to int32 so OOB never becomes valid background 0).
            # Mask OOB receives 0 / False.
            oob_fill: int | float = 0 if k == "mask" else -1
            warped, _oob = _sample_nearest_int_5d(x, grid, oob_fill=oob_fill)
            sample[k] = warped

        return sample


__all__ = [
    "ANISO_16_SYMMETRIES",
    "ElasticMode",
    "FusedSpatialWarp",
    "ISO_48_SYMMETRIES",
    "SymmetryMode",
]
