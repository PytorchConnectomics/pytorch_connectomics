"""Bridge between PyTC YAML configs and the isolated ``connectomics.augment`` package.

Kept strictly outside ``connectomics/augment/`` so the core GPU augmentor has
zero dependency on PyTC config schemas, MONAI, or Lightning.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, cast

import numpy as np
import torch

from connectomics.augment import (
    BoxOcclusion,
    BrightnessContrastGamma,
    Compose,
    CropMargin,
    FusedSpatialWarp,
    GaussianNoise,
    GPUTargetGenerator,
    LostSection,
    OneOf,
    OutOfFocusBlur,
    Shape3D,
    SliceDropAll,
    SliceDropZ,
    SliceShiftAll,
    SliceShiftZ,
    make_rng,
    normalize_image_gpu,
    relabel_patch_local,
)

_SUPPORTED_NATIVE_LOADERS = frozenset({"preloaded", "lazy_zarr", "lazy_h5"})
_SUPPORTED_NATIVE_TARGETS = frozenset({"affinity", "binary"})
_SUPPORTED_AFFINITY_KWARGS = frozenset(
    {"offsets", "long_range", "affinity_mode", "semantic", "erosion"}
)
_SUPPORTED_BINARY_KWARGS = frozenset({"segment_id", "erosion"})
_UNSUPPORTED_NATIVE_AUGS = (
    "aligned_intensity",
    "label_appearance",
    "view_dropout",
    "cut_noise",
    "cut_blur",
    "stripe",
    "mixup",
    "copy_paste",
)


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_tuple2_float(val: Any, default: Tuple[float, float]) -> Tuple[float, float]:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return (f, f)
    vals = [float(v) for v in val]
    return (vals[0], vals[1])


def _as_tuple2_int(val: Any, default: Tuple[int, int]) -> Tuple[int, int]:
    if val is None:
        return default
    vals = [int(v) for v in val]
    return (vals[0], vals[1])


def _as_tuple3_float(val: Any, default: Tuple[float, float, float]) -> Tuple[float, float, float]:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return (f, f, f)
    vals = [float(v) for v in val]
    if len(vals) == 1:
        return (vals[0], vals[0], vals[0])
    return (vals[0], vals[1], vals[2])


def _as_axis_tuple(val: Any, default: Tuple[int, ...] = (0, 1, 2)) -> Tuple[int, ...]:
    if val is None:
        return default
    if isinstance(val, str):
        if val.strip().lower() == "random":
            return (0, 1, 2)
        raise ValueError(f"Unsupported spatial_axis specification: {val!r}")
    if isinstance(val, int):
        return (int(val),)
    return tuple(int(v) for v in val)


def _extract_target_context(cfg: Any) -> Tuple[Shape3D, Shape3D]:
    dl_cfg = _cfg_get(_cfg_get(cfg, "data", None), "dataloader", None)
    raw = _cfg_get(dl_cfg, "target_context", None) or []
    vals = [int(v) for v in raw]
    if not vals:
        return (0, 0, 0), (0, 0, 0)
    if len(vals) == 3:
        return (0, 0, 0), (vals[0], vals[1], vals[2])
    if len(vals) == 6:
        return (vals[0], vals[1], vals[2]), (vals[3], vals[4], vals[5])
    raise ValueError(
        f"data.dataloader.target_context must have length 0, 3, or 6 for 3D native backend; got {raw}"
    )


def _extract_label_targets(cfg: Any) -> List[Dict[str, Any]]:
    label_cfg = _cfg_get(_cfg_get(cfg, "data", None), "label_transform", None)
    raw_targets = _cfg_get(label_cfg, "targets", None) or []
    parsed: List[Dict[str, Any]] = []
    for entry in raw_targets:
        if isinstance(entry, str):
            parsed.append({"name": entry, "kwargs": {}, "output_key": None})
        else:
            name = (
                _cfg_get(entry, "name", None)
                or _cfg_get(entry, "task", None)
                or _cfg_get(entry, "type", None)
            )
            kwargs = _cfg_get(entry, "kwargs", None) or {}
            output_key = _cfg_get(entry, "output_key", None)
            parsed.append({"name": str(name), "kwargs": dict(kwargs), "output_key": output_key})
    return parsed


def _is_valid_norm_mode(mode: str) -> bool:
    m = str(mode or "none").strip().lower()
    if m in ("none", "0-1", "normal", "zscore", "aligned-u8", "aligned-u10"):
        return True
    if m.startswith("divide-"):
        try:
            return float(m.split("-", 1)[1]) > 0.0
        except ValueError:
            return False
    return False


def validate_native_backend_config(
    cfg: Any,
    *,
    loader_kind: Optional[str] = None,
) -> None:
    """Validate that a PyTC config is fully supported by ``data.augmentation.backend='native'``.

    Fails fast at startup instead of silently dropping features, changing physical
    resolution, or running augmentation twice on unsupported loaders.
    """
    if loader_kind is not None and loader_kind not in _SUPPORTED_NATIVE_LOADERS:
        raise ValueError(
            f"data.augmentation.backend='native' is only supported with loaders "
            f"{sorted(_SUPPORTED_NATIVE_LOADERS)}, got loader_kind={loader_kind!r}. "
            "Enable use_preloaded_cache_train, use_lazy_zarr, or use_lazy_h5, or set "
            "data.augmentation.backend='monai'."
        )

    data_cfg = _cfg_get(cfg, "data", None)
    dl_cfg = _cfg_get(data_cfg, "dataloader", None)
    dt_cfg = _cfg_get(data_cfg, "data_transform", None)
    aug_cfg = _cfg_get(data_cfg, "augmentation", None)
    img_cfg = _cfg_get(data_cfg, "image_transform", None)
    lbl_cfg = _cfg_get(data_cfg, "label_transform", None)
    nnunet_cfg = _cfg_get(data_cfg, "nnunet_preprocessing", None)

    patch_size_raw = _cfg_get(dl_cfg, "patch_size", None)
    if patch_size_raw is None or len(patch_size_raw) != 3:
        raise ValueError(
            "data.augmentation.backend='native' currently supports 3D patches only; "
            f"got data.dataloader.patch_size={patch_size_raw!r}."
        )

    # Validate read_downscale / explicit resize (never silently skip resampling).
    read_downscale = _cfg_get(dl_cfg, "read_downscale", 1.0)
    if isinstance(read_downscale, Sequence) and not isinstance(read_downscale, (str, bytes)):
        factors = [float(v) for v in read_downscale]
    else:
        factors = [float(read_downscale)]
    if any(abs(f - 1.0) > 1e-6 for f in factors):
        raise ValueError(
            "data.augmentation.backend='native' does not yet support non-unit "
            f"data.dataloader.read_downscale={read_downscale!r}. Use backend='monai'."
        )
    explicit_resize = _cfg_get(dt_cfg, "resize", None)
    if explicit_resize:
        raise ValueError(
            "data.augmentation.backend='native' does not yet support "
            f"data.data_transform.resize={explicit_resize!r}. Use backend='monai'."
        )

    if bool(_cfg_get(nnunet_cfg, "enabled", False)):
        raise ValueError(
            "data.augmentation.backend='native' cannot be combined with "
            "data.nnunet_preprocessing.enabled=true (would bypass resampling or double-normalize)."
        )

    norm_mode = str(_cfg_get(img_cfg, "normalize", "0-1"))
    if not _is_valid_norm_mode(norm_mode):
        raise ValueError(
            f"data.augmentation.backend='native' does not support "
            f"data.image_transform.normalize={norm_mode!r}."
        )

    # Validate augmentations (reject enabled transforms that native does not implement).
    for aug_name in _UNSUPPORTED_NATIVE_AUGS:
        sub = _cfg_get(aug_cfg, aug_name, None)
        if bool(_cfg_get(sub, "enabled", False)):
            raise ValueError(
                f"data.augmentation.backend='native' does not implement "
                f"data.augmentation.{aug_name} (enabled=true). Disable it or use backend='monai'."
            )

    # Validate label_transform options and targets.
    if _cfg_get(lbl_cfg, "stack_outputs", True) is False:
        raise ValueError(
            "data.augmentation.backend='native' requires data.label_transform.stack_outputs=true."
        )
    if bool(_cfg_get(lbl_cfg, "retain_original", False)):
        raise ValueError(
            "data.augmentation.backend='native' does not support "
            "data.label_transform.retain_original=true."
        )
    if _cfg_get(lbl_cfg, "erosion_pre_augment", None):
        raise ValueError(
            "data.augmentation.backend='native' does not support "
            "data.label_transform.erosion_pre_augment. Use backend='monai'."
        )

    for spec in _extract_label_targets(cfg):
        name = str(spec["name"]).strip().lower()
        if name not in _SUPPORTED_NATIVE_TARGETS:
            raise ValueError(
                f"data.augmentation.backend='native' does not support label target {name!r} "
                f"(supported: {sorted(_SUPPORTED_NATIVE_TARGETS)}). Use backend='monai'."
            )
        if spec.get("output_key") is not None:
            raise ValueError(
                f"data.augmentation.backend='native' does not support custom target "
                f"output_key={spec['output_key']!r}."
            )
        allowed_kw = _SUPPORTED_AFFINITY_KWARGS if name == "affinity" else _SUPPORTED_BINARY_KWARGS
        unknown_kw = set(spec.get("kwargs") or {}) - allowed_kw
        if unknown_kw:
            raise ValueError(
                f"data.augmentation.backend='native' does not support kwargs {sorted(unknown_kw)} "
                f"on target {name!r}. Use backend='monai'."
            )


class NativeCPUSamplePrep:
    """Lightweight CPU worker transform for the GPU-first native backend.

    Workers perform zero heavy spatial/intensity augmentation: they ensure
    contiguous ``(C, D, H, W)`` tensors, optionally run connected-component
    relabeling when ``label_transform.relabel_connected_components=true``, and
    apply fast patch-local compaction for large integer IDs.
    """

    def __init__(
        self,
        *,
        relabel_connected_components: bool = False,
        relabel_connectivity: int = 6,
        preserve_ids: bool = False,
    ) -> None:
        self.relabel_connected_components = bool(relabel_connected_components)
        self.relabel_connectivity = int(relabel_connectivity)
        self.preserve_ids = bool(preserve_ids)

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        out: Dict[str, Any] = {}
        for k, v in sample.items():
            if v is None:
                continue
            if torch.is_tensor(v):
                arr = v.detach().cpu().numpy()
            elif isinstance(v, np.ndarray):
                arr = v
            else:
                out[k] = v
                continue

            if arr.ndim == 3:
                arr = arr[None, ...]

            if k == "label":
                if self.relabel_connected_components:
                    if np.issubdtype(arr.dtype, np.floating):
                        raise TypeError(
                            "label_transform.relabel_connected_components requires integer or "
                            f"boolean labels, got dtype={arr.dtype}."
                        )
                    if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.integer):
                        import cc3d

                        seg = arr[0] if arr.ndim == 4 and arr.shape[0] == 1 else arr
                        if seg.dtype == np.bool_:
                            invalid = np.zeros(seg.shape, dtype=bool)
                            pos_only = seg.astype(np.uint8, copy=False)
                        else:
                            invalid = seg < 0
                            pos_only = np.where(seg > 0, seg, 0)
                        relabeled = cc3d.connected_components(
                            np.ascontiguousarray(pos_only),
                            connectivity=self.relabel_connectivity,
                            out_dtype=np.uint32,
                        ).astype(np.int32, copy=False)
                        if np.any(invalid):
                            relabeled[invalid] = -1
                        arr = (
                            relabeled[None, ...]
                            if (arr.ndim == 4 and arr.shape[0] == 1)
                            else relabeled
                        )
                elif self.preserve_ids and np.issubdtype(arr.dtype, np.unsignedinteger):
                    # PyTorch CPU lacks comparison/masked_fill kernels for uint16/uint32/uint64.
                    if (
                        arr.dtype == np.uint64
                        and arr.size > 0
                        and int(arr.max()) > np.iinfo(np.int64).max
                    ):
                        raise OverflowError(
                            "uint64 label exceeds int64 range with preserve_ids=True."
                        )
                    arr = arr.astype(np.int64, copy=False)
                elif not self.preserve_ids and np.issubdtype(arr.dtype, np.integer):
                    arr = relabel_patch_local(arr)
            elif k == "image" and arr.dtype not in (np.uint8, np.float16, np.float32):
                arr = arr.astype(np.float32, copy=False)

            out[k] = torch.from_numpy(np.ascontiguousarray(arr))
        return out


class NativeGPUAugmentPipeline:
    """End-to-end GPU-first training augmentation + target pipeline built from PyTC config."""

    def __init__(
        self,
        *,
        out_shape: Shape3D,
        effective_shape: Optional[Shape3D] = None,
        target_context: Tuple[Shape3D, Shape3D] = ((0, 0, 0), (0, 0, 0)),
        aug_compose: Compose,
        target_generator: Optional[GPUTargetGenerator],
        overcrop: bool = True,
        norm_mode: str = "0-1",
        clip_low: float = 0.0,
        clip_high: float = 1.0,
        channelwise: bool = False,
        relabel_connected_components: bool = False,
        relabel_connectivity: int = 6,
        preserve_ids: bool = False,
    ) -> None:
        self.out_shape: Shape3D = (int(out_shape[0]), int(out_shape[1]), int(out_shape[2]))
        eff = self.out_shape if effective_shape is None else effective_shape
        self.effective_shape: Shape3D = (int(eff[0]), int(eff[1]), int(eff[2]))
        self.target_context: Tuple[Shape3D, Shape3D] = (
            (int(target_context[0][0]), int(target_context[0][1]), int(target_context[0][2])),
            (int(target_context[1][0]), int(target_context[1][1]), int(target_context[1][2])),
        )
        self.aug_compose = aug_compose
        self.target_generator = target_generator
        self.overcrop = bool(overcrop)
        self.norm_mode = str(norm_mode)
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.channelwise = bool(channelwise)
        self.cpu_sample_transform = NativeCPUSamplePrep(
            relabel_connected_components=relabel_connected_components,
            relabel_connectivity=relabel_connectivity,
            preserve_ids=preserve_ids,
        )

    def _resolve_base_shape(self, patch_size: Optional[Sequence[int]]) -> Shape3D:
        if patch_size is None:
            return self.effective_shape
        ps: Shape3D = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
        if ps == self.out_shape and self.effective_shape != self.out_shape:
            return self.effective_shape
        return ps

    def required_margin(self, patch_size: Optional[Sequence[int]] = None) -> CropMargin:
        if not self.overcrop:
            return CropMargin(0, 0, 0)
        return self.aug_compose.required_margin(self._resolve_base_shape(patch_size))

    def expanded_patch_size(self, patch_size: Optional[Sequence[int]] = None) -> Shape3D:
        base = self._resolve_base_shape(patch_size)
        return self.required_margin(base).expand_shape(base)

    def _crop_target_context(self, sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pre, post = self.target_context
        if pre == (0, 0, 0) and post == (0, 0, 0):
            return sample
        d_eff, h_eff, w_eff = self.effective_shape
        sz = slice(pre[0], d_eff - post[0])
        sy = slice(pre[1], h_eff - post[1])
        sx = slice(pre[2], w_eff - post[2])
        cropped: Dict[str, torch.Tensor] = {}
        for k, v in sample.items():
            if (
                torch.is_tensor(v)
                and v.ndim >= 3
                and tuple(int(s) for s in v.shape[-3:]) == self.effective_shape
            ):
                cropped[k] = v[..., sz, sy, sx]
            else:
                cropped[k] = v
        return cropped

    @torch.no_grad()
    def apply_gpu_batch(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        sample = dict(batch)
        if "image" in sample and torch.is_tensor(sample["image"]):
            sample["image"] = normalize_image_gpu(
                sample["image"],
                mode=self.norm_mode,
                clip_percentile_low=self.clip_low,
                clip_percentile_high=self.clip_high,
                channelwise=self.channelwise,
            )

        gen = make_rng() if rng is None else rng
        # Preserve target_context through augmentation and target generation, then crop
        # asymmetrically (pre/post) to out_shape so boundary affinities stay 100% valid.
        sample = self.aug_compose(sample, out_shape=self.effective_shape, rng=gen)

        if self.target_generator is not None:
            sample = self.target_generator(sample)

        sample = self._crop_target_context(sample)
        return sample


def is_native_augmentation_backend(cfg: Any) -> bool:
    """Return True when ``cfg.data.augmentation.backend == 'native'``."""
    aug_cfg = _cfg_get(_cfg_get(cfg, "data", None), "augmentation", None)
    backend = str(_cfg_get(aug_cfg, "backend", "monai") or "monai").strip().lower()
    if backend not in ("monai", "native"):
        raise ValueError(
            f"Unsupported data.augmentation.backend={backend!r}. Expected 'monai' or 'native'."
        )
    return backend == "native"


def _calibrate_monai_elastic(
    sigma_range: Tuple[float, float],
    mag_range: Tuple[float, float],
    effective_shape: Shape3D,
    elastic_mode: Literal["coarse", "simplex"] = "coarse",
) -> Tuple[Tuple[int, int, int], Tuple[float, float]]:
    """Map MONAI (sigma_range, magnitude_range) to equivalent GPU control-point params."""
    sigma_mid = max(1.0, 0.5 * (sigma_range[0] + sigma_range[1]))
    # MONAI GaussianFilter(3, sigma) averages U[-1, 1] noise by (2*sqrt(pi)*sigma)^(-3/2).
    monai_factor = 1.0 / (math.sqrt(3.0) * (2.0 * math.sqrt(math.pi) * sigma_mid) ** 1.5)
    # Compensate for 3D trilinear interpolation variance attenuation (~0.588) and
    # multi-octave independent fBm attenuation (~0.385 for 3 octaves, gain=0.5).
    interp_atten = 0.588 if elastic_mode == "coarse" else 0.385
    # FusedSpatialWarp uses ctrl ~ N(0, 1) * (scale * 0.5), so scale = 2 * target_std / atten.
    vox_lo = max(0.0, (2.0 * mag_range[0] * monai_factor) / interp_atten)
    vox_hi = max(vox_lo, (2.0 * mag_range[1] * monai_factor) / interp_atten)
    gz = max(2, min(8, int(round(effective_shape[0] / max(2.0 * sigma_mid, 1.0)))))
    gy = max(2, min(16, int(round(effective_shape[1] / max(2.0 * sigma_mid, 1.0)))))
    gx = max(2, min(16, int(round(effective_shape[2] / max(2.0 * sigma_mid, 1.0)))))
    return (gz, gy, gx), (vox_lo, vox_hi)


def build_native_gpu_pipeline(
    cfg: Any,
    *,
    loader_kind: Optional[str] = None,
) -> NativeGPUAugmentPipeline:
    """Compile a PyTC ``Config`` into a :class:`NativeGPUAugmentPipeline`."""
    validate_native_backend_config(cfg, loader_kind=loader_kind)

    data_cfg = _cfg_get(cfg, "data", None)
    dl_cfg = _cfg_get(data_cfg, "dataloader", None)
    aug_cfg = _cfg_get(data_cfg, "augmentation", None)
    img_cfg = _cfg_get(data_cfg, "image_transform", None)
    lbl_cfg = _cfg_get(data_cfg, "label_transform", None)

    patch_size_raw = _cfg_get(dl_cfg, "patch_size", [32, 160, 160])
    out_shape: Shape3D = (int(patch_size_raw[0]), int(patch_size_raw[1]), int(patch_size_raw[2]))
    pre_ctx, post_ctx = _extract_target_context(cfg)
    effective_shape: Shape3D = (
        out_shape[0] + pre_ctx[0] + post_ctx[0],
        out_shape[1] + pre_ctx[1] + post_ctx[1],
        out_shape[2] + pre_ctx[2] + post_ctx[2],
    )

    # 1. Fused spatial warp (symmetry + affine + elastic + over-crop consumption)
    flip_cfg = _cfg_get(aug_cfg, "flip", None)
    rot_cfg = _cfg_get(aug_cfg, "rotate", None)
    perm_cfg = _cfg_get(aug_cfg, "axis_permute", None)
    rot90_all_cfg = _cfg_get(aug_cfg, "rotate90_all", None)
    aff_cfg = _cfg_get(aug_cfg, "affine", None)
    el_cfg = _cfg_get(aug_cfg, "elastic", None)

    flip_on = bool(_cfg_get(flip_cfg, "enabled", False))
    flip_prob = float(_cfg_get(flip_cfg, "prob", 0.5)) if flip_on else 0.0
    flip_axes = _as_axis_tuple(_cfg_get(flip_cfg, "spatial_axis", (0, 1, 2)), (0, 1, 2))

    rot_on = bool(_cfg_get(rot_cfg, "enabled", False))
    rot_prob = float(_cfg_get(rot_cfg, "prob", 0.5)) if rot_on else 0.0
    rot_axes = _as_tuple2_int(_cfg_get(rot_cfg, "spatial_axes", (1, 2)), (1, 2))

    perm_on = bool(_cfg_get(perm_cfg, "enabled", False))
    perm_prob = float(_cfg_get(perm_cfg, "prob", 0.5)) if perm_on else 0.0
    raw_perm_axes = _cfg_get(perm_cfg, "axes", None)
    perm_axes = None if raw_perm_axes is None else _as_axis_tuple(raw_perm_axes)
    if perm_axes is not None and set(perm_axes) == {0, 1, 2}:
        perm_axes = None
    perm_include_id = bool(_cfg_get(perm_cfg, "include_identity", True))

    rot90_all_on = bool(_cfg_get(rot90_all_cfg, "enabled", False))
    rot90_all_prob = float(_cfg_get(rot90_all_cfg, "prob", 0.5)) if rot90_all_on else 0.0
    raw_rot90_all_axes = _cfg_get(rot90_all_cfg, "axes", None)
    rot90_all_axes = None if raw_rot90_all_axes is None else _as_axis_tuple(raw_rot90_all_axes)
    if rot90_all_axes is not None and set(rot90_all_axes) == {0, 1, 2}:
        rot90_all_axes = None
    rot90_all_include_id = bool(_cfg_get(rot90_all_cfg, "include_identity", True))

    # Only use uniform group sampling when the configured transforms are strictly
    # distribution-equivalent to uniform 48-cube or 16-anisotropic symmetry sampling.
    all_3_flips_uniform = flip_on and abs(flip_prob - 0.5) < 1e-6 and set(flip_axes) == {0, 1, 2}
    symmetry: Literal["none", "aniso2d", "iso3d"] = "none"
    symmetry_prob = 1.0
    perm_is_uniform_all6 = (
        perm_on
        and perm_axes is None
        and (
            (perm_include_id and abs(perm_prob - 1.0) < 1e-6)
            or (not perm_include_id and abs(perm_prob - (5.0 / 6.0)) < 1e-6)
        )
    )
    if (
        all_3_flips_uniform
        and effective_shape[0] == effective_shape[1] == effective_shape[2]
        and perm_is_uniform_all6
        and not rot90_all_on
        and not rot_on
    ):
        symmetry = "iso3d"
        symmetry_prob = 1.0
    elif (
        all_3_flips_uniform
        and rot_on
        and rot_axes == (1, 2)
        and abs(rot_prob - 0.75) < 1e-6
        and effective_shape[1] == effective_shape[2]
        and not perm_on
        and not rot90_all_on
    ):
        symmetry = "aniso2d"
        symmetry_prob = 1.0

    affine_on = bool(_cfg_get(aff_cfg, "enabled", False))
    elastic_on = bool(_cfg_get(el_cfg, "enabled", False))
    raw_el_mode = str(_cfg_get(aug_cfg, "elastic_mode", "coarse")).strip().lower()
    if raw_el_mode not in ("coarse", "simplex"):
        raise ValueError(
            f"Unsupported data.augmentation.elastic_mode={raw_el_mode!r}; expected 'coarse' or 'simplex'."
        )
    elastic_mode = cast(Literal["coarse", "simplex"], raw_el_mode)

    sigma_range = _as_tuple2_float(_cfg_get(el_cfg, "sigma_range", (4.0, 8.0)), (4.0, 8.0))
    raw_mag_range = _as_tuple2_float(
        _cfg_get(el_cfg, "magnitude_range", (50.0, 150.0)), (50.0, 150.0)
    )
    el_grid_size, el_vox_mag = _calibrate_monai_elastic(
        sigma_range, raw_mag_range, effective_shape, elastic_mode=elastic_mode
    )
    elastic_in_plane_only = effective_shape[0] * 2 < effective_shape[1]

    spatial = FusedSpatialWarp(
        symmetry=symmetry,
        symmetry_prob=symmetry_prob,
        flip_prob=flip_prob if symmetry == "none" else 0.0,
        flip_axes=flip_axes,
        rotate90_prob=rot_prob if symmetry == "none" else 0.0,
        rotate90_axes=rot_axes,
        permute_prob=perm_prob if symmetry == "none" else 0.0,
        permute_axes=perm_axes,
        permute_include_identity=perm_include_id,
        rotate90_all_prob=rot90_all_prob if symmetry == "none" else 0.0,
        rotate90_all_axes=rot90_all_axes,
        rotate90_all_include_identity=rot90_all_include_id,
        affine_prob=float(_cfg_get(aff_cfg, "prob", 0.0)) if affine_on else 0.0,
        rotate_range=_as_tuple3_float(_cfg_get(aff_cfg, "rotate_range", None), (0.0, 0.0, 0.0)),
        scale_range=_as_tuple3_float(_cfg_get(aff_cfg, "scale_range", None), (0.0, 0.0, 0.0)),
        shear_range=tuple(
            float(v) for v in (_cfg_get(aff_cfg, "shear_range", None) or (0.0, 0.0, 0.0))
        ),
        elastic_prob=float(_cfg_get(el_cfg, "prob", 0.0)) if elastic_on else 0.0,
        elastic_mode=elastic_mode,
        elastic_grid_size=el_grid_size,
        elastic_magnitude_range=el_vox_mag,
        elastic_in_plane_only=elastic_in_plane_only,
    )

    transforms: List[Any] = [spatial]

    # 2. EM & optical defect transforms (mutex via OneOf or independent).
    # Keep keys=("image",) for PyTC parity with build_augmentations.py (image-only defects).
    defect_mutex = bool(_cfg_get(aug_cfg, "defect_mutex", False))
    mutex_pool: List[Any] = []

    shift_z_cfg = _cfg_get(aug_cfg, "slice_shift_z", None)
    if not bool(_cfg_get(shift_z_cfg, "enabled", False)):
        shift_z_cfg = _cfg_get(aug_cfg, "misalignment", None)
    if bool(_cfg_get(shift_z_cfg, "enabled", False)):
        t_shift_z = SliceShiftZ(
            prob=float(_cfg_get(shift_z_cfg, "prob", 0.5)),
            displacement=int(_cfg_get(shift_z_cfg, "displacement", 16)),
            keys=("image",),
        )
        (mutex_pool if defect_mutex else transforms).append(t_shift_z)

    drop_z_cfg = _cfg_get(aug_cfg, "slice_drop_z", None)
    if not bool(_cfg_get(drop_z_cfg, "enabled", False)):
        drop_z_cfg = _cfg_get(aug_cfg, "missing_section", None)
    if bool(_cfg_get(drop_z_cfg, "enabled", False)):
        t_drop_z = SliceDropZ(
            prob=float(_cfg_get(drop_z_cfg, "prob", 0.5)),
            num_sections=_cfg_get(drop_z_cfg, "num_sections", (0, 5)),
            full_section_prob=float(_cfg_get(drop_z_cfg, "full_section_prob", 0.5)),
            partial_ratio_range=_as_tuple2_float(
                _cfg_get(drop_z_cfg, "partial_ratio_range", (0.25, 0.75)), (0.25, 0.75)
            ),
            fill_value_range=_as_tuple2_float(
                _cfg_get(drop_z_cfg, "fill_value_range", (0.0, 1.0)), (0.0, 1.0)
            ),
        )
        (mutex_pool if defect_mutex else transforms).append(t_drop_z)

    lost_cfg = _cfg_get(aug_cfg, "lost_section", None)
    if bool(_cfg_get(lost_cfg, "enabled", False)):
        t_lost = LostSection(
            prob=float(_cfg_get(lost_cfg, "prob", 0.5)),
            num_sections=_cfg_get(lost_cfg, "num_sections", 1),
            mode=str(_cfg_get(lost_cfg, "mode", "random_neighbor")),
        )
        (mutex_pool if defect_mutex else transforms).append(t_lost)

    blur_cfg = _cfg_get(aug_cfg, "motion_blur", None)
    if bool(_cfg_get(blur_cfg, "enabled", False)):
        t_blur = OutOfFocusBlur(
            prob=float(_cfg_get(blur_cfg, "prob", 0.5)),
            sections=_cfg_get(blur_cfg, "sections", (0, 5)),
            kernel_size=int(_cfg_get(blur_cfg, "kernel_size", 11)),
            sigma_range=_as_tuple2_float(_cfg_get(blur_cfg, "sigma_range", (1.0, 3.0)), (1.0, 3.0)),
            full_section_prob=float(_cfg_get(blur_cfg, "full_section_prob", 0.5)),
            partial_ratio_range=_as_tuple2_float(
                _cfg_get(blur_cfg, "partial_ratio_range", (0.25, 0.75)), (0.25, 0.75)
            ),
        )
        (mutex_pool if defect_mutex else transforms).append(t_blur)

    mp_cfg = _cfg_get(aug_cfg, "missing_parts", None)
    if bool(_cfg_get(mp_cfg, "enabled", False)):
        raw_hole = _as_tuple2_float(_cfg_get(mp_cfg, "hole_range", (0.1, 0.25)), (0.1, 0.25))
        t_mp = BoxOcclusion(
            prob=float(_cfg_get(mp_cfg, "prob", 0.2)),
            hole_ratio_range=raw_hole,
            single_section=True,
            mode="fill",
        )
        (mutex_pool if defect_mutex else transforms).append(t_mp)

    if mutex_pool:
        transforms.append(OneOf(mutex_pool, prob=1.0))

    # Independent BANIS-style multi-axis slice defects (image-only for PyTC parity)
    slice_drop_cfg = _cfg_get(aug_cfg, "slice_drop", None)
    if bool(_cfg_get(slice_drop_cfg, "enabled", False)):
        transforms.append(
            SliceDropAll(
                prob=float(_cfg_get(slice_drop_cfg, "prob", 0.5)),
                slice_prob=float(_cfg_get(slice_drop_cfg, "slice_prob", 0.05)),
                spatial_axes=_as_axis_tuple(_cfg_get(slice_drop_cfg, "spatial_axis", (0, 1, 2))),
                fill_value=float(_cfg_get(slice_drop_cfg, "fill_value", 0.0)),
                preserve_boundaries=bool(_cfg_get(slice_drop_cfg, "preserve_boundaries", False)),
            )
        )

    slice_shift_cfg = _cfg_get(aug_cfg, "slice_shift", None)
    if bool(_cfg_get(slice_shift_cfg, "enabled", False)):
        transforms.append(
            SliceShiftAll(
                prob=float(_cfg_get(slice_shift_cfg, "prob", 0.5)),
                slice_prob=float(_cfg_get(slice_shift_cfg, "slice_prob", 0.05)),
                shift_magnitude=int(_cfg_get(slice_shift_cfg, "shift_magnitude", 10)),
                spatial_axes=_as_axis_tuple(_cfg_get(slice_shift_cfg, "spatial_axis", (0, 1, 2))),
                wrap=bool(_cfg_get(slice_shift_cfg, "wrap", True)),
                keys=("image",),
            )
        )

    # 3. Fused intensity & noise
    int_cfg = _cfg_get(aug_cfg, "intensity", None)
    if bool(_cfg_get(int_cfg, "enabled", False)):
        banis_style = bool(_cfg_get(int_cfg, "banis_style", False))
        transforms.append(
            BrightnessContrastGamma(
                mul_add_prob=float(_cfg_get(int_cfg, "mul_add_prob", 0.0)) if banis_style else 0.0,
                mul_range=_as_tuple2_float(_cfg_get(int_cfg, "mul_range", (0.9, 1.1)), (0.9, 1.1)),
                add_range=_as_tuple2_float(
                    _cfg_get(int_cfg, "add_range", (-0.1, 0.1)), (-0.1, 0.1)
                ),
                shift_prob=(
                    0.0 if banis_style else float(_cfg_get(int_cfg, "shift_intensity_prob", 0.0))
                ),
                shift_offset=float(_cfg_get(int_cfg, "shift_intensity_offset", 0.1)),
                contrast_prob=(
                    0.0 if banis_style else float(_cfg_get(int_cfg, "contrast_prob", 0.0))
                ),
                contrast_range=_as_tuple2_float(
                    _cfg_get(int_cfg, "contrast_range", (0.9, 1.1)), (0.9, 1.1)
                ),
                clip_range=None if banis_style else (0.0, 1.0),
            )
        )
        g_prob = float(_cfg_get(int_cfg, "gaussian_noise_prob", 0.0))
        g_std = float(_cfg_get(int_cfg, "gaussian_noise_std", 0.0))
        if g_prob > 0.0 and g_std > 0.0:
            transforms.append(
                GaussianNoise(
                    prob=g_prob,
                    std=g_std,
                    uniform_std=True,
                    clip_range=None if banis_style else (0.0, 1.0),
                )
            )

    # 4. GPU target generation (erosion + affinity / binary)
    targets = _extract_label_targets(cfg)
    erosion = _cfg_get(lbl_cfg, "erosion", 0) or 0
    emit_gt_seg = bool(_cfg_get(lbl_cfg, "emit_gt_seg", False))

    def _has_explicit_segment_id(t: Dict[str, Any]) -> bool:
        if str(t.get("name", "")).strip().lower() != "binary":
            return False
        sid = (t.get("kwargs") or {}).get("segment_id")
        if sid is None:
            return False
        if isinstance(sid, Sequence) and not isinstance(sid, (str, bytes)):
            return len(sid) > 0
        return True

    preserve_ids = any(_has_explicit_segment_id(t) for t in targets)
    target_gen = GPUTargetGenerator(
        erosion=erosion,
        targets=targets,
        emit_gt_seg=emit_gt_seg,
    )

    return NativeGPUAugmentPipeline(
        out_shape=out_shape,
        effective_shape=effective_shape,
        target_context=(pre_ctx, post_ctx),
        aug_compose=Compose(transforms),
        target_generator=target_gen,
        overcrop=bool(_cfg_get(aug_cfg, "overcrop", True)),
        norm_mode=str(_cfg_get(img_cfg, "normalize", "0-1")),
        clip_low=float(_cfg_get(img_cfg, "clip_percentile_low", 0.0)),
        clip_high=float(_cfg_get(img_cfg, "clip_percentile_high", 1.0)),
        channelwise=bool(_cfg_get(img_cfg, "channelwise", False)),
        relabel_connected_components=bool(_cfg_get(lbl_cfg, "relabel_connected_components", False)),
        relabel_connectivity=int(_cfg_get(lbl_cfg, "relabel_connectivity", 6)),
        preserve_ids=preserve_ids,
    )


__all__ = [
    "NativeCPUSamplePrep",
    "NativeGPUAugmentPipeline",
    "build_native_gpu_pipeline",
    "is_native_augmentation_backend",
    "validate_native_backend_config",
]
