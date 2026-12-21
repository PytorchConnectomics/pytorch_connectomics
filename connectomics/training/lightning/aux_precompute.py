"""Auto-precompute of ``label_aux`` (skeleton / SDT) volumes for a data split."""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from ...config import Config
from ...data.io import volume_exists
from ...utils.path_utils import expand_file_paths

logger = logging.getLogger(__name__)


def _maybe_precompute_label_aux(
    cfg: Config,
    split_cfg: Any,
    label_paths: Optional[List[str]],
    *,
    split_name: str,
) -> Optional[List[str]]:
    """Auto-precompute label_aux if label_transform includes ``skeleton_aware_edt``.

    Reads ``data.<split>.label_aux_type`` to decide mode:
    - ``"skeleton"`` (default): precompute skeleton volume; EDT computed per crop.
    - ``"sdt"``: precompute full SDT volume (slower precompute, zero training cost).
    - ``"none"``: no precompute, compute everything per crop.

    If ``skeleton_aware_edt`` requests ``relabel: true``, the skeleton shortcut is
    not semantics-preserving because the per-crop relabeling can no longer be
    reconstructed from a globally precomputed skeleton volume. In that case we
    transparently promote ``label_aux_type: skeleton`` to full ``sdt`` so the
    loaded auxiliary target matches the configured transform exactly.

    Returns list of label_aux paths, or None.
    """
    if label_paths is None:
        return None

    mode = getattr(split_cfg, "label_aux_type", "skeleton")
    if mode == "none":
        return None

    targets = getattr(cfg.data.label_transform, "targets", None)
    if not targets:
        return None

    sdt_target = None
    for t in targets:
        name = t.get("name") if isinstance(t, dict) else getattr(t, "name", None)
        if name == "skeleton_aware_edt":
            sdt_target = t
            break

    if sdt_target is None:
        return None

    kwargs = sdt_target.get("kwargs", {}) if isinstance(sdt_target, dict) else {}
    resolution = kwargs.get("resolution") or getattr(cfg.data.label_transform, "resolution", None)
    if resolution is None:
        resolution = (1.0, 1.0, 1.0)
    resolution = tuple(float(r) for r in resolution)
    cache_dir = getattr(cfg.data.label_transform, "cache_dir", "") or None
    alpha = float(kwargs.get("alpha", 0.8))
    bg_value = float(kwargs.get("bg_value", -1.0))
    relabel = bool(kwargs.get("relabel", False))

    effective_mode = mode
    if mode == "skeleton" and relabel:
        effective_mode = "sdt"
        logger.warning(
            "label_aux_type=skeleton requested for %s, but skeleton_aware_edt has "
            "relabel=true. Promoting auxiliary target precompute to full SDT so the "
            "cached target matches crop-time relabel semantics.",
            split_name,
        )

    from ...data.processing.skeleton_edt import (
        precompute_sdt_volume,
        precompute_skeleton_volume,
        sdt_path_for_label,
    )

    print(
        f"label_aux_type={effective_mode} ({split_name}): "
        f"resolution={list(resolution)}, alpha={alpha}"
    )

    paths = []
    for lp in label_paths:
        sp = sdt_path_for_label(lp, mode=effective_mode, cache_dir=cache_dir)
        if not volume_exists(sp):
            if effective_mode == "sdt":
                precompute_sdt_volume(lp, sp, resolution=resolution, alpha=alpha, bg_value=bg_value)
            else:
                precompute_skeleton_volume(lp, sp, resolution=resolution)
        else:
            print(f"  Using cached {effective_mode}: {sp}")
        paths.append(sp)

    return paths


def _populate_split_label_aux_if_needed(cfg: Config, split_name: str) -> None:
    """Populate split label_aux via auto-precompute when applicable."""
    split_cfg = getattr(cfg.data, split_name, None)
    if split_cfg is None or split_cfg.label_aux or not split_cfg.label:
        return

    label_paths = expand_file_paths(split_cfg.label)
    auto_aux = _maybe_precompute_label_aux(
        cfg,
        split_cfg,
        label_paths,
        split_name=split_name,
    )
    if auto_aux:
        split_cfg.label_aux = auto_aux[0] if len(auto_aux) == 1 else auto_aux
