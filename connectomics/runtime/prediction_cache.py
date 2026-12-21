"""Lookup of cached prediction artifacts for the test step."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from ..data.io import read_volume
from ..inference.output import resolve_configured_storage_dtype
from ..utils.output_naming import (
    final_prediction_output_tag,
    intermediate_prediction_cache_suffix,
    intermediate_prediction_cache_suffix_candidates,
    is_raw_cache_suffix,
)
from ..utils.provenance import CacheVerifier
from .test_context import (
    _get_prediction_checkpoint_path,
    _has_network,
    _resolve_tta_result_path_override,
)

logger = logging.getLogger(__name__)


def load_cached_predictions(
    module: Any, output_dir_value: Optional[str], filenames: List[str], cache_suffix: str, mode: str
):
    """Attempt to load cached predictions from disk.

    A file the config names explicitly is used as is. Files found by name under the
    output directory are reused only when their stored provenance matches this run.
    """
    # Check decoding.load_prediction_path first (decode-only mode)
    saved_path = getattr(getattr(module.cfg, "decoding", None), "load_prediction_path", "")
    if saved_path and isinstance(saved_path, str) and saved_path.strip():
        pred_file = Path(saved_path.strip()).expanduser()
        if not pred_file.is_absolute():
            pred_file = Path.cwd() / pred_file
        if pred_file.exists():
            logger.info(f"Loading saved prediction (decode-only): {pred_file}")
            pred = read_volume(str(pred_file), dataset="main")
            if pred.ndim < 4:
                pred = pred[np.newaxis, ...]
            return pred, True, "_prediction.h5"
        else:
            raise FileNotFoundError(f"decoding.load_prediction_path not found: {pred_file}")

    explicit_prediction = _resolve_tta_result_path_override(module)
    if isinstance(explicit_prediction, str) and explicit_prediction.strip():
        pred_file = Path(explicit_prediction).expanduser()
        if not pred_file.is_absolute():
            pred_file = Path.cwd() / pred_file

        if os.path.exists(pred_file):
            try:
                logger.info(f"Using explicit inference.load_tta_path file: {pred_file}")
                pred = read_volume(str(pred_file), dataset="main")
                if pred.ndim < 4:
                    pred = pred[np.newaxis, ...]
                if len(filenames) > 1:
                    logger.warning(
                        f"inference.load_tta_path is a single file while batch has "
                        f"{len(filenames)} filenames; decoding will use the explicit file only."
                    )
                # Treat explicit file as intermediate prediction so decoding still runs.
                return (
                    pred,
                    True,
                    intermediate_prediction_cache_suffix(
                        module.cfg,
                        checkpoint_path=_get_prediction_checkpoint_path(module),
                    ),
                )
            except Exception as e:
                logger.warning(
                    f"Failed to load explicit inference.load_tta_path file {pred_file}: {e}. "
                    f"Falling back to computed cache paths."
                )
        else:
            logger.warning(
                f"inference.load_tta_path file not found: {pred_file}. "
                f"Falling back to computed cache paths."
            )

    if not output_dir_value:
        return None, False, cache_suffix

    output_dir = Path(output_dir_value)
    verifier = CacheVerifier(
        module.cfg, checkpoint_path=_get_prediction_checkpoint_path(module), mode=mode
    )

    # Raw/intermediate cache suffixes are tried after decoded-final caches.
    suffixes_to_try: list[str] = []
    suffixes_to_try.append(cache_suffix)

    # Prefer the exact decoded final file over any intermediate cache or
    # looser decoded glob variant. Per-volume layout: <out>/<volume>/<file>.
    final_suffix = final_prediction_output_tag(
        module.cfg,
        checkpoint_path=_get_prediction_checkpoint_path(module),
    )
    exact_final_files: list[Path] = []
    for filename in filenames:
        pred_file = output_dir / filename / final_suffix
        if not os.path.exists(pred_file) or not verifier.accepts(pred_file, final=True):
            exact_final_files = []
            break
        exact_final_files.append(pred_file)
    if exact_final_files and len(exact_final_files) == len(filenames):
        try:
            preds = [read_volume(str(p), dataset="main") for p in exact_final_files]
        except Exception as e:
            logger.warning(
                f"Failed to load exact decoded final match {exact_final_files[0]}: {e}; "
                f"falling back to decoded glob matching."
            )
            preds = None
        if preds is not None:
            logger.info(
                "Loaded exact decoded final prediction(s) (%s); skipping inference and decoding.",
                exact_final_files[0].name,
            )
            normalized = [p[np.newaxis, ...] if p.ndim < 4 else p for p in preds]
            if len(normalized) == 1:
                predictions_np: Any = normalized[0]
            elif len({arr.shape for arr in normalized}) == 1:
                predictions_np = np.stack(normalized, axis=0)
            else:
                predictions_np = normalized
            return predictions_np, True, final_suffix

    # NOTE: a permissive glob fallback used to live here that loaded any
    # decoded file matching the TTA/head/channel/checkpoint prefix, even
    # when the current config's decoder kwargs (thresholds, etc.) differed
    # from the cached file. That silently produced eval outputs whose
    # filenames advertised the *new* kwargs but whose numbers came from
    # the *cached* decode. Removed: only exact-suffix decoded matches are
    # reused; mismatched kwargs trigger a re-decode from the raw cache.

    expected_raw_dtype = resolve_configured_storage_dtype(module.cfg)

    for try_suffix in suffixes_to_try:
        check_raw_dtype = expected_raw_dtype if is_raw_cache_suffix(try_suffix) else None
        existing_predictions = []
        all_exist = True
        for filename in filenames:
            pred_file = output_dir / filename / try_suffix
            if os.path.exists(pred_file) and verifier.accepts(
                pred_file, final=not is_raw_cache_suffix(try_suffix)
            ):
                try:
                    pred = read_volume(str(pred_file), dataset="main")
                    if check_raw_dtype is not None and np.dtype(pred.dtype) != check_raw_dtype:
                        logger.warning(
                            "Cached intermediate prediction %s has dtype %s, incompatible "
                            "with configured storage dtype %s; ignoring cache entry.",
                            pred_file,
                            pred.dtype,
                            check_raw_dtype,
                        )
                        all_exist = False
                        break
                    existing_predictions.append(pred)
                except Exception as e:
                    logger.warning(f"Failed to load {pred_file}: {e}, will re-run inference")
                    all_exist = False
                    break
            else:
                all_exist = False
                break

        if all_exist and len(existing_predictions) == len(filenames):
            logger.info(
                "All prediction files exist (%s). Loading %d predictions and skipping inference.",
                try_suffix,
                len(existing_predictions),
            )
            normalized = [p[np.newaxis, ...] if p.ndim < 4 else p for p in existing_predictions]
            if len(normalized) == 1:
                predictions_np = normalized[0]
            elif len({arr.shape for arr in normalized}) == 1:
                predictions_np = np.stack(normalized, axis=0)
            else:
                predictions_np = normalized
            return predictions_np, True, try_suffix

    # Targeted fallback: look for the exact TTA intermediate cache suffix
    # matching the current config rather than any arbitrary TTA file.
    if mode == "test" and not is_raw_cache_suffix(cache_suffix):
        fallback_suffixes = intermediate_prediction_cache_suffix_candidates(
            module.cfg,
            checkpoint_path=_get_prediction_checkpoint_path(module),
        )
        for try_suffix in fallback_suffixes:
            check_raw_dtype = expected_raw_dtype if is_raw_cache_suffix(try_suffix) else None
            existing_predictions = []
            all_exist = True
            for filename in filenames:
                pred_file = output_dir / filename / try_suffix
                if not os.path.exists(pred_file) or not verifier.accepts(
                    pred_file, final=not is_raw_cache_suffix(try_suffix)
                ):
                    all_exist = False
                    break
                try:
                    pred = read_volume(str(pred_file), dataset="main")
                    if check_raw_dtype is not None and np.dtype(pred.dtype) != check_raw_dtype:
                        logger.warning(
                            "Cached intermediate prediction %s has dtype %s, incompatible "
                            "with configured storage dtype %s; ignoring cache entry.",
                            pred_file,
                            pred.dtype,
                            check_raw_dtype,
                        )
                        all_exist = False
                        break
                    existing_predictions.append(pred)
                except Exception as e:
                    logger.warning(f"Failed to load {pred_file}: {e}")
                    all_exist = False
                    break
            if all_exist and len(existing_predictions) == len(filenames):
                logger.debug(
                    "Loaded fallback TTA prediction(s) using exact suffix %s",
                    try_suffix,
                )
                if len(existing_predictions) == 1:
                    predictions_np = existing_predictions[0]
                    if predictions_np.ndim < 4:
                        predictions_np = predictions_np[np.newaxis, ...]
                else:
                    predictions_np = np.stack(
                        [p[np.newaxis, ...] if p.ndim < 4 else p for p in existing_predictions],
                        axis=0,
                    )
                return predictions_np, True, try_suffix

    # A replay module was built because a cache was expected; name what made it stale.
    if not _has_network(module):
        verifier.raise_if_stale()
    return None, False, cache_suffix


__all__ = ["load_cached_predictions"]
