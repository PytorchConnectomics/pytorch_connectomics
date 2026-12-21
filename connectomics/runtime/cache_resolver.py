"""Runtime cache discovery and cache-only test execution helpers."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from ..config import Config
from ..inference.lazy_readers import get_lazy_image_reference_shape
from ..inference.output import resolve_configured_storage_dtype
from ..training.lightning.prediction_crops import (
    _resolve_affinity_inference_crop,
    _resolve_inference_crop_pad,
)
from ..utils.output_naming import (
    final_prediction_output_tag,
    intermediate_prediction_cache_suffix,
    intermediate_prediction_cache_suffix_candidates,
    is_raw_cache_suffix,
    resolve_prediction_cache_suffix,
)
from ..utils.provenance import CacheVerifier, final_provenance, stamp_volume_artifacts
from .sharding import is_chunked_raw_inference, resolve_test_image_paths

logger = logging.getLogger(__name__)


def resolve_cached_prediction_files(
    output_dir: Path,
    filenames: list[str],
    cache_suffix: str,
    fallback_tta_suffixes: list[str] | None = None,
    preferred_decoded_suffix: str | None = None,
    expected_raw_dtype: np.dtype | None = None,
    verifier: CacheVerifier | None = None,
) -> tuple[bool, str | None, list[Path]]:
    """Resolve cached prediction files, preferring the exact decoded final file.

    Only the exact ``preferred_decoded_suffix`` is reused. A previous variant
    accepted a permissive ``decoded_glob_suffix`` that returned any matching
    decoded file regardless of decoding kwargs (thresholds, etc.) — that
    silently produced eval outputs whose filenames advertised new kwargs while
    the numbers came from a cached decode with old kwargs.

    When ``expected_raw_dtype`` is provided, raw/intermediate prediction caches
    whose stored HDF5 dtype differs from ``expected_raw_dtype`` are rejected as
    incompatible cache misses.

    With ``verifier``, a file whose stored provenance differs from the current run is a
    miss too: a stale final segmentation falls back to the raw cache, a stale raw
    prediction to no cache at all.
    """
    if not filenames:
        return False, None, []

    def current(pred_file: Path, *, final: bool) -> bool:
        return verifier is None or verifier.accepts(pred_file, final=final)

    # Per-volume layout (v3): files live at <output_dir>/<volume_stem>/<artifact>.h5

    if preferred_decoded_suffix:
        resolved_files: list[Path] = []
        all_exist = True
        for filename in filenames:
            pred_file = output_dir / filename / preferred_decoded_suffix
            if (
                not os.path.exists(pred_file)
                or not is_valid_hdf5_prediction_file(pred_file)
                or not current(pred_file, final=True)
            ):
                all_exist = False
                break
            resolved_files.append(pred_file)
        if all_exist and len(resolved_files) == len(filenames):
            return True, preferred_decoded_suffix, resolved_files

    suffixes_to_try = [cache_suffix]
    if not is_raw_cache_suffix(cache_suffix) and fallback_tta_suffixes:
        for try_suffix in fallback_tta_suffixes:
            if try_suffix not in suffixes_to_try:
                suffixes_to_try.append(try_suffix)

    for try_suffix in suffixes_to_try:
        dtype_check = expected_raw_dtype if is_raw_cache_suffix(try_suffix) else None
        candidate_files: list[Path] = []
        all_exist = True
        for filename in filenames:
            pred_file = output_dir / filename / try_suffix
            if (
                not os.path.exists(pred_file)
                or not is_valid_hdf5_prediction_file(pred_file, expected_dtype=dtype_check)
                or not current(pred_file, final=not is_raw_cache_suffix(try_suffix))
            ):
                all_exist = False
                break
            candidate_files.append(pred_file)
        if all_exist and len(candidate_files) == len(filenames):
            return True, try_suffix, candidate_files

    return False, None, []


def is_valid_hdf5_prediction_file(
    path: Path,
    dataset: str = "main",
    expected_dtype: np.dtype | None = None,
) -> bool:
    """Return True when a cached prediction file is readable and matches expected storage dtype."""
    import h5py

    try:
        with h5py.File(path, "r") as handle:
            if dataset not in handle:
                print(
                    f"  WARNING: Cached prediction file missing dataset '{dataset}': {path}. "
                    "Ignoring cache entry."
                )
                return False
            ds = handle[dataset]
            _ = ds.shape
            if expected_dtype is not None:
                actual_dtype = np.dtype(ds.dtype)
                target_dtype = np.dtype(expected_dtype)
                if actual_dtype != target_dtype:
                    logger.warning(
                        "Cached intermediate prediction %s has stored dtype %s, "
                        "incompatible with configured storage dtype %s; ignoring cache entry.",
                        path,
                        actual_dtype,
                        target_dtype,
                    )
                    return False
        return True
    except Exception as exc:
        print(
            "  WARNING: Cached prediction file is unreadable: "
            f"{path} ({exc}). Ignoring cache entry."
        )
        return False


def resolve_tta_result_path_override(cfg: Config) -> str:
    """Return explicit intermediate prediction file from inference.load_tta_path."""
    value = getattr(cfg.inference, "load_tta_path", "")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return ""


def has_tta_prediction_file(cfg: Config) -> bool:
    """Return True if an explicit tta_result_path exists and is a valid HDF5 file."""
    tta_path = resolve_tta_result_path_override(cfg)
    if not tta_path:
        return False
    pred_file = Path(tta_path).expanduser()
    if not pred_file.is_absolute():
        pred_file = Path.cwd() / pred_file
    return os.path.exists(pred_file) and is_valid_hdf5_prediction_file(pred_file)


def create_decode_only_datamodule(cfg: Config, input_prediction_path: str):
    """Create a minimal datamodule for decode-only mode.

    The label travels as a path: the test step loads it like any lazily loaded label,
    through the configured transpose and resize.

    The image is a placeholder. With a prediction crop (``inference.model.crop_pad`` or a
    deepem affinity crop) it takes the padded
    shape of the test image (no voxel is read or allocated): that shape is what tells a
    prediction that still carries the context border from one already cropped.
    """
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader, Dataset

    pred_stem = Path(input_prediction_path).stem
    image = torch.zeros(1, 1, 1, 1)
    crop_owner = SimpleNamespace(cfg=cfg)
    if (
        _resolve_inference_crop_pad(crop_owner) is not None
        or _resolve_affinity_inference_crop(crop_owner) is not None
    ):
        image_paths = resolve_test_image_paths(cfg)
        if len(image_paths) != 1:
            raise ValueError(
                "Decode-only execution with a prediction crop (inference.model.crop_pad or "
                "a deepem affinity crop) needs exactly one "
                f"data.test.image, got {len(image_paths)}: the image's padded shape decides "
                f"whether {input_prediction_path} still carries the border to crop. Set "
                "data.test.image."
            )
        image = image.expand(get_lazy_image_reference_shape(cfg, image_paths[0])[1:])
    test_cfg = getattr(getattr(cfg, "data", None), "test", None)
    label_value = getattr(test_cfg, "label", None)
    label_path = None
    if label_value:
        from connectomics.utils.path_utils import expand_file_paths

        label_paths = expand_file_paths(label_value)
        if len(label_paths) != 1:
            raise ValueError(
                "Decode-only execution expects exactly one data.test.label for "
                f"{input_prediction_path}, got {len(label_paths)}."
            )
        label_path = label_paths[0]

    class _DummyDataset(Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            sample = {
                "image": image,
                "filename": pred_stem,
            }
            if label_path is not None:
                sample["label"] = label_path
            return sample

    class _DummyDataModule(pl.LightningDataModule):
        def test_dataloader(self):
            def _collate_single(samples):
                sample = samples[0]
                batch = {
                    "image": sample["image"].unsqueeze(0),
                    "filename": [sample["filename"]],
                }
                if "label" in sample:
                    batch["label"] = sample["label"]
                return batch

            return DataLoader(
                _DummyDataset(),
                batch_size=1,
                collate_fn=_collate_single,
            )

    return _DummyDataModule()


def _resolve_dataset_image_paths(cfg: Config, mode: str) -> list[str]:
    """Resolve image paths for the dataset used by the given mode.

    ``test``/``tune-test`` reads ``cfg.data.test.image``. ``tune`` reads
    ``cfg.data.val.image`` (Optuna evaluates against the validation/tune set).
    """
    if mode == "tune":
        from connectomics.utils.path_utils import expand_file_paths

        val_image = getattr(getattr(cfg.data, "val", None), "image", None)
        if not val_image:
            return []
        try:
            return expand_file_paths(val_image)
        except Exception as exc:
            print(f"  WARNING: Failed to resolve tune data.val.image paths: {exc}")
            return []
    return resolve_test_image_paths(cfg)


def _resolve_dataset_volume_stems(cfg: Config, mode: str) -> list[str]:
    """Per-volume output directory names of the dataset used by ``mode``."""
    from ..utils.output_naming import _stem_from_image_path, resolve_dataset_volume_stems

    volume_stems = resolve_dataset_volume_stems(cfg, mode)
    if volume_stems:
        return volume_stems
    # Fall back to image-path-derived stems when the dataset config has no
    # explicit `name` and the resolver returned empty (e.g. unit-test
    # configs that point only `data.test.image` to a single file).
    return [_stem_from_image_path(p) for p in _resolve_dataset_image_paths(cfg, mode)]


def _uses_bucket(cfg: Config) -> bool:
    return bool(getattr(getattr(cfg.inference, "chunking", None), "store_uri", ""))


def has_cached_final_predictions(cfg: Config, checkpoint_path: str | None = None) -> bool:
    """Return True if every test volume's final segmentation is cached and current."""
    if _uses_bucket(cfg):
        return False
    output_dir = getattr(cfg.inference, "save_path", None)
    if not output_dir:
        return False
    volume_stems = _resolve_dataset_volume_stems(cfg, "test")
    if not volume_stems:
        return False
    suffix = final_prediction_output_tag(cfg, checkpoint_path=checkpoint_path)
    verifier = CacheVerifier(cfg, checkpoint_path=checkpoint_path)
    for stem in volume_stems:
        pred_file = Path(output_dir) / stem / suffix
        if (
            not os.path.exists(pred_file)
            or not is_valid_hdf5_prediction_file(pred_file)
            or not verifier.accepts(pred_file, final=True)
        ):
            return False
    return True


def has_cached_predictions_in_output_dir(
    cfg: Config, mode: str, checkpoint_path: str | None = None
) -> bool:
    """Return True if all expected TTA prediction files exist in the output directory.

    A file computed under a different config does not count. When that leaves no usable
    cache and the run names no weights file, raise instead of letting a model with
    random weights recompute it.
    """
    output_dir = getattr(cfg.inference, "save_path", None)
    if _uses_bucket(cfg):
        return False
    output_dirs = [output_dir] if output_dir else []
    if mode == "tune":
        tune_output_dir = getattr(getattr(cfg, "tune", None), "save_predictions_path", None)
        output_dirs = [path for path in (tune_output_dir, output_dir) if path]
        if checkpoint_path:
            from .checkpoint_dispatch import get_checkpoint_test_output_dir

            checkpoint_test_dir = get_checkpoint_test_output_dir(checkpoint_path)
            if checkpoint_test_dir is not None:
                output_dirs.append(checkpoint_test_dir)
    if not output_dirs:
        return False

    volume_stems = _resolve_dataset_volume_stems(cfg, mode)
    if not volume_stems:
        return False

    suffix = intermediate_prediction_cache_suffix(cfg, checkpoint_path=checkpoint_path)
    expected_raw_dtype = resolve_configured_storage_dtype(cfg)
    verifier = CacheVerifier(cfg, checkpoint_path=checkpoint_path, mode=mode)
    seen_dirs: set[str] = set()
    for output_dir_value in output_dirs:
        output_dir_str = str(output_dir_value)
        if output_dir_str in seen_dirs:
            continue
        seen_dirs.add(output_dir_str)
        output_path = Path(output_dir_str)
        all_found = True
        for stem in volume_stems:
            pred_file = output_path / stem / suffix
            if (
                not os.path.exists(pred_file)
                or not is_valid_hdf5_prediction_file(pred_file, expected_dtype=expected_raw_dtype)
                or not verifier.accepts(pred_file, final=False)
            ):
                all_found = False
                break
        if all_found:
            return True
    if not verifier.has_weights:
        verifier.raise_if_stale()
    return False


def preflight_test_cache_hit(
    cfg: Config, datamodule: Any, checkpoint_path: str | None = None
) -> tuple[bool, str | None, int]:
    """Check if test outputs already exist so inference and ckpt restore can be skipped."""
    if _uses_bucket(cfg):
        return False, None, 0
    explicit_prediction = resolve_tta_result_path_override(cfg)
    if isinstance(explicit_prediction, str) and explicit_prediction.strip():
        pred_file = Path(explicit_prediction).expanduser()
        if not pred_file.is_absolute():
            pred_file = Path.cwd() / pred_file

        if os.path.exists(pred_file) and is_valid_hdf5_prediction_file(pred_file):
            return (
                True,
                intermediate_prediction_cache_suffix(cfg, checkpoint_path=checkpoint_path),
                1,
            )

        print(
            "  WARNING: inference.load_tta_path file missing or unreadable "
            f"during preflight: {pred_file}. "
            "Falling back to normal cache/inference flow."
        )

    output_dir_value = getattr(cfg.inference, "save_path", None)
    if not output_dir_value:
        return False, None, 0

    test_data_dicts = getattr(datamodule, "test_data_dicts", None)
    if not test_data_dicts:
        return False, None, 0

    from ..utils.output_naming import _stem_from_image_path

    filenames = []
    for data_dict in test_data_dicts:
        if not isinstance(data_dict, dict):
            return False, None, 0
        image_path = data_dict.get("image")
        if not image_path:
            return False, None, 0
        # Use the canonical per-volume stem so preflight matches the writers.
        filenames.append(_stem_from_image_path(str(image_path)))

    verifier = CacheVerifier(cfg, checkpoint_path=checkpoint_path)
    cache_hit, loaded_suffix, _resolved_files = resolve_cached_prediction_files(
        Path(output_dir_value),
        filenames,
        resolve_prediction_cache_suffix(cfg, mode="test", checkpoint_path=checkpoint_path),
        fallback_tta_suffixes=intermediate_prediction_cache_suffix_candidates(
            cfg, checkpoint_path=checkpoint_path
        ),
        preferred_decoded_suffix=final_prediction_output_tag(cfg, checkpoint_path=checkpoint_path),
        expected_raw_dtype=resolve_configured_storage_dtype(cfg),
        verifier=verifier,
    )
    if not cache_hit:
        if not verifier.has_weights:
            verifier.raise_if_stale()
        return False, None, len(filenames)
    return True, loaded_suffix, len(filenames)


def is_test_evaluation_enabled(cfg: Config) -> bool:
    """Return whether test-time evaluation is enabled."""
    evaluation_cfg = getattr(cfg, "evaluation", None)
    if evaluation_cfg is None:
        return False
    if isinstance(evaluation_cfg, dict):
        return bool(evaluation_cfg.get("enabled", False))
    return bool(getattr(evaluation_cfg, "enabled", False))


def try_cache_only_test_execution(
    cfg: Config,
    mode: str,
    shard_id: int | None = None,
    num_shards: int | None = None,
    checkpoint_path: str | None = None,
) -> bool:
    """Return True when the test run is already complete on disk.

    That is the case when every volume's final segmentation is cached and current and
    evaluation is off; no file is read. Every other cache state returns False and is
    replayed through the test step.
    """
    if mode != "test":
        return False
    # Chunked raw-prediction inference caches per chunk (skip-on-exists lives
    # inside the chunked path) and shards by chunk grid, not by whole volume.
    # The whole-volume cache-only path here does not model per-chunk artifacts,
    # and under --shard-id/--num-shards its volume sharding would strand every
    # shard but shard 0 for a single-volume input. Let the chunked path own it.
    if is_chunked_raw_inference(cfg) or _uses_bucket(cfg):
        return False
    saved_prediction_path = getattr(getattr(cfg, "decoding", None), "load_prediction_path", "")
    if isinstance(saved_prediction_path, str) and saved_prediction_path.strip():
        return False
    explicit_tta_path = resolve_tta_result_path_override(cfg)
    if isinstance(explicit_tta_path, str) and explicit_tta_path.strip():
        return False
    data_cfg = getattr(cfg, "data", None)
    if data_cfg is None:
        return False
    output_dir_value = getattr(cfg.inference, "save_path", None)
    test_image = getattr(getattr(data_cfg, "test", None), "image", None)
    if not output_dir_value or not test_image:
        return False

    from connectomics.utils.path_utils import expand_file_paths

    try:
        test_image_paths = expand_file_paths(test_image)
    except Exception as exc:
        print(f"  WARNING: Cache-only preflight skipped: failed to resolve test_image paths: {exc}")
        return False

    if not test_image_paths:
        return False

    if shard_id is not None and num_shards is not None:
        test_image_paths = test_image_paths[shard_id::num_shards]
        if not test_image_paths:
            print(f"  Shard {shard_id}/{num_shards} is empty, nothing to do.")
            return True

    output_dir = Path(output_dir_value)
    cache_suffix = resolve_prediction_cache_suffix(cfg, mode, checkpoint_path=checkpoint_path)
    from ..utils.output_naming import _stem_from_image_path

    filenames = [_stem_from_image_path(str(p)) for p in test_image_paths]

    verifier = CacheVerifier(cfg, checkpoint_path=checkpoint_path)
    cache_hit, loaded_suffix, _resolved_files = resolve_cached_prediction_files(
        output_dir,
        filenames,
        cache_suffix,
        fallback_tta_suffixes=intermediate_prediction_cache_suffix_candidates(
            cfg, checkpoint_path=checkpoint_path
        ),
        preferred_decoded_suffix=final_prediction_output_tag(cfg, checkpoint_path=checkpoint_path),
        expected_raw_dtype=resolve_configured_storage_dtype(cfg),
        verifier=verifier,
    )
    if not cache_hit:
        if not verifier.has_weights:
            verifier.raise_if_stale()
        return False

    # Only a finished run needs nothing more: every final segmentation is current and
    # no score is asked for. Anything left to decode or evaluate is replayed by
    # ``run_prediction_replay`` through the test step, which loads the files itself.
    if is_raw_cache_suffix(loaded_suffix) or is_test_evaluation_enabled(cfg):
        return False

    print(f"  [OK]Final predictions on disk for {len(filenames)} volume(s); nothing to run.")
    print("[OK]Test completed successfully (cache-only preflight).")
    return True


def stamp_final_outputs(
    cfg: Config,
    filenames: list[str],
    final_suffix: str,
    *,
    checkpoint_path: str | None,
    mode: str = "test",
) -> None:
    """Store the final provenance record on the decoded artifacts of ``filenames``."""
    from connectomics.decoding.output import _resolve_decoded_output_dir

    stamp_volume_artifacts(
        _resolve_decoded_output_dir(cfg),
        filenames,
        final_suffix,
        final_provenance(cfg, checkpoint_path=checkpoint_path, mode=mode),
    )


def handle_test_cache_hit(
    args: Any,
    cfg: Config,
    cached_suffix: str | None,
    cache_count: int,
    ckpt_path: str | None,
) -> tuple[bool, None]:
    """Print cache-hit status and return whether the test loop can be skipped."""
    if is_raw_cache_suffix(cached_suffix):
        print("  [OK]Loaded intermediate predictions from disk, skipping inference")
    else:
        print(
            "  [OK]Loaded final predictions from disk, skipping inference/decoding/postprocessing"
        )

    if ckpt_path:
        print(
            f"  INFO:Cache preflight hit for {cache_count} volume(s); "
            "skipping checkpoint weight restore for test."
        )

    should_skip_test_loop = (
        args.mode == "test"
        and not is_raw_cache_suffix(cached_suffix)
        and not is_test_evaluation_enabled(cfg)
    )
    if should_skip_test_loop:
        print("Skipping the test loop entirely (cache preflight hit).")
        print("[OK]Test completed successfully (cache-only preflight).")

    return should_skip_test_loop, None


__all__ = [
    "create_decode_only_datamodule",
    "handle_test_cache_hit",
    "has_cached_final_predictions",
    "has_cached_predictions_in_output_dir",
    "has_tta_prediction_file",
    "is_test_evaluation_enabled",
    "is_valid_hdf5_prediction_file",
    "preflight_test_cache_hit",
    "resolve_cached_prediction_files",
    "resolve_tta_result_path_override",
    "stamp_final_outputs",
    "try_cache_only_test_execution",
]
