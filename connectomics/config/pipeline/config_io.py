"""
Configuration I/O, validation, and path resolution for OmegaConf configuration system.

Provides helpers for loading, saving, validating, and manipulating configs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.resources
import os
import posixpath
import re
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from omegaconf import DictConfig, ListConfig, OmegaConf

from ...utils.config_access import cfg_get
from ..schema import Config
from ..schema.inference import normalize_autocast_dtype
from ..schema.monitor import normalize_progress_bar, validate_nan_check_interval
from ..schema.root import MergeContext
from .profile_engine import _YAML_PROFILE_ENGINE
from .stage_resolver import _collect_explicit_paths

# ---------------------------------------------------------------------------
# Config loading helpers
# ---------------------------------------------------------------------------

_PKG_URI_PREFIX = "pkg://"


def _is_pkg_uri(value: Union[str, Path]) -> bool:
    return isinstance(value, str) and value.startswith(_PKG_URI_PREFIX)


def _parse_pkg_uri(uri: str, source_desc: Any) -> Tuple[str, str]:
    """Parse ``pkg://<package>/<relpath>`` into ``(package_name, normalized_relpath)``."""
    body = uri[len(_PKG_URI_PREFIX) :]
    package_name, sep, rel_path = body.partition("/")
    if not package_name or not sep or not rel_path:
        raise ValueError(
            f"Invalid pkg:// URI {uri!r} in {source_desc}: "
            "expected 'pkg://<package>/<relative_path>'"
        )
    norm_rel = posixpath.normpath(rel_path)
    if norm_rel in ("", ".") or norm_rel == ".." or norm_rel.startswith(("../", "/")):
        raise ValueError(f"Invalid pkg:// resource path {uri!r} in {source_desc}")
    return package_name, norm_rel


def _resolve_pkg_resource(
    package_name: str,
    rel_path: str,
    raw_entry: str,
    source_desc: Any,
) -> Any:
    """Resolve a package resource traversable and verify that it exists as a file."""
    try:
        root = importlib.resources.files(package_name)
    except (ModuleNotFoundError, TypeError) as exc:
        raise FileNotFoundError(
            f"Base config package not found: {raw_entry} "
            f"(package {package_name!r}) in {source_desc}"
        ) from exc

    resource = root.joinpath(*rel_path.split("/"))
    if not resource.is_file():
        raise FileNotFoundError(
            f"Base config not found: {raw_entry} "
            f"(resolved to {_PKG_URI_PREFIX}{package_name}/{rel_path}) in {source_desc}"
        )
    return resource


def _canonical_config_source(config_source: Union[str, Path]) -> Union[Path, str]:
    if _is_pkg_uri(config_source):
        pkg_name, norm_rel = _parse_pkg_uri(str(config_source), config_source)
        return f"{_PKG_URI_PREFIX}{pkg_name}/{norm_rel}"
    return Path(config_source).resolve()


def _load_yaml_config(config_source: Union[Path, str]) -> Any:
    if _is_pkg_uri(config_source):
        pkg_name, norm_rel = _parse_pkg_uri(str(config_source), config_source)
        resource = _resolve_pkg_resource(pkg_name, norm_rel, str(config_source), config_source)
        with importlib.resources.as_file(resource) as file_path:
            return OmegaConf.load(file_path)

    path = Path(config_source)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return OmegaConf.load(path)


def _normalize_base_paths(base_field: Any, config_path: Union[Path, str]) -> List[Union[Path, str]]:
    """Normalize `_base_` field to an ordered list of absolute paths or canonical pkg:// URIs."""
    if base_field is None:
        return []

    if isinstance(base_field, (str, Path)):
        base_entries = [str(base_field)]
    elif isinstance(base_field, (list, tuple, ListConfig)):
        base_entries = [str(item) for item in base_field]
    else:
        raise TypeError(
            f"Invalid _base_ value in {config_path}: expected string or list, "
            f"got {type(base_field)}"
        )

    resolved_sources: List[Union[Path, str]] = []
    for base_entry in base_entries:
        if _is_pkg_uri(base_entry):
            pkg_name, norm_rel = _parse_pkg_uri(base_entry, config_path)
            _resolve_pkg_resource(pkg_name, norm_rel, base_entry, config_path)
            resolved_sources.append(f"{_PKG_URI_PREFIX}{pkg_name}/{norm_rel}")
            continue

        if _is_pkg_uri(config_path):
            if os.path.isabs(base_entry):
                base_path = Path(base_entry).resolve()
                if not base_path.exists():
                    raise FileNotFoundError(
                        f"Base config not found: {base_entry} "
                        f"(resolved to {base_path}) in {config_path}"
                    )
                resolved_sources.append(base_path)
            else:
                pkg_name, parent_rel = _parse_pkg_uri(str(config_path), config_path)
                parent_dir = posixpath.dirname(parent_rel)
                joined = posixpath.normpath(posixpath.join(parent_dir, base_entry))
                if joined in ("", ".") or joined == ".." or joined.startswith(("../", "/")):
                    raise FileNotFoundError(
                        f"Base config path escapes package {pkg_name!r}: "
                        f"{base_entry} in {config_path}"
                    )
                _resolve_pkg_resource(pkg_name, joined, base_entry, config_path)
                resolved_sources.append(f"{_PKG_URI_PREFIX}{pkg_name}/{joined}")
            continue

        base_path = Path(base_entry)
        if not base_path.is_absolute():
            base_path = (Path(config_path).parent / base_path).resolve()
        if not base_path.exists():
            raise FileNotFoundError(
                f"Base config not found: {base_entry} (resolved to {base_path}) in {config_path}"
            )
        resolved_sources.append(base_path)

    return resolved_sources


def _load_config_with_bases(
    config_path: Union[Path, str],
    loading_stack: Tuple[Union[Path, str], ...] = (),
) -> DictConfig:
    """Load YAML config recursively with `_base_` inheritance."""
    canonical_source = _canonical_config_source(config_path)
    if canonical_source in loading_stack:
        cycle = " -> ".join(str(p) for p in (*loading_stack, canonical_source))
        raise ValueError(f"Detected cyclic _base_ config inheritance: {cycle}")

    yaml_conf = _load_yaml_config(canonical_source)
    if yaml_conf is None:
        yaml_conf = OmegaConf.create({})
    if not isinstance(yaml_conf, DictConfig):
        raise TypeError(
            f"Config root must be a mapping in {canonical_source}, got {type(yaml_conf)} instead"
        )

    base_field = yaml_conf.get("_base_", None)
    if "_base_" in yaml_conf:
        del yaml_conf["_base_"]

    merged_base = OmegaConf.create({})
    for base_source in _normalize_base_paths(base_field, canonical_source):
        base_conf = _load_config_with_bases(base_source, (*loading_stack, canonical_source))
        merged_base = OmegaConf.merge(merged_base, base_conf)

    return OmegaConf.merge(merged_base, yaml_conf)


# ---------------------------------------------------------------------------
# Unconsumed-key validation
# ---------------------------------------------------------------------------


def _raise_unconsumed_keys(yaml_conf: DictConfig) -> None:
    """Reject top-level YAML keys that don't match any Config dataclass field.

    Called after profile engine cleanup so only unconsumed keys remain.
    Catches typos like ``mode`` instead of ``model``.
    """
    known_fields = {f.name for f in dataclasses.fields(Config)}
    # Also allow internal keys that are used by the config system
    known_fields.update({"_base_"})

    for key in yaml_conf.keys():
        if str(key) not in known_fields:
            raise ValueError(
                f"Unknown top-level config key '{key}'. "
                f"Known fields: {sorted(known_fields - {'_base_'})}. "
                "Remove the key or move it under the correct config section."
            )


_INFERENCE_RUNTIME_ALIAS_REPLACEMENTS = {
    "head": "model.head",
    "select_channel": "model.select_channel",
    "crop_pad": "model.crop_pad",
    "strategy": "execution.strategy",
    "do_eval": "execution.do_eval",
    "sliding_window": "window",
    # Storage-leaf renames (v3 naming convention).
    "save": "save_results",
    "save_prediction": "save_results",
    "save_inference": "save_results",
    "output_path": "save_path",
    "cache_suffix": "save_cache_suffix",
    "dtype": "save_dtype",
    "backend": "save_backend",
    "compression": "save_compression",
    # Deleted dead fields.
    "chunks": "save_path (`chunks` was unused; field removed)",
    "write_mode": "save_path (`write_mode` was unused; field removed)",
    # Load-leaf rename.
    "tta_result_path": "load_tta_path",
}

# Deleted fields no stage ever read; the value is the replacement hint.
_INFERENCE_REMOVED_FIELD_HINTS = {
    "system": "It was never applied; use the stage-level `system` section (e.g. `test.system`).",
    "test_time_augmentation.flip_combinations": "It was never read; use `flip_axes`.",
    "test_time_augmentation.transforms": (
        "It was never read; use `flip_axes` / `rotation90_axes`."
    ),
}

_INFERENCE_CONFIG_ROOTS = ("inference", "default.inference", "test.inference", "tune.inference")

_DECODING_RUNTIME_ALIAS_REPLACEMENTS = {
    "output_path": "save_path",
    "output_suffix": "save_suffix",
    "input_prediction_path": "load_prediction_path",
}

_DECODING_CONFIG_ROOTS = ("decoding", "default.decoding", "test.decoding", "tune.decoding")

_MONITOR_CHECKPOINT_RENAMES = {
    "dirpath": (
        "field hoisted. Use top-level `save_path` instead "
        "(sibling of `monitor`, `inference`, `decoding`, `tune`)."
    ),
    "save_path": (
        "field hoisted. Use top-level `save_path` instead "
        "(sibling of `monitor`, `inference`, `decoding`, `tune`)."
    ),
    "use_timestamp": (
        "field removed. Train mode is always timestamped; test/tune modes are never timestamped."
    ),
}
_MONITOR_CHECKPOINT_ROOTS = (
    "monitor.checkpoint",
    "default.monitor.checkpoint",
    "train.monitor.checkpoint",
)

# `tune.output:` block was hoisted; reject the entire sub-block.
_TUNE_OUTPUT_FIELD_REPLACEMENTS = {
    "output_dir": "save_path",
    "output_pred": "save_predictions_path",
    "save_study": "save_study",
}


def _path_is_or_descendant(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(f"{prefix}.")


def _reject_inference_runtime_alias_paths(explicit_field_paths: set[str]) -> None:
    """Reject YAML use of removed inference runtime aliases and renamed leaves.

    The alias fields no longer exist on the dataclass; this turns the bare
    OmegaConf unknown-key error into a hint naming the canonical field.
    """
    for root in _INFERENCE_CONFIG_ROOTS:
        for alias, canonical_tail in _INFERENCE_RUNTIME_ALIAS_REPLACEMENTS.items():
            alias_path = f"{root}.{alias}"
            if any(_path_is_or_descendant(path, alias_path) for path in explicit_field_paths):
                raise ValueError(
                    f"`{alias_path}` was removed and cannot be set in YAML. "
                    f"Use `{root}.{canonical_tail}` instead."
                )
        for removed, hint in _INFERENCE_REMOVED_FIELD_HINTS.items():
            removed_path = f"{root}.{removed}"
            if any(_path_is_or_descendant(path, removed_path) for path in explicit_field_paths):
                raise ValueError(f"`{removed_path}` was removed. {hint}")

    for root in _DECODING_CONFIG_ROOTS:
        for alias, canonical_tail in _DECODING_RUNTIME_ALIAS_REPLACEMENTS.items():
            alias_path = f"{root}.{alias}"
            if any(_path_is_or_descendant(path, alias_path) for path in explicit_field_paths):
                raise ValueError(
                    f"`{alias_path}` was renamed. Use `{root}.{canonical_tail}` instead."
                )

    for root in _MONITOR_CHECKPOINT_ROOTS:
        for alias, replacement in _MONITOR_CHECKPOINT_RENAMES.items():
            alias_path = f"{root}.{alias}"
            if any(_path_is_or_descendant(path, alias_path) for path in explicit_field_paths):
                if replacement.startswith("field "):
                    raise ValueError(f"`{alias_path}` {replacement}")
                raise ValueError(f"`{alias_path}` was renamed. Use `{root}.{replacement}` instead.")

    # tune.output:* sub-block hoisted to tune.save_*
    for tune_root in ("tune", "default.tune"):
        block = f"{tune_root}.output"
        if any(_path_is_or_descendant(path, block) for path in explicit_field_paths):
            # Find the most specific complaint
            for alias, canonical_tail in _TUNE_OUTPUT_FIELD_REPLACEMENTS.items():
                alias_path = f"{block}.{alias}"
                if any(_path_is_or_descendant(path, alias_path) for path in explicit_field_paths):
                    raise ValueError(
                        f"`{alias_path}` was hoisted. Use `{tune_root}.{canonical_tail}` instead."
                    )
            raise ValueError(
                f"`{block}` block was removed. Hoist its fields to "
                f"`{tune_root}.save_*` siblings (e.g. output_dir → save_path, "
                "output_pred → save_predictions_path)."
            )


def _reject_inference_runtime_alias_config(conf: DictConfig) -> None:
    _reject_inference_runtime_alias_paths(_collect_explicit_paths(conf))


def _canonical_config_for_serialization(cfg: Config) -> DictConfig:
    """Return a YAML-facing plain config (no structured typing attached)."""
    conf = OmegaConf.to_container(OmegaConf.structured(cfg), resolve=False)
    return OmegaConf.create(conf)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(config_path: Union[str, Path]) -> Config:
    """
    Load configuration from YAML file or ``pkg://<package>/<relpath>`` resource.

    Args:
        config_path: Path to YAML configuration file or ``pkg://`` URI

    Returns:
        Config object with defaults merged
    """
    canonical_source = _canonical_config_source(config_path)
    yaml_conf = _load_config_with_bases(canonical_source)
    yaml_conf = _YAML_PROFILE_ENGINE.apply(yaml_conf)

    # Tutorial-local parameters are resolved before strict schema validation and
    # never become part of the runtime configuration.  This keeps machine paths
    # in one inherited ``params.yaml`` without weakening Config's unknown-key
    # protection for actual settings.
    params = yaml_conf.get("params")
    if params is not None and not isinstance(params, (DictConfig, dict)):
        raise ValueError("params must be a mapping")
    if params is not None:
        OmegaConf.resolve(yaml_conf)
        del yaml_conf["params"]

    _raise_unconsumed_keys(yaml_conf)

    explicit_field_paths = _collect_explicit_paths(yaml_conf)
    _reject_inference_runtime_alias_paths(explicit_field_paths)

    # Merge with structured config defaults
    default_conf = OmegaConf.structured(Config)
    merged = OmegaConf.merge(default_conf, yaml_conf)

    # Convert to dataclass instance
    cfg = OmegaConf.to_object(merged)

    merge_context = getattr(cfg, "_merge_context", None)
    if not isinstance(merge_context, MergeContext):
        merge_context = MergeContext()
        cfg._merge_context = merge_context
    merge_context.explicit_field_paths = explicit_field_paths
    return cfg


# ---------------------------------------------------------------------------
# Config save / merge / CLI
# ---------------------------------------------------------------------------


def save_config(cfg: Config, save_path: Union[str, Path]) -> None:
    """
    Save configuration to YAML file.

    Args:
        cfg: Config object to save
        save_path: Path where to save the YAML file
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    omega_conf = _canonical_config_for_serialization(cfg)
    OmegaConf.save(omega_conf, save_path)


def merge_configs(base_cfg: Config, *override_cfgs: Union[Config, Dict, str, Path]) -> Config:
    """
    Merge multiple configurations together.

    Args:
        base_cfg: Base configuration
        *override_cfgs: One or more override configs (Config, dict, or path to YAML)

    Returns:
        Merged Config object
    """
    result = OmegaConf.structured(base_cfg)

    for override_cfg in override_cfgs:
        if isinstance(override_cfg, (str, Path)):
            override_omega = OmegaConf.load(override_cfg)
            _reject_inference_runtime_alias_config(override_omega)
        elif isinstance(override_cfg, Config):
            override_omega = OmegaConf.structured(override_cfg)
        elif isinstance(override_cfg, (dict, DictConfig)):
            override_omega = OmegaConf.create(override_cfg)
            _reject_inference_runtime_alias_config(override_omega)
        else:
            raise TypeError(f"Unsupported config type: {type(override_cfg)}")

        result = OmegaConf.merge(result, override_omega)

    return OmegaConf.to_object(result)


def update_from_cli(cfg: Config, overrides: List[str]) -> Config:
    """
    Update config from command-line overrides.

    Supports dot notation and list indexing:
        - 'data.dataloader.batch_size=4'
        - 'decoding.steps[0].kwargs.threshold=0.74'

    Args:
        cfg: Base Config object
        overrides: List of 'key=value' strings

    Returns:
        Updated Config object
    """
    prior_merge_context = getattr(cfg, "_merge_context", None)
    prior_explicit_paths: set[str] = set()
    if isinstance(prior_merge_context, MergeContext):
        prior_explicit_paths = set(prior_merge_context.explicit_field_paths)

    cfg_omega = OmegaConf.structured(cfg)

    plain: List[str] = []
    indexed: List[Tuple[str, str]] = []
    for ov in overrides:
        key, sep, value = ov.partition("=")
        if not sep:
            raise ValueError(f"Override missing '=': {ov!r}")
        if "[" in key:
            indexed.append((key, value))
        else:
            plain.append(ov)

    cli_explicit_paths: set[str] = set()

    if plain:
        cli_conf = OmegaConf.from_dotlist(plain)
        _reject_inference_runtime_alias_config(cli_conf)
        cli_explicit_paths.update(_collect_explicit_paths(cli_conf))
        cfg_omega = OmegaConf.merge(cfg_omega, cli_conf)

    for key, raw_value in indexed:
        parsed = OmegaConf.create(f"v: {raw_value}").v
        OmegaConf.update(cfg_omega, key, parsed, merge=True)
        cli_explicit_paths.update(_expand_indexed_key_paths(key))

    cfg = OmegaConf.to_object(cfg_omega)

    merge_context = getattr(cfg, "_merge_context", None)
    if not isinstance(merge_context, MergeContext):
        merge_context = MergeContext()
        cfg._merge_context = merge_context
    merge_context.explicit_field_paths = prior_explicit_paths | cli_explicit_paths

    return cfg


def _expand_indexed_key_paths(key: str) -> set[str]:
    """Expand a dotted+bracketed CLI key into all prefix paths it touches.

    Mirrors ``_collect_explicit_paths`` output so that downstream stage
    resolution sees the leaf and every ancestor as explicit.
    """
    paths: set[str] = set()
    parts = key.split(".")
    acc = ""
    for part in parts:
        # Split a token like ``steps[0][1]`` into ``steps`` + ``[0]`` + ``[1]``.
        bracket_split = re.split(r"(\[\d+\])", part)
        for piece in bracket_split:
            if not piece:
                continue
            if piece.startswith("["):
                acc = f"{acc}{piece}"
            else:
                acc = f"{acc}.{piece}" if acc else piece
            paths.add(acc)
    return paths


# ---------------------------------------------------------------------------
# Config serialization
# ---------------------------------------------------------------------------


def to_dict(cfg: Config, resolve: bool = True) -> Dict[str, Any]:
    """
    Convert Config to dictionary.

    Args:
        cfg: Config object
        resolve: Whether to resolve variable interpolations

    Returns:
        Dictionary representation
    """
    omega_conf = _canonical_config_for_serialization(cfg)
    return OmegaConf.to_container(omega_conf, resolve=resolve)


def from_dict(d: Dict[str, Any]) -> Config:
    """
    Create Config from dictionary.

    Args:
        d: Dictionary with configuration values

    Returns:
        Config object
    """
    default_conf = OmegaConf.structured(Config)
    dict_conf = OmegaConf.create(d)
    _reject_inference_runtime_alias_config(dict_conf)
    merged = OmegaConf.merge(default_conf, dict_conf)
    return OmegaConf.to_object(merged)


def print_config(cfg: Config, resolve: bool = True) -> None:
    """
    Pretty print configuration.

    Args:
        cfg: Config to print
        resolve: Whether to resolve variable interpolations
    """
    omega_conf = _canonical_config_for_serialization(cfg)
    print(OmegaConf.to_yaml(omega_conf, resolve=resolve))


# ---------------------------------------------------------------------------
# Config validation (with cross-section warnings from Recommendation 3)
# ---------------------------------------------------------------------------


def validate_config(cfg: Config) -> None:
    """
    Validate configuration values.

    Args:
        cfg: Config object to validate

    Raises:
        ValueError: If configuration is invalid
    """
    normalize_progress_bar(cfg.monitor.logging.progress_bar)
    validate_nan_check_interval(cfg.monitor.nan_detection.check_every_n_steps)
    normalize_autocast_dtype(cfg.inference.window.autocast_dtype)
    if cfg.inference.checkpoint_weights not in {"raw", "ema"}:
        raise ValueError("inference.checkpoint_weights must be 'raw' or 'ema'")

    # Model validation
    if cfg.model.in_channels <= 0:
        raise ValueError("model.in_channels must be positive")
    if cfg.model.out_channels <= 0:
        raise ValueError("model.out_channels must be positive")
    model_heads = getattr(cfg.model, "heads", None) or {}
    inference_head = cfg_get(cfg_get(cfg_get(cfg, "inference", None), "model", None), "head", None)
    images_cfg = getattr(getattr(getattr(cfg, "monitor", None), "logging", None), "images", None)
    visualization_head = getattr(images_cfg, "head", None) if images_cfg is not None else None
    if model_heads:
        arch_type = getattr(cfg.model.arch, "type", "")
        if arch_type not in {"mednext", "mednext_custom"}:
            raise ValueError(
                "model.heads is currently only supported for architecture "
                f"'mednext' or 'mednext_custom' (got '{arch_type}')."
            )

        for head_name, head_cfg in model_heads.items():
            head_out_channels = int(getattr(head_cfg, "out_channels", 0))
            head_num_blocks = int(getattr(head_cfg, "num_blocks", 0))
            head_hidden_channels = getattr(head_cfg, "hidden_channels", None)
            if head_hidden_channels is not None:
                head_hidden_channels = int(head_hidden_channels)
            if head_out_channels <= 0:
                raise ValueError(
                    f"model.heads.{head_name}.out_channels must be positive "
                    f"(got {head_out_channels})"
                )
            if head_num_blocks < 0:
                raise ValueError(
                    f"model.heads.{head_name}.num_blocks must be non-negative "
                    f"(got {head_num_blocks})"
                )
            if head_hidden_channels is not None and head_hidden_channels <= 0:
                raise ValueError(
                    f"model.heads.{head_name}.hidden_channels must be positive "
                    f"(got {head_hidden_channels})"
                )

        primary_head = getattr(cfg.model, "primary_head", None)
        if primary_head is not None and primary_head not in model_heads:
            raise ValueError(
                f"model.primary_head='{primary_head}' is not present in model.heads "
                f"({sorted(model_heads.keys())})."
            )
        if inference_head is not None:
            # Accept comma-separated lists (merged-heads inference); each name must exist.
            inference_head_names = (
                [h.strip() for h in inference_head.split(",") if h.strip()]
                if isinstance(inference_head, str) and "," in inference_head
                else [inference_head]
            )
            missing = [h for h in inference_head_names if h not in model_heads]
            if missing:
                raise ValueError(
                    f"inference.model.head={inference_head_names} references unknown heads "
                    f"{missing}; available: {sorted(model_heads.keys())}."
                )
        if (
            visualization_head is not None
            and visualization_head != "all"
            and visualization_head not in model_heads
        ):
            raise ValueError(
                f"monitor.logging.images.head='{visualization_head}' is not present in "
                f"model.heads ({sorted(model_heads.keys())})."
            )
    elif inference_head is not None:
        raise ValueError("inference.model.head requires model.heads to be configured")
    elif visualization_head is not None:
        raise ValueError("monitor.logging.images.head requires model.heads to be configured")
    if len(cfg.model.input_size) not in [2, 3]:
        raise ValueError(
            f"model.input_size must be 2D or 3D (got length {len(cfg.model.input_size)})"
        )

    # System validation
    if cfg.system.num_workers < 0:
        raise ValueError("system.num_workers must be non-negative")

    # Data validation
    if len(cfg.data.dataloader.patch_size) not in [2, 3]:
        raise ValueError(
            "data.dataloader.patch_size must be 2D or 3D "
            f"(got length {len(cfg.data.dataloader.patch_size)})"
        )
    target_context = getattr(cfg.data.dataloader, "target_context", None) or []
    if target_context:
        spatial_ndim = len(cfg.data.dataloader.patch_size)
        if len(target_context) not in (spatial_ndim, 2 * spatial_ndim):
            raise ValueError(
                "data.dataloader.target_context must have length "
                f"{spatial_ndim} (trailing-only) or {2 * spatial_ndim} (pre+post), "
                f"got {len(target_context)}"
            )
        if any(int(v) < 0 for v in target_context):
            raise ValueError("data.dataloader.target_context values must be non-negative")
    if cfg.data.dataloader.batch_size <= 0:
        raise ValueError("data.dataloader.batch_size must be positive")

    strategy = str(cfg.inference.execution.strategy).lower()
    if strategy not in {"whole_volume", "chunked"}:
        raise ValueError("inference.execution.strategy must be 'whole_volume' or 'chunked'")
    chunking_cfg = getattr(cfg.inference, "chunking", None)
    chunking_enabled = bool(getattr(chunking_cfg, "enabled", False)) or strategy == "chunked"
    if chunking_enabled:
        if len(cfg.data.dataloader.patch_size) != 3:
            raise ValueError("inference.chunking requires 3D data.dataloader.patch_size")
        axes = str(getattr(chunking_cfg, "axes", "all")).lower()
        if axes not in {"all", "z"}:
            raise ValueError("inference.chunking.axes must be 'all' or 'z'")
        output_mode = str(getattr(chunking_cfg, "output_mode", "decoded")).lower()
        if output_mode not in {"decoded", "raw_prediction"}:
            raise ValueError("inference.chunking.output_mode must be 'decoded' or 'raw_prediction'")
        stitch = str(getattr(chunking_cfg, "stitch", "virtual")).lower()
        if stitch not in {"virtual", "copy"}:
            raise ValueError("inference.chunking.stitch must be 'virtual' or 'copy'")
        chunk_size = getattr(chunking_cfg, "chunk_size", None)
        if not chunk_size or len(chunk_size) != 3:
            raise ValueError("inference.chunking.chunk_size must be a length-3 ZYX list")
        if any(int(v) <= 0 for v in chunk_size):
            raise ValueError("inference.chunking.chunk_size values must be positive")
        halo = getattr(chunking_cfg, "halo", None)
        if halo is None or len(halo) != 3:
            raise ValueError("inference.chunking.halo must be a length-3 ZYX list")
        if any(int(v) < 0 for v in halo):
            raise ValueError("inference.chunking.halo values must be non-negative")
        stitching = getattr(chunking_cfg, "stitching", None)
        if stitching is not None:
            min_contact = int(getattr(stitching, "min_contact", 1))
            if min_contact <= 0:
                raise ValueError("inference.chunking.stitching.min_contact must be positive")

    # Optimizer validation
    if cfg.optimization.optimizer.lr <= 0:
        raise ValueError("optimization.optimizer.lr must be positive")
    if cfg.optimization.optimizer.weight_decay < 0:
        raise ValueError("optimization.optimizer.weight_decay must be non-negative")

    # Training validation
    # [FIX 2] Allow max_epochs to be 0 or negative when using step-based training
    max_steps_cfg = getattr(cfg.optimization, "max_steps", None)
    if max_steps_cfg is None or max_steps_cfg <= 0:
        # Epoch-based training: max_epochs must be positive
        if cfg.optimization.max_epochs <= 0:
            raise ValueError("optimization.max_epochs must be positive when max_steps is not set")
    # If max_steps is set, max_epochs can be anything (will be overridden to -1 in trainer)

    if cfg.optimization.gradient_clip_val < 0:
        raise ValueError("optimization.gradient_clip_val must be non-negative")
    val_check_unit = str(getattr(cfg.optimization, "val_check_interval_unit", "epoch")).lower()
    if val_check_unit not in {"epoch", "step"}:
        raise ValueError("optimization.val_check_interval_unit must be 'epoch' or 'step'")
    if cfg.optimization.accumulate_grad_batches <= 0:
        raise ValueError("optimization.accumulate_grad_batches must be positive")
    if hasattr(cfg.optimization, "ema") and getattr(cfg.optimization.ema, "enabled", False):
        if cfg.optimization.ema.decay <= 0 or cfg.optimization.ema.decay >= 1:
            raise ValueError("optimization.ema.decay must be in (0, 1)")
        if cfg.optimization.ema.warmup_steps < 0:
            raise ValueError("optimization.ema.warmup_steps must be non-negative")

    # Loss validation
    model_loss_cfg = getattr(cfg.model, "loss", None)
    if (
        model_heads
        and model_loss_cfg is not None
        and getattr(model_loss_cfg, "deep_supervision", False)
    ):
        raise ValueError(
            "model.heads is not yet compatible with model.loss.deep_supervision=True. "
            "Disable deep supervision for MedNeXt multi-head models."
        )
    losses_cfg = getattr(model_loss_cfg, "losses", None)
    if losses_cfg is not None:
        for i, entry in enumerate(losses_cfg):
            if not isinstance(entry, dict):
                raise ValueError(f"model.loss.losses[{i}] must be a dict")
            if "function" not in entry:
                raise ValueError(f"model.loss.losses[{i}] must have a 'function' key")
            w = entry.get("weight", 1.0)
            if w < 0:
                raise ValueError(f"model.loss.losses[{i}].weight must be non-negative")
            for head_key in ("pred_head", "pred2_head"):
                head_name = entry.get(head_key)
                if head_name is None:
                    continue
                if not isinstance(head_name, str) or not head_name.strip():
                    raise ValueError(
                        f"model.loss.losses[{i}].{head_key} must be a non-empty string"
                    )
                if not model_heads:
                    raise ValueError(
                        f"model.loss.losses[{i}].{head_key} requires model.heads to be configured"
                    )
                if head_name not in model_heads:
                    raise ValueError(
                        f"model.loss.losses[{i}].{head_key}='{head_name}' is not present in "
                        f"model.heads ({sorted(model_heads.keys())})"
                    )
            if model_heads and len(model_heads) > 1:
                resolved_pred_head = entry.get(
                    "pred_head", getattr(cfg.model, "primary_head", None)
                )
                if resolved_pred_head is None:
                    raise ValueError(
                        f"model.loss.losses[{i}] must define pred_head or model.primary_head "
                        f"when model.heads has multiple entries ({sorted(model_heads.keys())})"
                    )


# ---------------------------------------------------------------------------
# Config hashing and naming
# ---------------------------------------------------------------------------


def get_config_hash(cfg: Config) -> str:
    """
    Generate a hash string for the configuration.

    Useful for experiment tracking and reproducibility.

    Args:
        cfg: Config object

    Returns:
        Hash string
    """
    omega_conf = OmegaConf.structured(cfg)
    yaml_str = OmegaConf.to_yaml(omega_conf, resolve=True)
    return hashlib.md5(yaml_str.encode()).hexdigest()[:8]


def create_experiment_name(cfg: Config) -> str:
    """
    Create a descriptive experiment name from config.

    Args:
        cfg: Config object

    Returns:
        Experiment name string
    """
    parts = [
        cfg.model.arch.type,
        f"bs{cfg.data.dataloader.batch_size}",
        f"lr{cfg.optimization.optimizer.lr:.0e}",
        get_config_hash(cfg),
    ]
    return "_".join(parts)


# ---------------------------------------------------------------------------
# Data path resolution
# ---------------------------------------------------------------------------


def resolve_data_paths(cfg: Config) -> Config:
    """
    Resolve data paths by combining split base paths with relative file paths.

    This function modifies the config in-place by:
    1. Prepending base paths to relative file paths
    2. Expanding glob patterns to actual file lists
    3. Flattening nested lists from glob expansion

    Supported split paths:
    - Training: cfg.data.train.path + cfg.data.train.image/label/mask
    - Validation: cfg.data.val.path + cfg.data.val.image/label/mask
    - Inference/Test: cfg.data.test.path + cfg.data.test.image/label/mask

    Args:
        cfg: Config object to resolve paths for

    Returns:
        Config object with resolved paths (same object, modified in-place)

    Example:
        >>> cfg.data.train.path = "/data/barcode/"
        >>> cfg.data.train.image = ["PT37/*_raw.tif", "file.tif"]
        >>> resolve_data_paths(cfg)
        >>> print(cfg.data.train.image)
        [
            '/data/barcode/PT37/img1_raw.tif',
            '/data/barcode/PT37/img2_raw.tif',
            '/data/barcode/file.tif'
        ]

        >>> cfg.data.test.path = "/data/test/"
        >>> cfg.data.test.image = ["volume_*.tif"]
        >>> resolve_data_paths(cfg)
        >>> print(cfg.data.test.image)
        ['/data/test/volume_1.tif', '/data/test/volume_2.tif']
    """

    def _combine_path(
        base_path: str, file_path: Optional[Union[str, List[str]]]
    ) -> Optional[Union[str, List[str]]]:
        """Helper to combine base path with file path(s) and expand globs."""
        if file_path is None:
            return file_path

        # Handle list of paths
        if isinstance(file_path, list):
            result: List[str] = []
            for p in file_path:
                resolved = _combine_path(base_path, p)
                if resolved is None:
                    continue
                # If resolved is a list (from glob expansion), extend
                if isinstance(resolved, list):
                    result.extend(resolved)
                else:
                    result.append(resolved)
            return result

        # Handle string path
        # Combine with base path if relative
        if (
            base_path
            and not os.path.isabs(file_path)
            and not file_path.startswith(("gs://", "file://"))
        ):
            file_path = os.path.join(base_path, file_path)

        # Expand glob patterns with optional selector support
        # Format: path/*.tiff[0] or path/*.tiff[filename]
        selector_match = re.match(r"^(.+)\[(.+)\]$", file_path)

        if selector_match:
            # Has selector - extract glob pattern and selector
            glob_pattern = selector_match.group(1)
            selector = selector_match.group(2)

            expanded = sorted(glob(glob_pattern))
            if not expanded:
                return file_path  # No matches - return original

            # Select file based on selector
            try:
                # Try numeric index
                index = int(selector)
            except ValueError as err:
                # Not a number, try filename match
                matching = [
                    f for f in expanded if Path(f).name == selector or Path(f).stem == selector
                ]
                if not matching:
                    # Try partial match
                    matching = [f for f in expanded if selector in Path(f).name]
                if matching:
                    return matching[0]
                else:
                    raise ValueError(
                        f"Glob selector '{selector}' did not match any file in pattern "
                        f"'{glob_pattern}' ({len(expanded)} candidates)."
                    ) from err
            if index < -len(expanded) or index >= len(expanded):
                raise ValueError(
                    f"Glob selector index out of range: '{file_path}' resolved to "
                    f"{len(expanded)} files but requested index {index}."
                )
            return expanded[index]

        elif "*" in file_path or "?" in file_path:
            # Standard glob without selector
            expanded = sorted(glob(file_path))
            if expanded:
                return expanded
            else:
                # No matches - return original pattern (will be caught by validation)
                return file_path

        return file_path

    # Prepend root_path to each split's path when the split path is relative
    root_path = getattr(cfg.data, "root_path", "") or ""
    if root_path:
        for split_attr in ("train", "val", "test"):
            split_cfg = getattr(cfg.data, split_attr, None)
            if split_cfg is None:
                continue
            sp = getattr(split_cfg, "path", "") or ""
            if not sp:
                split_cfg.path = root_path
            elif not os.path.isabs(sp):
                split_cfg.path = os.path.join(root_path, sp)

    # Resolve training paths (always expand globs, use train_path as base if available)
    train_base = cfg.data.train.path if cfg.data.train.path else ""
    cfg.data.train.image = _combine_path(train_base, cfg.data.train.image)
    cfg.data.train.label = _combine_path(train_base, cfg.data.train.label)
    cfg.data.train.mask = _combine_path(train_base, cfg.data.train.mask)
    train_json_resolved = _combine_path(train_base, cfg.data.train.json)
    if isinstance(train_json_resolved, list):
        cfg.data.train.json = train_json_resolved[0] if train_json_resolved else None
    else:
        cfg.data.train.json = train_json_resolved

    # Resolve validation paths (always expand globs, use val_path as base if available)
    val_base = cfg.data.val.path if cfg.data.val.path else ""
    cfg.data.val.image = _combine_path(val_base, cfg.data.val.image)
    cfg.data.val.label = _combine_path(val_base, cfg.data.val.label)
    cfg.data.val.mask = _combine_path(val_base, cfg.data.val.mask)
    val_json_resolved = _combine_path(val_base, cfg.data.val.json)
    if isinstance(val_json_resolved, list):
        cfg.data.val.json = val_json_resolved[0] if val_json_resolved else None
    else:
        cfg.data.val.json = val_json_resolved

    def _resolve_split_paths(split_cfg):
        split_path_value = getattr(split_cfg, "path", "")
        split_base = split_path_value if isinstance(split_path_value, str) else ""
        split_cfg.image = _combine_path(split_base, split_cfg.image)
        split_cfg.label = _combine_path(split_base, split_cfg.label)
        split_cfg.mask = _combine_path(split_base, split_cfg.mask)
        split_json_resolved = _combine_path(split_base, split_cfg.json)
        if isinstance(split_json_resolved, list):
            split_cfg.json = split_json_resolved[0] if split_json_resolved else None
        else:
            split_cfg.json = split_json_resolved

    # Resolve inference/test paths from merged runtime cfg.data.
    if getattr(cfg.data, "test", None) is not None:
        _resolve_split_paths(cfg.data.test)

    return cfg
