#!/usr/bin/env python3
"""Validate tutorial-tree YAML configs.

Checks:
1. Canonical tutorial configs can be loaded by the Hydra/OmegaConf loader.
2. Legacy keys that should not appear in tutorials are absent.
3. Absolute paths use the portable ``/path/to/`` placeholder prefix.

Every matched YAML is loaded through the structured Config schema.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from dataclasses import asdict, is_dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml
from omegaconf import OmegaConf

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from connectomics.config import load_config  # noqa: E402
from connectomics.runtime.preflight import validate_runtime_coherence  # noqa: E402

LEGACY_PATTERNS: list[tuple[tuple[str, ...], str]] = [
    (("inference", "data"), "Use `test.data` instead of `inference.data`."),
    (
        ("data", "augmentation", "enabled"),
        "Use per-transform `enabled` flags instead.",
    ),
    (
        ("inference", "test_time_augmentation", "act"),
        "Use `inference.model.channel_activations`.",
    ),
]

for _root in (
    ("inference",),
    ("default", "inference"),
    ("test", "inference"),
    ("tune", "inference"),
):
    _root_path = ".".join(_root)
    LEGACY_PATTERNS.extend(
        [
            (_root + ("head",), f"Use `{_root_path}.model.head`."),
            (_root + ("select_channel",), f"Use `{_root_path}.model.select_channel`."),
            (_root + ("crop_pad",), f"Use `{_root_path}.model.crop_pad`."),
            (_root + ("strategy",), f"Use `{_root_path}.execution.strategy`."),
            (_root + ("do_eval",), f"Use `{_root_path}.execution.do_eval`."),
            (_root + ("sliding_window",), f"Use `{_root_path}.window`."),
            (_root + ("save",), f"Use `{_root_path}.save_results` plus sibling save_* leaves."),
            (_root + ("save_prediction",), f"Use `{_root_path}.save_results`."),
            (_root + ("save_inference",), f"Use `{_root_path}.save_results`."),
            (_root + ("output_path",), f"Use `{_root_path}.save_path`."),
            (_root + ("cache_suffix",), f"Use `{_root_path}.save_cache_suffix`."),
            (_root + ("dtype",), f"Use `{_root_path}.save_dtype`."),
            (_root + ("backend",), f"Use `{_root_path}.save_backend`."),
            (_root + ("compression",), f"Use `{_root_path}.save_compression`."),
            (_root + ("chunks",), f"`{_root_path}.chunks` was deleted (unused field)."),
            (_root + ("write_mode",), f"`{_root_path}.write_mode` was deleted (unused field)."),
            (_root + ("system",), f"`{_root_path}.system` was deleted (never applied)."),
            (
                _root + ("test_time_augmentation", "flip_combinations"),
                f"`{_root_path}.test_time_augmentation.flip_combinations` was deleted (unused).",
            ),
            (
                _root + ("test_time_augmentation", "transforms"),
                f"`{_root_path}.test_time_augmentation.transforms` was deleted (unused field).",
            ),
            (_root + ("tta_result_path",), f"Use `{_root_path}.load_tta_path`."),
        ]
    )

for _root in (
    ("decoding",),
    ("default", "decoding"),
    ("test", "decoding"),
    ("tune", "decoding"),
):
    _root_path = ".".join(_root)
    LEGACY_PATTERNS.extend(
        [
            (
                _root + ("save",),
                f"Use `{_root_path}.save_results` and `{_root_path}.save_intermediate`.",
            ),
            (_root + ("output_path",), f"Use `{_root_path}.save_path`."),
            (_root + ("output_suffix",), f"Use `{_root_path}.save_suffix`."),
            (_root + ("input_prediction_path",), f"Use `{_root_path}.load_prediction_path`."),
        ]
    )

# tune.output: sub-block hoisted to tune.save_*
for _root in (("tune",), ("default", "tune")):
    _root_path = ".".join(_root)
    LEGACY_PATTERNS.extend(
        [
            (_root + ("output", "output_dir"), f"Use `{_root_path}.save_path`."),
            (_root + ("output", "output_pred"), f"Use `{_root_path}.save_predictions_path`."),
            (_root + ("output", "cache_suffix"), "Removed: nothing read it."),
            (_root + ("output", "save_study"), f"Use `{_root_path}.save_study`."),
            (
                _root + ("output",),
                f"`{_root_path}.output` was hoisted; use `{_root_path}.save_*` siblings.",
            ),
        ]
    )

# `data.train.name` is structurally allowed but advisory only — train mode does
# not write per-volume artifacts. Validator emits an info warning but does not
# fail. Implemented inline in the validator main loop.
ADVISORY_PATTERNS: list[tuple[tuple[str, ...], str]] = [
    (
        ("data", "train", "name"),
        "data.train.name has no effect; train mode writes no per-volume artifacts. "
        "Set `data.val.name` or `data.test.name` instead.",
    ),
    (
        ("default", "data", "train", "name"),
        "default.data.train.name has no effect; set under val/test instead.",
    ),
]

# Workflow configs consumed by their own runner (scripts/run_abiss_chunk.py,
# scripts/run_error_correction.py), not by scripts/main.py --config: their top-level
# root is not a Config section, so they are path-checked but not schema-loaded.
WORKFLOW_ROOTS = {"abiss_chunk", "error_correction"}


def _has_path(data: Any, path: tuple[str, ...]) -> bool:
    cur = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return False
        cur = cur[key]
    return True


def _load_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _invalid_absolute_paths(data: Any, prefix: str = "") -> list[str]:
    """Find non-placeholder absolute strings, including nested and inherited values."""
    if isinstance(data, dict):
        return [
            path
            for key, value in data.items()
            for path in _invalid_absolute_paths(value, f"{prefix}.{key}".lstrip("."))
        ]
    if isinstance(data, list):
        return [
            path
            for index, value in enumerate(data)
            for path in _invalid_absolute_paths(value, f"{prefix}[{index}]")
        ]
    if (
        isinstance(data, str)
        and (Path(data).is_absolute() or PureWindowsPath(data).is_absolute())
        and not data.startswith("/path/to/")
    ):
        return [f"{prefix}: {data!r}"]
    return []


def _iter_config_paths(glob_patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in glob_patterns:
        paths.extend(Path().glob(pattern))
    # Keep deterministic order and unique paths.
    return sorted({p for p in paths if p.is_file()})


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate tutorial YAML configs.")
    parser.add_argument(
        "--glob",
        action="append",
        default=None,
        help="Replace the default tutorial globs (repeat to include multiple patterns).",
    )
    args = parser.parse_args()

    config_paths = _iter_config_paths(args.glob or ["tutorials/*.yaml", "tutorials/**/*.yaml"])
    if not config_paths:
        print("No matching config files found.")
        return 1

    errors: list[str] = []
    advisories: list[str] = []
    canonical_count = 0
    skipped = 0
    for config_path in config_paths:
        try:
            raw = _load_yaml(config_path)
        except yaml.YAMLError as exc:
            errors.append(f"{config_path}: invalid YAML ({exc})")
            continue
        for invalid in _invalid_absolute_paths(raw):
            errors.append(f"{config_path}: absolute path must start with /path/to/: {invalid}")
        if isinstance(raw, dict) and WORKFLOW_ROOTS & set(raw):
            skipped += 1
            continue

        canonical_count += 1
        for pattern, message in LEGACY_PATTERNS:
            if _has_path(raw, pattern):
                dotted = ".".join(pattern)
                errors.append(f"{config_path}: legacy key `{dotted}` found. {message}")

        for pattern, message in ADVISORY_PATTERNS:
            if _has_path(raw, pattern):
                dotted = ".".join(pattern)
                advisories.append(f"{config_path}: advisory key `{dotted}`. {message}")

        try:
            cfg = load_config(config_path)
            validate_runtime_coherence(cfg)
            resolved = (
                asdict(cfg)
                if is_dataclass(cfg) and not isinstance(cfg, type)
                else OmegaConf.to_container(cfg, resolve=True)
            )
            for invalid in _invalid_absolute_paths(resolved):
                message = f"{config_path}: absolute path must start with /path/to/: {invalid}"
                if message not in errors:
                    errors.append(message)
        except Exception as exc:  # pragma: no cover - exact exception type may vary.
            errors.append(f"{config_path}: failed to load ({type(exc).__name__}: {exc})")

    if advisories:
        print("Advisory warnings (non-fatal):")
        for adv in advisories:
            print(f"  - {adv}")

    if errors:
        print("Tutorial config validation failed:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"Validated {canonical_count} tutorial configs successfully; skipped {skipped}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
