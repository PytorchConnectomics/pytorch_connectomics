"""V3 refactor guardrails.

These tests document the intended package boundaries as the implementation
stages move code out of legacy ownership.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _module_name_for_path(path: Path) -> str:
    relative = path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_import_from(
    module_name: str, node: ast.ImportFrom, *, is_package: bool = False
) -> str:
    if node.level == 0:
        return node.module or ""

    package_parts = module_name.split(".")
    if not is_package:
        package_parts = package_parts[:-1]
    base_parts = package_parts[: max(0, len(package_parts) - node.level + 1)]
    if node.module:
        base_parts.extend(node.module.split("."))
    return ".".join(base_parts)


def _forbidden_imports(root: Path, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        module_name = _module_name_for_path(path)
        is_package = path.name == "__init__.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            imported_modules: list[str] = []
            if isinstance(node, ast.Import):
                imported_modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported_modules = [_resolve_import_from(module_name, node, is_package=is_package)]

            for imported_module in imported_modules:
                if isinstance(node, (ast.Import, ast.ImportFrom)) and imported_module.startswith(
                    forbidden_prefixes
                ):
                    rel = path.relative_to(REPO_ROOT)
                    violations.append(f"{rel}:{node.lineno}: {imported_module}")
    return violations


def test_resolve_import_from_handles_init_and_leaf_modules():
    leaf_mod = "connectomics.decoding.stage"
    pkg_mod = "connectomics.decoding"

    rel_one = ast.parse("from .foo import bar").body[0]
    rel_two = ast.parse("from ..training import baz").body[0]
    assert isinstance(rel_one, ast.ImportFrom)
    assert isinstance(rel_two, ast.ImportFrom)

    assert _resolve_import_from(leaf_mod, rel_one, is_package=False) == "connectomics.decoding.foo"
    assert _resolve_import_from(leaf_mod, rel_two, is_package=False) == "connectomics.training"
    assert _resolve_import_from(pkg_mod, rel_one, is_package=True) == "connectomics.decoding.foo"
    assert _resolve_import_from(pkg_mod, rel_two, is_package=True) == "connectomics.training"


def test_decoding_static_imports_do_not_reference_training():
    violations = _forbidden_imports(
        REPO_ROOT / "connectomics" / "decoding",
        ("connectomics.training",),
    )
    assert violations == []


def test_package_static_imports_do_not_reference_dev():
    violations = _forbidden_imports(
        REPO_ROOT / "connectomics",
        ("dev",),
    )
    assert violations == []


def test_decoding_static_imports_do_not_reference_evaluation():
    violations = _forbidden_imports(
        REPO_ROOT / "connectomics" / "decoding",
        ("connectomics.evaluation",),
    )
    assert violations == []


def test_inference_static_imports_do_not_reference_decoding():
    violations = _forbidden_imports(
        REPO_ROOT / "connectomics" / "inference",
        ("connectomics.decoding",),
    )
    assert violations == []


def test_config_static_imports_do_not_reference_data_execution():
    violations = _forbidden_imports(
        REPO_ROOT / "connectomics" / "config",
        ("connectomics.data",),
    )
    assert violations == []


def test_config_load_raises_on_unknown_top_level_key(tmp_path):
    from connectomics.config import load_config

    config_yaml = tmp_path / "unknown_key.yaml"
    config_yaml.write_text("unknown_section: {}\n")

    with pytest.raises(ValueError, match="Unknown top-level config key 'unknown_section'"):
        load_config(config_yaml)


def test_save_path_hoisted_to_top_level():
    from connectomics.config import Config
    from connectomics.config.schema.monitor import CheckpointConfig

    cc = CheckpointConfig()
    assert not hasattr(cc, "save_path")
    assert not hasattr(cc, "dirpath")
    assert not hasattr(cc, "use_timestamp")
    assert hasattr(Config(), "save_path")


@pytest.mark.parametrize(
    "legacy_yaml, expected_message",
    [
        (
            "monitor:\n  checkpoint:\n    dirpath: outputs/x/checkpoints\n",
            "monitor.checkpoint.dirpath",
        ),
        (
            "monitor:\n  checkpoint:\n    save_path: outputs/x\n",
            "monitor.checkpoint.save_path",
        ),
        (
            "monitor:\n  checkpoint:\n    use_timestamp: false\n",
            "monitor.checkpoint.use_timestamp",
        ),
    ],
)
def test_load_config_rejects_legacy_checkpoint_keys(tmp_path, legacy_yaml, expected_message):
    from connectomics.config import load_config

    config_yaml = tmp_path / "legacy.yaml"
    config_yaml.write_text(legacy_yaml)

    with pytest.raises(ValueError, match=expected_message):
        load_config(config_yaml)


def test_connectomics_config_public_api_snapshot():
    import connectomics.config as config

    assert set(config.__all__) == {
        "Config",
        "load_config",
        "save_config",
        "validate_config",
        "resolve_default_profiles",
        "as_plain_dict",
        "cfg_get",
        "DefaultConfig",
        "TrainConfig",
        "TestConfig",
        "TuneConfig",
        "SystemConfig",
        "ModelConfig",
        "DataConfig",
        "OptimizationConfig",
        "MonitorConfig",
        "InferenceConfig",
        "DecodingConfig",
        "EvaluationConfig",
    }


def test_connectomics_inference_public_api_snapshot():
    import connectomics.inference as inference

    assert set(inference.__all__) == {
        "InferenceManager",
        "PredictionArtifactMetadata",
        "build_prediction_artifact_metadata",
        "read_prediction_artifact",
        "write_prediction_artifact",
        "write_prediction_artifact_attrs",
        "run_prediction_inference",
        "is_chunked_inference_enabled",
        "is_external_chunk_sharding_enabled",
        "run_chunked_prediction_inference",
        "apply_prediction_transform",
        "apply_storage_dtype_transform",
        "resolve_output_filenames",
        "write_outputs",
        "build_sliding_inferer",
        "resolve_inferer_roi_size",
        "resolve_inferer_overlap",
        "is_2d_inference_mode",
        "TTAPredictor",
    }


def test_data_io_public_api_snapshot():
    import connectomics.data.io as io

    assert set(io.__all__) == {
        "read_hdf5",
        "read_hdf5_affinity_threshold",
        "write_hdf5",
        "read_images",
        "read_volume",
        "save_volume",
        "get_vol_shape",
        "volume_exists",
        "LoadVolumed",
        "rgb_to_seg",
    }


# Packages a CPU-only decode / error-correction / chunk-processing job needs. They must
# import, and register every builtin decoder, without the deep-learning stack installed.
TORCH_FREE_MODULES = (
    "connectomics.chunked",
    "connectomics.config",
    "connectomics.utils",
    "connectomics.utils.provenance",
    "connectomics.utils.union_find",
    "connectomics.data.io",
    "connectomics.data.processing",
    "connectomics.data.processing.segment",
    "connectomics.metrics",
    "connectomics.decoding",
    "connectomics.evaluation",
    "connectomics.decoding.qc",
    "connectomics.decoding.tuning.optuna_tuner",
    "connectomics.error_correction.checkpoint",
    "connectomics.error_correction",
    "connectomics.runtime.abiss_chunk",
    "connectomics.runtime.volume_pipeline",
    "connectomics.playbooks.cube_decode",
)

_TORCH_FREE_PROBE = """
import importlib, sys

BLOCKED = ("torch", "monai", "pytorch_lightning", "lightning", "torchmetrics")


class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"deep-learning import blocked: {name}")


sys.meta_path.insert(0, _Block())
for module in sys.argv[1:]:
    importlib.import_module(module)
from connectomics.decoding.registry import ensure_builtin_decoders_registered, list_decoders

ensure_builtin_decoders_registered()
assert list_decoders()
leaked = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
assert not leaked, leaked
"""


def test_decode_side_packages_import_without_deep_learning_stack():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", _TORCH_FREE_PROBE, *TORCH_FREE_MODULES],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_torch_bound_exports_still_resolve_lazily():
    from connectomics import data, metrics, utils
    from connectomics.data import io, processing

    assert metrics.AdaptedRandError.__module__ == "connectomics.metrics.metrics_seg"
    assert io.LoadVolumed.__module__ == "connectomics.data.io.transforms"
    assert (
        processing.MultiTaskLabelTransformd.__module__
        == "connectomics.data.processing.transforms.targets"
    )
    assert callable(utils.select_output_tensor)
    assert data.augmentation.__name__ == "connectomics.data.augmentation"
    for module in (metrics, io, processing, utils):
        missing = [name for name in module.__all__ if not hasattr(module, name)]
        assert not missing, (module.__name__, missing)


def test_chunk_engine_does_not_import_pipeline_packages():
    """The chunk engine is the bottom layer: volumes in, volumes out, no stage logic."""
    violations = _forbidden_imports(
        REPO_ROOT / "connectomics" / "chunked",
        tuple(
            f"connectomics.{name}"
            for name in (
                "config",
                "training",
                "models",
                "inference",
                "decoding",
                "evaluation",
                "runtime",
                "error_correction",
            )
        ),
    )
    assert violations == []


def test_error_correction_is_a_leaf_package():
    """Error correction consumes segmentations on disk; nothing in the core depends on it."""
    outward = _forbidden_imports(
        REPO_ROOT / "connectomics" / "error_correction",
        tuple(
            f"connectomics.{name}"
            for name in ("training", "models", "inference", "evaluation", "runtime")
        ),
    )
    assert outward == []

    inward: list[str] = []
    for package in (
        "chunked",
        "config",
        "data",
        "decoding",
        "evaluation",
        "inference",
        "metrics",
        "models",
        "training",
        "utils",
    ):
        inward += _forbidden_imports(
            REPO_ROOT / "connectomics" / package, ("connectomics.error_correction",)
        )
    assert inward == []


# Nothing below the runtime layer imports it: the artifact naming contract every stage
# needs lives in utils/output_naming.py.
def test_runtime_layer_is_not_imported_from_below():
    violations: list[str] = []
    for package in (
        "chunked",
        "config",
        "data",
        "decoding",
        "error_correction",
        "evaluation",
        "inference",
        "metrics",
        "models",
        "training",
        "utils",
    ):
        violations += _forbidden_imports(
            REPO_ROOT / "connectomics" / package, ("connectomics.runtime",)
        )
    assert violations == []


# Training fits and validates a model; test-time inference, decoding and evaluation are
# orchestrated by runtime/test_runner.py, which attaches itself to ConnectomicsModule's
# test hooks (attach_test_runner).
def test_training_static_imports_do_not_reference_later_stages():
    violations = _forbidden_imports(
        REPO_ROOT / "connectomics" / "training",
        ("connectomics.inference", "connectomics.decoding", "connectomics.evaluation"),
    )
    assert violations == []


# The whole package graph: package -> packages it may import. `runtime` and `playbooks`
# are the top layer. A new package must be declared here.
_ALLOWED_PACKAGE_IMPORTS = {
    "augment": set(),
    "config": {"utils"},
    "utils": set(),
    "chunked": {"config", "utils", "data"},
    "data": {"config", "utils", "augment"},
    "models": {"config", "utils", "data"},
    "metrics": {"config", "utils", "data", "models"},
    "training": {"config", "utils", "data", "models", "metrics", "augment"},
    "inference": {"config", "utils", "data", "models", "chunked"},
    "decoding": {"config", "utils", "data", "metrics", "chunked"},
    "evaluation": {"config", "utils", "data", "metrics"},
    "error_correction": {"config", "utils", "data", "metrics"},
}
_TOP_LAYER_PACKAGES = {"runtime", "playbooks"}

# Edges that break the graph above. Keep this empty: move the shared helper down to the
# lowest layer its users can import, or the cross-stage driver up to runtime.
_KNOWN_PACKAGE_IMPORT_EXCEPTIONS: set[tuple[str, str]] = set()


def test_package_import_graph_matches_declared_layers():
    package_root = REPO_ROOT / "connectomics"
    packages = {p.name for p in package_root.iterdir() if (p / "__init__.py").exists()}
    assert packages == set(_ALLOWED_PACKAGE_IMPORTS) | _TOP_LAYER_PACKAGES

    violations: set[tuple[str, str]] = set()
    for package, allowed in _ALLOWED_PACKAGE_IMPORTS.items():
        forbidden = tuple(
            f"connectomics.{other}" for other in sorted(packages - allowed - {package})
        )
        for entry in _forbidden_imports(package_root / package, forbidden):
            location, imported = entry.split(": ")
            violations.add((location.split(":")[0], imported.split(".")[1]))
    assert violations == _KNOWN_PACKAGE_IMPORT_EXCEPTIONS
