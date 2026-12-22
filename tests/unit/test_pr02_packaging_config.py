"""Regression tests for PR-02: packaging, pkg:// _base_, profiles, and config->torch decoupling."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_import_connectomics_config_does_not_import_torch():
    """Importing connectomics.config must stay pure (no runtime/torch import)."""
    code = (
        "import sys; "
        "import connectomics; "
        "import connectomics.config; "
        "assert 'torch' not in sys.modules, 'torch imported by connectomics.config'; "
        "assert 'connectomics.runtime' not in sys.modules, "
        "'connectomics.runtime imported by connectomics.config'; "
        "assert isinstance(connectomics.__version__, str) and connectomics.__version__"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_pkg_uri_base_and_nested_relative_bases_resolve_out_of_tree(tmp_path):
    """A YAML outside the repo can inherit pkg://connectomics/config/all_profiles.yaml."""
    from connectomics.config import load_config, resolve_default_profiles

    cfg_file = tmp_path / "out_of_tree.yaml"
    cfg_file.write_text(
        "\n".join(
            [
                "_base_:",
                "  - pkg://connectomics/config/all_profiles.yaml",
                "default:",
                "  model:",
                "    arch:",
                "      profile: mednext_s",
                "  data:",
                "    augmentation:",
                "      profile: aug_light",
                "",
            ]
        ),
        encoding="utf-8",
    )

    cfg = resolve_default_profiles(load_config(cfg_file), mode="train")
    assert cfg.model.arch.type == "mednext"
    assert cfg.model.mednext.size == "S"
    assert cfg.data.augmentation.flip.enabled is True


def test_load_config_accepts_direct_pkg_uri():
    """load_config can load a packaged YAML directly via pkg:// URI."""
    from connectomics.config import load_config

    cfg = load_config("pkg://connectomics/config/minimal_demo.yaml")
    assert cfg.experiment_name == "minimal_demo"
    assert cfg.default.model.arch.type == "mednext_custom"
    assert cfg.default.data.augmentation.backend == "native"


def test_pkg_uri_rejects_traversal_and_missing_resource(tmp_path):
    """Malformed or escaping pkg:// URIs raise explicit errors."""
    from connectomics.config import load_config

    bad_traversal = tmp_path / "escape.yaml"
    bad_traversal.write_text("_base_:\n  - pkg://connectomics/../pyproject.toml\n")
    with pytest.raises(ValueError, match="Invalid pkg:// resource path"):
        load_config(bad_traversal)

    missing = tmp_path / "missing.yaml"
    missing.write_text("_base_:\n  - pkg://connectomics/config/does_not_exist.yaml\n")
    with pytest.raises(FileNotFoundError, match="Base config not found"):
        load_config(missing)


def test_abiss_profile_matches_deployment(tmp_path):
    from connectomics.config import load_config, resolve_default_profiles

    path = tmp_path / "abiss.yaml"
    path.write_text(
        "_base_: [pkg://connectomics/config/all_profiles.yaml]\ndefault:\n  pipeline_profile: abiss\n"
    )
    cfg = resolve_default_profiles(load_config(path), mode="train")
    deploy = resolve_default_profiles(
        load_config(Path(__file__).parents[2] / "deploy/train/affinity.yaml"), mode="train"
    )
    assert cfg.model.arch.type == "mednext"
    assert cfg.model.out_channels == deploy.model.out_channels == 3
    assert cfg.data.label_transform.targets == deploy.data.label_transform.targets
    assert cfg.data.label_transform.erosion == deploy.data.label_transform.erosion == 0


def test_pipeline_profile_aff9_loads_cleanly(tmp_path):
    """pipeline_profiles.aff9 resolves label_affinity_9 without crashing."""
    from connectomics.config import load_config, resolve_default_profiles

    cfg_file = tmp_path / "aff9.yaml"
    cfg_file.write_text(
        "\n".join(
            [
                "_base_:",
                "  - pkg://connectomics/config/all_profiles.yaml",
                "default:",
                "  pipeline_profile: aff9",
                "",
            ]
        ),
        encoding="utf-8",
    )
    cfg = resolve_default_profiles(load_config(cfg_file), mode="train")
    assert cfg.model.out_channels == 9
    assert len(cfg.data.label_transform.targets) == 1
    assert cfg.data.label_transform.targets[0]["name"] == "affinity"


def test_scheduler_config_has_no_dead_profile_field():
    """SchedulerConfig no longer declares the dead, unbacked `profile` selector."""
    from connectomics.config.schema.optimization import SchedulerConfig

    assert not hasattr(SchedulerConfig(), "profile")


def test_torch_safe_globals_discovers_all_schema_dataclasses():
    """Auto-discovery includes newer schema modules such as DualViewMedNeXtConfig."""
    from connectomics.config.schema.model_dual_view_mednext import DualViewMedNeXtConfig
    from connectomics.config.schema.root import Config
    from connectomics.utils.torch_safe_globals import iter_config_dataclasses

    discovered = set(iter_config_dataclasses())
    assert Config in discovered
    assert DualViewMedNeXtConfig in discovered


def test_console_script_entrypoints_resolve_and_run_lightweight(capsys):
    """Entrypoints declared in pyproject.toml exist and handle --help / --list."""
    from connectomics.cli import main as cli_main
    from connectomics.data.download import main as download_main
    from connectomics.runtime.cli import main_demo

    assert callable(cli_main)
    assert callable(main_demo)
    assert download_main(["--list"]) == 0
    captured = capsys.readouterr()
    assert "lucchi" in captured.out

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--help"])
    assert exc_info.value.code == 0

    with pytest.raises(SystemExit) as demo_exc:
        main_demo(["--help"])
    assert demo_exc.value.code == 0


def test_affinity_cc_slab_imports_without_numba(monkeypatch):
    """affinity_cc_slab remains importable when numba is unavailable and raises on call."""
    import numpy as np

    from connectomics.decoding.decoders import affinity_cc_slab

    monkeypatch.setattr(affinity_cc_slab, "_NUMBA_AVAILABLE", False)
    with pytest.raises(ImportError, match="pytorch-connectomics\\[fast\\]"):
        affinity_cc_slab.connected_components_affinity_3d_slab(np.zeros((3, 2, 2, 2), dtype=bool))


def test_setup_py_is_present_and_py_typed_exists():
    """Packaging preserves the setuptools entry point and ships py.typed."""
    assert (REPO_ROOT / "setup.py").is_file()
    assert (REPO_ROOT / "connectomics" / "py.typed").is_file()
    mod = importlib.import_module("connectomics")
    assert hasattr(mod, "__version__")
