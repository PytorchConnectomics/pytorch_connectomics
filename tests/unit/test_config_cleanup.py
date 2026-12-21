"""Config cleanup guardrails: one `cfg_get`, and no schema field that nothing reads."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from connectomics.config import cfg_get, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "connectomics"
CFG_GET_FILE = PACKAGE_ROOT / "utils" / "config_access.py"


def _normalized_body(fn: ast.FunctionDef) -> str:
    """Function body with the docstring dropped and argument names made positional."""
    names = {arg.arg: f"_a{i}" for i, arg in enumerate(fn.args.args)}
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    module = ast.Module(body=body, type_ignores=[])
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and node.id in names:
            node.id = names[node.id]
    return ast.dump(module)


def test_cfg_get_handles_mapping_attributes_and_get_only_objects():
    from collections import UserDict
    from types import SimpleNamespace

    class GetOnly:
        def get(self, name, default):
            return {"enabled": False}.get(name, default)

    for obj in (UserDict(enabled=False), SimpleNamespace(enabled=False), GetOnly()):
        assert cfg_get(obj, "enabled", True) is False
        assert cfg_get(obj, "absent", 3) == 3
    assert cfg_get(None, "absent", 3) == 3


def test_no_private_copy_of_cfg_get():
    canonical = next(
        node
        for node in ast.parse(CFG_GET_FILE.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "cfg_get"
    )
    expected = _normalized_body(canonical)

    copies = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if path == CFG_GET_FILE:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and _normalized_body(node) == expected:
                copies.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno} {node.name}")

    assert not copies, "Import connectomics.config.cfg_get instead of: " + ", ".join(copies)


@pytest.mark.parametrize(
    "yaml_text, field_name",
    [
        ("tune:\n  save_cache_suffix: _x.h5\n", "save_cache_suffix"),
        ("data:\n  dataloader:\n    reject_sampling:\n      p: 0.9\n", "reject_sampling"),
        ("data:\n  label_transform:\n    edge_mode:\n      mode: all\n", "edge_mode"),
        (
            "data:\n  label_transform:\n    skeleton_distance:\n      enabled: true\n",
            "skeleton_distance",
        ),
        ("data:\n  label_transform:\n    boundary_thickness: 2\n", "boundary_thickness"),
        (
            "monitor:\n  logging:\n    scalar:\n      loss: [train_loss_total_epoch]\n",
            "scalar",
        ),
        (
            "monitor:\n  logging:\n    prediction_saving:\n      enabled: true\n",
            "prediction_saving",
        ),
    ],
)
def test_removed_dead_schema_fields_raise(tmp_path, yaml_text, field_name):
    """These fields had no reader: setting them did nothing, so they now fail at load."""
    config_yaml = tmp_path / "dead_field.yaml"
    config_yaml.write_text(yaml_text)

    with pytest.raises(Exception, match=field_name):
        load_config(config_yaml)


def test_artifact_metadata_reads_prediction_transform_from_plain_dict():
    """A plain-dict cfg must not record an enabled prediction transform as disabled."""
    from connectomics.inference.artifact import build_prediction_artifact_metadata

    cfg = {
        "inference": {
            "prediction_transform": {
                "enabled": True,
                "intensity_scale": 255.0,
                "intensity_dtype": "uint8",
            }
        }
    }

    metadata = build_prediction_artifact_metadata(cfg)

    assert metadata.intensity_scale == 255.0
    assert metadata.intensity_dtype == "uint8"
