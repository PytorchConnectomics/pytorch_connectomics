"""Ensure the standalone Docker contexts stay small and role-specific."""

import ast

import pytest

from scripts.deploy_snapshot import assemble


@pytest.mark.parametrize(
    ("role", "limit", "forbidden"),
    [
        (
            "train",
            2300,
            {"onnxruntime", "monai", "nnunet_mednext", "pytorch_lightning", "omegaconf"},
        ),
        ("infer", 630, {"torch", "pytorch_lightning", "connectomics", "monai"}),
        ("decode", 1150, {"torch", "pytorch_lightning", "onnxruntime", "monai"}),
    ],
)
def test_deployment_context(tmp_path, role, limit, forbidden):
    (tmp_path / ".git").touch()
    assemble(role, tmp_path)
    assert (tmp_path / "README.md").is_file()
    assert (tmp_path / ".dockerignore").read_text().startswith("**\n")
    docker = (tmp_path / "Dockerfile").read_text()
    assert "ENTRYPOINT" in docker
    if role == "train":
        assert (tmp_path / "connectomics/models/architectures/MedNeXt.LICENSE").is_file()
    if role == "decode":
        assert "cuda" not in docker.lower()
    if role == "infer":
        assert "onnxruntime-gpu" in docker and "onnxruntime==" in docker
    lines = 0
    for file in tmp_path.rglob("*.py"):
        code = file.read_text()
        lines += len(code.splitlines())
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.Import):
                assert not {alias.name.split(".")[0] for alias in node.names} & forbidden
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden
    assert 0 < lines <= limit
    with pytest.raises(ValueError, match="empty"):
        assemble(role, tmp_path)
