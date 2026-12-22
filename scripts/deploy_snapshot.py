"""Assemble one deployment checkout from the development tree without modifying Git."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "train": [
        "connectomics/__init__.py",
        "connectomics/augment/relabel.py",
        "connectomics/augment/targets.py",
        "connectomics/models/architectures/MedNeXt.LICENSE",
        "connectomics/models/architectures/mednext.py",
        "connectomics/models/losses/per_channel_bce.py",
        "connectomics/models/memory_format.py",
        "tests/unit/test_train_speed_loss.py",
    ],
    "infer": [],
    "decode": [
        "connectomics/decoding/abiss_runner.py",
        "tests/unit/test_abiss_edge_storage.py",
        "tests/unit/test_abiss_seg_dtype.py",
    ],
}


def assemble(role: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if any(p.name != ".git" for p in dest.iterdir()):
        raise ValueError(f"Expected an empty output directory: {dest}")
    for name in ["LICENSE", ".gitignore", *SOURCES[role]]:
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest / name)
    files = ["README.md"]
    if role != "decode":
        files.extend(["Dockerfile", f"{role}.py", f"test_{role}.py"])
    if role == "train":
        files.append("affinity.yaml")
    if role == "infer":
        files.append("volumes.py")
    for name in files:
        shutil.copyfile(ROOT / "deploy" / role / name, dest / name)
    if role == "decode":
        # Use exactly the same pinned ABISS build and runtime as the dev image.
        docker = (ROOT / "docker/Dockerfile").read_text()
        start = docker.index("FROM ubuntu:24.04 AS abiss-build")
        end = docker.index("FROM abiss-build AS abiss-full", start)
        (dest / "Dockerfile").write_text(docker[start:end].rstrip() + "\n")
    (dest / ".dockerignore").write_text(
        "**\n!connectomics/**/*.py\n!train.py\n!affinity.yaml\n!infer.py\n"
        + ("!volumes.py\n" if role == "infer" else "")
        + ("!connectomics/models/architectures/MedNeXt.LICENSE\n" if role == "train" else "")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=SOURCES)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    assemble(args.role, args.dest)
