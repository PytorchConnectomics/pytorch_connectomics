"""Install the training and inference dependencies into an existing PyTorch environment.

Run the checked-out scripts directly. This does not install the full PyTC wheel.
Extra arguments are passed to pip, e.g. --dry-run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING_ANALYSIS_EXTRAS = (
    "scipy",
    "scikit-image",
    "opencv-python-headless",
    "nibabel",
    "matplotlib",
    "kimimaro",
    "crackle-codec",
    "mahotas",
    "fastmorph",
)
PYTC_BENCH_REQ = (
    "pytc-bench @ git+https://github.com/PytorchConnectomics/pytc-bench"
    "@6785119ec38d8ee652c443af9da96ea822eff1aa"
)
TRAINING_FULL_EXTRAS = ("optuna",)
TRAINING_CPP_EXTRAS = ("edt>=2.3.0", "fill-voids>=2.0.0")


def gpu_requirements(*, profile: str = "gpu") -> list[str]:
    """Resolve PyTC dependencies for the GPU train/infer profiles (no MONAI/MedNeXt git)."""
    if profile not in {"gpu", "train", "infer"}:
        raise ValueError(f"Unknown profile {profile!r}")
    with (ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    deps = project["dependencies"]
    requirements = [dep for dep in deps if profile != "infer" or not dep.startswith("tensorboard")]
    requirements.append("tifffile>=2021.11.2")
    if profile != "infer":
        opt = project["optional-dependencies"]
        for name in TRAINING_ANALYSIS_EXTRAS:
            requirements.append(next(dep for dep in opt["analysis"] if dep.startswith(f"{name}>=")))
        for name in TRAINING_FULL_EXTRAS:
            requirements.append(next(dep for dep in opt["full"] if dep.startswith(f"{name}>=")))
        requirements.append(PYTC_BENCH_REQ)
        requirements.extend(TRAINING_CPP_EXTRAS)
    return requirements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("gpu", "train", "infer"),
        default="gpu",
        help="dependency profile: train/gpu (full specialized stack) or infer (raw inference only)",
    )
    options, pip_args = parser.parse_known_args()
    deps = gpu_requirements(profile=options.profile)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", *pip_args, *deps],
        check=True,
    )
