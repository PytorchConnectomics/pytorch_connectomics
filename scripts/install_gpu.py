"""Install the training and inference dependencies into an existing PyTorch environment.

Run the checked-out scripts directly. This does not install the full PyTC wheel.
Extra arguments are passed to pip, e.g. --dry-run.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEDNEXT_REF = "ddf7398815d9aa39904e732b8d6fa18b160c9df7"

_BASE_EXCLUDED = {
    "monai",
    "opencv-python-headless",
    "scikit-image",
    "scipy",
    "pytc-bench",  # Requires SciPy. Only full evaluation uses the shared metrics.
    "kimimaro",
    "crackle-codec",
    "fastmorph",
    "mahotas",
    "nibabel",
    "matplotlib",
}
PROFILE_EXCLUDED = {
    "gpu": _BASE_EXCLUDED,
    "train": _BASE_EXCLUDED,
    "infer": _BASE_EXCLUDED | {"tensorboard"},
}


def gpu_requirements(*, mednext_from_source: bool = False, profile: str = "gpu") -> list[str]:
    """Use PyTC's normal version constraints without unused postprocessing or logging tools."""
    if profile not in PROFILE_EXCLUDED:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(PROFILE_EXCLUDED)}")
    with (ROOT / "pyproject.toml").open("rb") as stream:
        deps = tomllib.load(stream)["project"]["dependencies"]
    excluded = PROFILE_EXCLUDED[profile]
    requirements = [
        dep for dep in deps if re.split(r"[<>=!~ ]", dep, maxsplit=1)[0] not in excluded
    ]
    requirements.append("tifffile>=2021.11.2")
    if not mednext_from_source:
        requirements.append(f"git+https://github.com/PytorchConnectomics/MedNeXt.git@{MEDNEXT_REF}")
    return requirements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("gpu", "train", "infer"),
        default="gpu",
        help="minimal dependency profile: train/gpu (with tensorboard) or infer (no tensorboard)",
    )
    parser.add_argument(
        "--mednext-from-source", action="store_true", help="use MedNeXt on PYTHONPATH"
    )
    options, pip_args = parser.parse_known_args()
    if options.mednext_from_source and importlib.util.find_spec("nnunet_mednext") is None:
        parser.error("--mednext-from-source requires nnunet_mednext on PYTHONPATH")
    deps = gpu_requirements(
        mednext_from_source=options.mednext_from_source,
        profile=options.profile,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", *pip_args, *deps],
        check=True,
    )
