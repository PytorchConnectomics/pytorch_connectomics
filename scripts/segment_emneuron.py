"""Segment neurons in EM volumes with the EMNeuron model, ABISS and PyTC agglomeration."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from connectomics.config import load_config  # noqa: E402
from connectomics.config.pipeline.stage_resolver import resolve_default_profiles  # noqa: E402
from connectomics.data.augmentation.build import build_test_transforms  # noqa: E402
from connectomics.data.io import read_volume, write_hdf5  # noqa: E402
from connectomics.decoding.pipeline import apply_decode_mode  # noqa: E402
from connectomics.inference.tta import TTAPredictor  # noqa: E402
from connectomics.inference.window import build_sliding_inferer  # noqa: E402
from connectomics.models import build_model  # noqa: E402
from connectomics.training.lightning.callbacks.ema import load_ema_state_dict  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "tutorials/neuron_segneuron/neuron_segneuron.yaml"


def load_model(cfg, checkpoint: Path, device: str) -> torch.nn.Module:
    ema = load_ema_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    if not ema:
        raise ValueError("The checkpoint must include the EMA weights")
    if device == "cpu":
        cfg.model.mednext_depthwise_impl = "native"  # the shift-sum kernels need torch.compile
    model = build_model(cfg)
    model.load_state_dict(ema, strict=True)
    model.to(device).eval()
    if device == "cuda":
        model.compile()
    return model


def predict(cfg, model: torch.nn.Module, volume: np.ndarray, device: str) -> np.ndarray:
    """Return X, Y, Z affinities on the grid of a uint8 ZYX volume."""
    if volume.ndim != 3 or volume.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 ZYX volume, got {volume.dtype} {volume.shape}")
    x: Any = volume[None].astype(np.float32)
    x = build_test_transforms(cfg, keys=["image"])({"image": x})["image"]
    x = torch.as_tensor(np.asarray(x))[None].to(device)
    predictor = TTAPredictor(cfg, build_sliding_inferer(cfg), model)
    with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        y = predictor.predict(x)[0].float().cpu().numpy()
    # Volumes thinner than one window come back padded.
    crop = [slice((p - s) // 2, (p - s) // 2 + s) for p, s in zip(y.shape[1:], volume.shape)]
    y = y[(slice(None), *crop)]
    if y.shape != (3, *volume.shape):
        raise RuntimeError(f"Expected affinities on {volume.shape}, got {y.shape}")
    return y.astype(np.float16)


def decode(cfg, affinities: np.ndarray) -> np.ndarray:
    """Run the YAML's decoding steps and return ZYX labels."""
    return np.asarray(apply_decode_mode(cfg, affinities, verbose=False)).squeeze()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="uint8 ZYX volumes, or affinities")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Released or fine-tuned checkpoint")
    source.add_argument(
        "--from-affinities", action="store_true", help="Inputs are saved <name>_aff.h5 files"
    )
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--abiss-home", required=True, type=Path, help="ABISS with build/ws")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not os.access(args.abiss_home / "build/ws", os.X_OK):
        parser.error(f"Missing ABISS executable {args.abiss_home / 'build/ws'}")
    os.environ["PYTC_ABISS_HOME"] = str(args.abiss_home.resolve())
    names = [p.stem.removesuffix("_img").removesuffix("_aff") for p in args.inputs]
    if len(set(names)) != len(names):
        parser.error("Input names must be unique")
    suffixes = ("seg",) if args.from_affinities else ("aff", "seg")
    for name in names:
        for suffix in suffixes:
            if (args.output_dir / f"{name}_{suffix}.h5").exists():
                parser.error(f"{name}_{suffix}.h5 already exists. Use a fresh output directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cfg = resolve_default_profiles(load_config(args.config), mode="test")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.inference.window.sw_device = device
    if not args.from_affinities:
        model = load_model(cfg, args.checkpoint, device)
    for name, path in zip(names, args.inputs):
        volume = read_volume(str(path))
        if args.from_affinities:
            affinities = volume
        else:
            affinities = predict(cfg, model, volume, device)
            write_hdf5(str(args.output_dir / f"{name}_aff.h5"), affinities, compression_level=1)
        labels = decode(cfg, affinities)
        write_hdf5(str(args.output_dir / f"{name}_seg.h5"), labels, compression_level=1)
        count = np.count_nonzero(np.unique(labels))
        print(f"{name}: {count} segments, {labels.shape}", flush=True)


if __name__ == "__main__":
    main()
