"""Reproduce SNEMI3D XY E1 inference and ABISS + R6 decoding without labels."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from connectomics.config import load_config  # noqa: E402
from connectomics.config.pipeline.stage_resolver import resolve_default_profiles  # noqa: E402
from connectomics.data.io import read_volume, write_hdf5  # noqa: E402
from connectomics.decoding.snemi import decode_snemi  # noqa: E402
from connectomics.inference.snemi import predict_snemi  # noqa: E402
from connectomics.models import build_model  # noqa: E402
from connectomics.training.lightning.callbacks.ema import load_ema_state_dict  # noqa: E402


def _predict(
    config: Path,
    checkpoint: Path,
    image: Path | None,
    *,
    views: int | None = None,
    tta_activation: str | None = None,
) -> np.ndarray:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

    cfg = resolve_default_profiles(load_config(config), mode="test")
    if cfg.model.mednext.xy_levels != 2 or cfg.inference.checkpoint_weights != "ema":
        raise ValueError("Use the SNEMI XY E1 config with two XY levels and EMA weights")
    if views == 1:
        cfg.inference.test_time_augmentation.enabled = False
    elif views == 16:
        cfg.inference.test_time_augmentation.enabled = True
    if tta_activation is not None:
        cfg.inference.test_time_augmentation.activation_mode = tta_activation
    states = torch.load(checkpoint, weights_only=True, map_location="cpu")
    ema = load_ema_state_dict(states)
    if not ema:
        raise ValueError("The checkpoint must include the EMA weights")
    model = build_model(cfg)
    model.load_state_dict(ema, strict=True)
    model.model.outside_block_checkpointing = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.inference.window.sw_device = device
    model.to(device).eval()
    active_views = 16 if cfg.inference.test_time_augmentation.enabled else 1
    active_act = cfg.inference.test_time_augmentation.activation_mode
    print(
        f"Loaded EMA step {states.get('global_step')} on {device} "
        f"(views={active_views}, activation_mode={active_act})",
        flush=True,
    )
    volume = read_volume(str(image or cfg.data.test.image))
    return predict_snemi(cfg, model, volume)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Published SNEMI XY E1 checkpoint")
    source.add_argument("--affinities", type=Path, help="Reuse a saved affinities.h5 for decoding")
    parser.add_argument("--config", type=Path, help="SNEMI XY E1 YAML for prediction")
    parser.add_argument("--image", type=Path, help="Override the test image path in the YAML")
    parser.add_argument(
        "--views",
        type=int,
        choices=(1, 16),
        default=None,
        help="Override TTA view count (1 disables TTA; 16 uses the YAML 16-view ensemble)",
    )
    parser.add_argument(
        "--tta-activation",
        choices=("before_tta", "after_tta", "none"),
        default=None,
        help="Override when channel activations run relative to TTA (default: config value)",
    )
    parser.add_argument(
        "--abiss-build", required=True, type=Path, help="Folder with ws, acme and agg"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.checkpoint and not args.config:
        parser.error("--checkpoint requires --config")
    if args.affinities and (args.config or args.image or args.views or args.tta_activation):
        parser.error("Pass prediction options only with --checkpoint")
    for binary in ("ws", "acme", "agg"):
        path = args.abiss_build / binary
        if not path.is_file() or not os.access(path, os.X_OK):
            parser.error(f"Missing ABISS executable {path}")

    args.output_dir.mkdir(exist_ok=True, parents=True)
    output = args.output_dir / "test-input.h5"
    saved = args.output_dir / "affinities.h5"
    if output.exists() or (args.checkpoint and saved.exists()):
        parser.error("Output already exists. Use a fresh directory or resume with --affinities.")
    if args.checkpoint:
        affinities = _predict(
            args.config,
            args.checkpoint,
            args.image,
            views=args.views,
            tta_activation=args.tta_activation,
        )
        write_hdf5(str(saved), affinities, compression_level=1)
        print(f"Saved {saved} {affinities.shape}", flush=True)
    else:
        affinities = read_volume(str(args.affinities), dataset="main")
    labels = decode_snemi(affinities, args.abiss_build, scratch=args.output_dir)
    write_hdf5(str(output), labels, compression_level=1)
    ids = np.unique(labels)
    print(f"Saved {output} with {np.count_nonzero(ids)} nonzero segments after R6")


if __name__ == "__main__":
    main()
