"""Predict DeepEM affinities as resumable chunks for ABISS and error correction.

Rerun the same command to resume. Use --shard I N to split tiles across GPUs or jobs.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import h5py
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from connectomics.config import load_config  # noqa: E402
from connectomics.config.pipeline.stage_resolver import resolve_default_profiles  # noqa: E402
from connectomics.data.io import read_volume  # noqa: E402
from connectomics.inference.affinity_tiles import predict_affinity_tiles  # noqa: E402
from connectomics.models import build_model  # noqa: E402
from connectomics.training.lightning.callbacks.ema import load_ema_state_dict  # noqa: E402


def load_network(cfg, checkpoint: Path, device: str):
    """Load the EMA weights and compile the model under bf16 autocast."""
    if cfg.inference.checkpoint_weights != "ema":
        raise ValueError("Set inference.checkpoint_weights to ema")
    ema = load_ema_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    if not ema:
        raise ValueError("The checkpoint must include the EMA weights")
    model = build_model(cfg)
    model.load_state_dict(ema, strict=True)
    if hasattr(model.model, "outside_block_checkpointing"):
        model.model.outside_block_checkpointing = False
    model.to(device).eval()
    model.compile()

    def network(x):
        with torch.autocast(device, torch.bfloat16):
            return model(x)

    return network


def open_source(path: Path, dataset: str):
    if path.suffix in {".h5", ".hdf5"}:
        return h5py.File(path, "r")[dataset]
    if path.suffix == ".zarr":
        import zarr

        root = zarr.open(str(path), mode="r")
        return root if isinstance(root, zarr.Array) else root[dataset]
    return read_volume(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, help="Override the test image path in the YAML")
    parser.add_argument("--dataset", default="main", help="HDF5 or Zarr array name")
    parser.add_argument("--output", type=Path, required=True, help="Folder for chunk_z*_y*_x*.h5")
    parser.add_argument("--tile", type=int, nargs=3, default=(1008, 1008, 1008))
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    args = parser.parse_args()
    cfg = resolve_default_profiles(load_config(args.config), mode="test")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    source = open_source(args.image or Path(cfg.data.test.image), args.dataset)
    count = predict_affinity_tiles(
        cfg,
        load_network(cfg, args.checkpoint, device),
        source,
        args.output,
        tile=args.tile,
        shard=tuple(args.shard),
        run_id=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        device=device,
    )
    print(f"Wrote {count} tiles to {args.output}")


if __name__ == "__main__":
    main()
