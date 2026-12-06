#!/usr/bin/env python3
"""Score the reviewed dLGN tuning skeletons on the five shared decode thresholds."""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
from statistics import mean

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from connectomics.metrics.nerl import networkx_skeleton_to_erl_graph  # noqa: E402

CROPS = tuple(f"t{i:02d}" for i in range(1, 9))
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
BACKGROUND_LIMIT = 0.01


def cell_nerl(graph, cells, labels, merge_threshold):
    from em_erl import compute_erl_score

    labels = np.asarray(labels, dtype=np.uint64)
    cells = np.asarray(cells, dtype=np.uint64)
    pairs, samples = np.unique(np.column_stack((labels, cells)), axis=0, return_counts=True)
    eligible = (pairs[:, 0] > 0) & (samples >= merge_threshold)
    segments, cell_counts = np.unique(pairs[eligible, 0], return_counts=True)
    scored = labels.copy()
    scored[np.isin(labels, segments[cell_counts > 1])] = 0
    # em_erl still computes run lengths within each connected reference piece.
    result = compute_erl_score(graph, scored, None, merge_threshold=len(labels) + 1)
    result.compute_erl()
    return float(result.erl[0] / result.erl[1])


def load_crop(reference, decodes, crop, expected_hash):
    data = (reference / crop / "skeleton.pkl").read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"{crop} skeleton does not match coverage.json")
    graph = pickle.loads(data)
    box = json.loads((decodes / crop / "box.json").read_text())
    resolution = graph.graph["resolution_xyz_nm"]
    if box["resolution_xyz_nm"] != resolution or box["bbox_xyz"][0] != graph.graph["origin_xyz"]:
        raise ValueError(f"{crop} skeleton and decode grids differ")

    cells = [attrs["cell"] for _, attrs in graph.nodes(data=True)]
    ref = networkx_skeleton_to_erl_graph(graph, resolution=resolution)
    xyz = ref.node_coords_zyx.astype(int)
    shape = box["shape_zyx"]
    if np.any(xyz < 0) or np.any(xyz >= np.array(shape[::-1])):
        raise ValueError(f"{crop} skeleton falls outside its decode")
    return ref, cells, xyz, shape


def score(reference, decodes, merge_threshold):
    if merge_threshold < 1:
        raise ValueError("The merge threshold must be positive")
    coverage = json.loads((reference / "coverage.json").read_text())
    inputs = {
        crop: load_crop(reference, decodes, crop, coverage[crop]["skeleton_sha256"])
        for crop in CROPS
    }
    sweep = []
    for threshold in THRESHOLDS:
        rows = {}
        for crop, (ref, cells, xyz, shape) in inputs.items():
            with h5py.File(decodes / crop / f"seg_h0.999_t{threshold}.h5") as handle:
                volume = handle["main"][:]
            if volume.shape != tuple(shape):
                raise ValueError(f"{crop} prediction shape differs from box.json")
            labels = volume[tuple(xyz[:, ::-1].T)]
            rows[crop] = {
                "nerl": cell_nerl(ref, cells, labels, merge_threshold),
                "background": float(np.mean(labels == 0)),
            }
        sweep.append(
            {
                "threshold": threshold,
                "mean_nerl": mean(row["nerl"] for row in rows.values()),
                "max_background": max(row["background"] for row in rows.values()),
                "crops": rows,
            }
        )

    def rank(row):
        return row["mean_nerl"], -row["threshold"]

    return {
        "merge_threshold": merge_threshold,
        "max_background_per_crop": BACKGROUND_LIMIT,
        "sweep": sweep,
        "best_raw": max(sweep, key=rank),
        "best_eligible": max(
            (row for row in sweep if row["max_background"] <= BACKGROUND_LIMIT),
            key=rank,
            default=None,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gt", type=Path, required=True, help="Reviewed GT folder with coverage.json"
    )
    parser.add_argument(
        "--decodes", type=Path, required=True, help="Model directory, with t01 through t08"
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON")
    parser.add_argument(
        "--merge-threshold", type=int, default=3, help="Required sampled vertices per cell"
    )
    args = parser.parse_args()
    result = score(args.gt, args.decodes, args.merge_threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("t     mean nERL  max background  eligible")
    for row in result["sweep"]:
        eligible = row["max_background"] <= BACKGROUND_LIMIT
        print(
            f"{row['threshold']:.1f}   {row['mean_nerl']:.5f}    {row['max_background']:.2%}           {eligible}"
        )


if __name__ == "__main__":
    main()
