"""Decode a precomputed affinity layer of the Morgan 2020 marmoset dLGN with ABISS + waterz.

    python decode_aff.py fetch    --aff URL --bbox X0 Y0 Z0 X1 Y1 Z1 --out DIR [--em]
    python decode_aff.py decode   --out DIR [--ws-high 0.99,0.999] [--thresholds 0.3,0.4,0.5,0.6,0.7]
    python decode_aff.py evaluate --out DIR
    python decode_aff.py nerl     --out DIR --skeleton skeleton.pkl
    python decode_aff.py collect  --out TABLE_DIR --runs DIR1 DIR2 ...
    python decode_aff.py publish  --out DIR --seg FILE --layer gs://BUCKET/PATH

`fetch` reads the box from a 3-channel uint8 affinity layer (255 = 1.0) at --resolution (default
8 x 8 x 30 nm; --bbox is in voxels of that resolution, end exclusive, or of --bbox-resolution if
given) and writes DIR/aff.h5: float16, (3, Z, Y, X), channels in ABISS order x, y, z. The layer's
channel order is --channel-order (default zyx). Each value must belong to the edge between a voxel
and its -1 neighbour, stored at the voxel ("destination" storage, ABISS's convention); a model
that stores it at the other end needs a one-voxel shift that this script does not do. --em also
cuts the BossDB EM of the box to DIR/em.h5.

`decode` runs, for each watershed high threshold H:
  1. ABISS watershed fragments (`connectomics.decoding.abiss_runner`): high H, low 0.001,
     size 1000 merged at mean affinity 0.05, dust 0 -> frag_h{H}.h5;
  2. waterz mean-affinity agglomeration of those fragments, edges re-scored after every merge,
     stopped at each t in --thresholds on 1 - mean affinity (higher t merges more);
  3. crumb clean-up: segments under --crumb voxels join their strongest neighbour (mean boundary
     affinity > 0.05), what is left under --crumb goes to 0 -> seg_h{H}_t{t}.h5 (uint32).
The low threshold stays tiny: waterz's region graph skips label 0, so voxels the watershed leaves
at 0 would stay unlabelled.

`evaluate` scores every DIR/seg_*.h5 with PyTC's no-ground-truth morphology analysis
(`connectomics.metrics.unsupervised.morphology.analyze_morphology`, defaults; voxel size from
fetch) and writes DIR/eval/<seg>_{summary.json,instances.csv}, DIR/sweep.json and DIR/sweep.md.
Merge proxy: segments flagged suspicious_geometry (more than one significant component, or a
multistrand profile) and their total volume; lower is better. Split proxy: length-weighted
continuity per radius bin; higher is better. Rows on the Pareto front of (suspicious volume, mean
continuity) are marked; the script does not pick one. Look at the front in neuroglancer and choose.

`nerl` scores every DIR/seg_*.h5 against sparse skeletons of the same box (networkx skeleton.pkl,
node `id`, `index_position` xyz voxels relative to the box start, optional `cell`; edge
`edge_length` nm), with PyTC's nERL (`connectomics.metrics.nerl`, needs `em_erl`) plus plain counts:
a split is a skeleton edge whose two ends lie in two different segments (ends on label 0 are
reported as nodes_on_0, not counted), a merge is a segment holding one more traced cell (>= --min-nodes
nodes of each). Sparse skeletons only see merges between two traced cells.
Writes DIR/nerl.json. `collect` sums splits, merges and skeleton length over several DIRs per
setting and ranks the settings by (splits + merges) per mm -> TABLE_DIR/collect.md.

`publish` writes one segmentation as a precomputed layer at the box's position
(`scripts/h5_to_precomputed_cloud.py`; needs write access to the bucket).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

EM = "precomputed://https://bossdb-open-data.s3.amazonaws.com/morgan2020/lgn/em"
REPO = os.environ.get(
    "PYTC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)  # the PyTC checkout


def h5_read(path, key=None):
    import h5py

    with h5py.File(path, "r") as f:
        return f["main"][key if key is not None else ()]


def h5_write(path, data, gzip=False):
    import h5py

    chunks = tuple(min(c, n) for c, n in zip((1, 16, 256, 256)[-data.ndim :], data.shape))
    with h5py.File(path, "w") as f:
        f.create_dataset("main", data=data, chunks=chunks, compression="gzip" if gzip else None)


def load_box(out):
    with open(os.path.join(out, "box.json")) as f:
        return json.load(f)


# --------------------------------------------------------------------------------------- fetch
def fetch(a):
    res = [float(r) for r in a.resolution]
    bbox = np.array(a.bbox, dtype=np.int64).reshape(2, 3)
    if a.bbox_resolution:
        scale = np.array(a.bbox_resolution, dtype=float) / np.array(res)
        bbox = np.stack([np.floor(bbox[0] * scale), np.ceil(bbox[1] * scale)]).astype(np.int64)
    (x0, y0, z0), (x1, y1, z1) = bbox.tolist()
    if a.aff.endswith(".h5"):  # your own prediction of exactly this box: (3, Z, Y, X)
        raw = h5_read(a.aff)
        assert raw.shape == (3, z1 - z0, y1 - y0, x1 - x0), (raw.shape, bbox.tolist())
        if raw.dtype != np.uint8:  # float in [0, 1]
            raw = np.clip(np.rint(raw.astype(np.float32) * 255), 0, 255).astype(np.uint8)
    else:
        from cloudvolume import CloudVolume

        cv = CloudVolume(a.aff, mip=res, use_https=True, fill_missing=False, progress=True)
        assert cv.num_channels == 3 and cv.dtype == np.uint8, (cv.num_channels, cv.dtype)
        lo, hi = np.array(cv.voxel_offset), np.array(cv.voxel_offset) + np.array(cv.volume_size)
        assert (bbox[0] >= lo).all() and (bbox[1] <= hi).all(), (
            f"bbox {bbox.tolist()} outside {lo}-{hi}"
        )
        raw = np.asarray(cv[x0:x1, y0:y1, z0:z1]).transpose(3, 2, 1, 0)  # C Z Y X, layer order
    order = [a.channel_order.index(c) for c in "xyz"]  # -> ABISS order x, y, z
    aff = raw[order].astype(np.float16) / np.float16(255)
    os.makedirs(a.out, exist_ok=True)
    h5_write(os.path.join(a.out, "aff.h5"), aff)
    info = {
        "aff": a.aff,
        "channel_order": a.channel_order,
        "resolution_xyz_nm": res,
        "bbox_xyz": [[x0, y0, z0], [x1, y1, z1]],
        "shape_zyx": list(aff.shape[1:]),
        "mean_xyz": [round(float(raw[i].mean()) / 255, 4) for i in order],
    }
    if a.em:
        from cloudvolume import CloudVolume

        em = CloudVolume(EM, mip=res, use_https=True, fill_missing=True, progress=True)
        h5_write(
            os.path.join(a.out, "em.h5"),
            np.asarray(em[x0:x1, y0:y1, z0:z1])[..., 0].transpose(2, 1, 0),
            gzip=True,
        )
    with open(os.path.join(a.out, "box.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


# -------------------------------------------------------------------------------------- decode
def edge_means(seg, aff, zstep=16):
    """Mean boundary affinity of every adjacent label pair (> 0); aff (x, y, z), destination."""
    keys, sums, cnts = [], [], []
    n_z = seg.shape[0]
    for z0 in range(0, n_z, zstep):
        z1 = min(z0 + zstep, n_z)
        sg = seg[z0 : min(z1 + 1, n_z)].astype(np.int64)
        af = aff[:, z0 : min(z1 + 1, n_z)]
        n = z1 - z0
        for p, q, w in (
            (sg[:n, :, :-1], sg[:n, :, 1:], af[0, :n, :, 1:]),  # x edges of this chunk's sections
            (sg[:n, :-1], sg[:n, 1:], af[1, :n, 1:]),  # y edges
            (sg[:-1], sg[1:], af[2, 1:]),  # z edges, up to the first section of the next chunk
        ):
            m = (p != q) & (p > 0) & (q > 0)
            if not m.any():
                continue
            key = (np.minimum(p[m], q[m]) << 24) | np.maximum(p[m], q[m])
            u, inv = np.unique(key, return_inverse=True)
            keys.append(u)
            sums.append(np.bincount(inv, w[m].astype(np.float32)))
            cnts.append(np.bincount(inv))
    u, inv = np.unique(np.concatenate(keys), return_inverse=True)
    s = np.bincount(inv, np.concatenate(sums))
    c = np.bincount(inv, np.concatenate(cnts))
    return u >> 24, u & ((1 << 24) - 1), s / c


def remove_crumbs(seg, aff, crumb, thold=0.05):
    """Join segments under `crumb` voxels to their strongest neighbour; leftovers -> 0."""
    seg = np.unique(seg, return_inverse=True)[1].reshape(seg.shape)  # compact ids
    if seg.max() >= 1 << 24:
        raise ValueError("more than 2^24 segments; decode a smaller box")
    size = np.bincount(seg.ravel()).astype(np.int64)
    size[0] = 0
    lo, hi, mean = edge_means(seg, aff)
    keep = (mean > thold) & ((size[lo] < crumb) | (size[hi] < crumb))
    order = np.argsort(-mean[keep], kind="stable")
    parent = list(range(len(size)))
    sz = size.tolist()

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    for u, v in zip(lo[keep][order].tolist(), hi[keep][order].tolist()):
        ru, rv = find(u), find(v)
        if ru == rv or (sz[ru] >= crumb and sz[rv] >= crumb):
            continue
        if sz[ru] < sz[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        sz[ru] += sz[rv]
    lut = np.array([find(i) for i in range(len(size))], dtype=np.int64)
    lut[np.asarray(sz)[lut] < crumb] = 0
    lut[0] = 0
    out = lut[seg]
    return (np.unique(out, return_inverse=True)[1].reshape(out.shape)).astype(np.uint32)


def decode(a):
    import waterz

    aff_path = os.path.join(a.out, "aff.h5")
    aff = h5_read(aff_path)
    affs_zyx = np.ascontiguousarray(aff[::-1].astype(np.float32))  # waterz wants z, y, x
    ths = [float(t) for t in a.thresholds.split(",")]
    log = []
    for h in a.ws_high.split(","):
        t0 = time.time()
        frag_path = os.path.join(a.out, f"frag_h{h}.h5")
        cmd = [
            sys.executable,
            "-m",
            "connectomics.decoding.abiss_runner",
            "--input",
            aff_path,
            "--output",
            frag_path,
            "--ws-high-threshold",
            h,
            "--ws-low-threshold",
            "0.001",
            "--ws-size-threshold",
            "1000",
            "--ws-dust-threshold",
            "0",
            "--ws-merge-function",
            "mean",
            "--ws-merge-threshold",
            "0.05",
        ]
        if a.abiss_home:
            cmd += ["--abiss-home", a.abiss_home]
        subprocess.run(cmd, check=True, cwd=REPO)
        frag = h5_read(frag_path).astype(np.uint64)
        zero = frag == 0
        print(f"ws high {h}: {len(np.unique(frag)) - 1} fragments", flush=True)
        for t, seg in zip(
            ths,
            waterz.agglomerate(
                affs_zyx,
                ths,
                fragments=frag.copy(),
                scoring_function="OneMinus<MeanAffinity<RegionGraphType, ScoreValue>>",
            ),
        ):
            seg = np.array(seg, copy=True)
            seg[zero] = 0
            out = remove_crumbs(seg, aff, a.crumb)
            name = f"seg_h{h}_t{t}.h5"
            h5_write(os.path.join(a.out, name), out, gzip=True)
            r = {
                "file": name,
                "ws_high": float(h),
                "threshold": t,
                "segments": int(out.max()),
                "unlabelled_frac": round(float((out == 0).mean()), 4),
                "seconds": round(time.time() - t0, 1),
            }
            log.append(r)
            print(json.dumps(r), flush=True)
    with open(os.path.join(a.out, "decode.json"), "w") as f:
        json.dump({"crumb": a.crumb, "runs": log}, f, indent=1)


# ------------------------------------------------------------------------------------ evaluate
def evaluate(a):
    sys.path.insert(0, REPO)
    from connectomics.evaluation.morphology import write_morphology_artifacts
    from connectomics.metrics.unsupervised.morphology import MorphologyConfig, analyze_morphology

    box = load_box(a.out)
    rx, ry, rz = box["resolution_xyz_nm"]
    cfg = MorphologyConfig(voxel_size_um=(rz / 1000, ry / 1000, rx / 1000))  # z, y, x
    ed = os.path.join(a.out, "eval")
    os.makedirs(ed, exist_ok=True)
    rows = {}
    for p in sorted(glob.glob(os.path.join(a.out, "seg_*.h5"))):
        stem = os.path.basename(p)[:-3]
        csv_path = os.path.join(ed, f"{stem}_instances.csv")
        if a.force or not os.path.exists(csv_path):
            an = analyze_morphology(h5_read(p), cfg)
            write_morphology_artifacts(an, ed, stem=stem)
        with open(os.path.join(ed, f"{stem}_summary.json")) as f:
            s = json.load(f)["summary"]
        with open(csv_path) as f:
            inst = list(csv.DictReader(f))
        v = np.array([float(x["volume_um3"]) for x in inst])
        sus = np.array([x["suspicious_geometry"] == "True" for x in inst])
        cont = [b["length_weighted_continuity"] for b in s["radius_bins"]]
        rows[stem] = {
            "segments": len(inst),
            "n_ge_1um3": int((v >= 1).sum()),
            "largest_um3": round(float(v.max()), 2) if len(v) else 0.0,
            "suspicious_count": int(sus.sum()),
            "suspicious_volume_um3": round(float(v[sus].sum()), 2),
            "good_axon": s["class_counts"].get("good_axon_candidate", 0),
            "broken_axon": s["class_counts"].get("broken_axon_candidate", 0),
            "continuity": [None if c is None else round(c, 3) for c in cont],
            "mean_continuity": round(float(np.mean([c for c in cont if c is not None])), 4),
            "radius_bins_um": [[b["lower_um"], b["upper_um"]] for b in s["radius_bins"]],
        }
        print(
            stem,
            json.dumps(
                {
                    k: rows[stem][k]
                    for k in (
                        "segments",
                        "suspicious_count",
                        "suspicious_volume_um3",
                        "mean_continuity",
                    )
                }
            ),
            flush=True,
        )
    for k, r in rows.items():  # Pareto: no other row has <= suspicious volume and >= continuity
        r["pareto"] = not any(
            o["suspicious_volume_um3"] <= r["suspicious_volume_um3"]
            and o["mean_continuity"] >= r["mean_continuity"]
            and (o["suspicious_volume_um3"], o["mean_continuity"])
            != (r["suspicious_volume_um3"], r["mean_continuity"])
            for j, o in rows.items()
            if j != k
        )
    with open(os.path.join(a.out, "sweep.json"), "w") as f:
        json.dump(rows, f, indent=1)
    bins = next(iter(rows.values()))["radius_bins_um"] if rows else []
    hdr = " / ".join(f"{lo}-{hi}" if hi is not None else f">={lo}" for lo, hi in bins)
    md = [
        "| seg | front | segments | >= 1 um3 | largest um3 | suspicious n | suspicious um3 "
        f"| good / broken axon | continuity, radius um {hdr} |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, r in rows.items():
        c = " / ".join("-" if x is None else f"{x:.3f}" for x in r["continuity"])
        md.append(
            f"| {k} | {'*' if r['pareto'] else ''} | {r['segments']} | {r['n_ge_1um3']} "
            f"| {r['largest_um3']} | {r['suspicious_count']} | {r['suspicious_volume_um3']} "
            f"| {r['good_axon']} / {r['broken_axon']} | {c} |"
        )
    with open(os.path.join(a.out, "sweep.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


# ---------------------------------------------------------------------------------------- nerl
def nerl(a):
    """Score every seg_*.h5 against a sparse skeleton.pkl of the same box (nERL + split/merge counts)."""
    import pickle

    sys.path.insert(0, REPO)
    from connectomics.metrics.nerl import compute_nerl_score_details

    box = load_box(a.out)
    res = box["resolution_xyz_nm"]
    with open(a.skeleton, "rb") as f:
        G = pickle.load(f)
    nodes = list(G.nodes)
    pos = np.array(
        [G.nodes[n]["index_position"] for n in nodes], dtype=np.int64
    )  # x, y, z in the box
    cell = np.array([G.nodes[n].get("cell", G.nodes[n]["id"]) for n in nodes])
    shape_xyz = np.array(box["shape_zyx"][::-1])
    assert (pos >= 0).all() and (pos < shape_xyz).all(), "skeleton is not in this box's coordinates"
    ix = {n: i for i, n in enumerate(nodes)}
    eu, ev = np.array([(ix[u], ix[v]) for u, v in G.edges], dtype=np.int64).reshape(-1, 2).T
    length_mm = sum(d["edge_length"] for _, _, d in G.edges(data=True)) / 1e6
    rows = {}
    for p in sorted(glob.glob(os.path.join(a.out, "seg_*.h5"))):
        stem = os.path.basename(p)[:-3]
        seg_xyz = np.ascontiguousarray(h5_read(p).transpose(2, 1, 0))  # skeleton positions are xyz
        r = compute_nerl_score_details(
            seg_xyz, a.skeleton, resolution=res, merge_threshold=a.merge_threshold
        )
        lab = seg_xyz[pos[:, 0], pos[:, 1], pos[:, 2]]
        lu, lv = lab[eu], lab[ev]  # split: a skeleton edge whose two ends lie in different segments
        splits = int(((lu > 0) & (lv > 0) & (lu != lv)).sum())
        merges = 0
        for l_ in np.unique(lab[lab > 0]):  # merge: a segment holding >= 2 different traced cells
            cs, n = np.unique(cell[lab == l_], return_counts=True)
            merges += max(0, int((n >= a.min_nodes).sum()) - 1)
        rows[stem] = {
            "nerl": round(r.nerl, 4),
            "pred_erl_um": round(r.pred_erl / 1e3, 2),
            "gt_erl_um": round(r.gt_erl / 1e3, 2),
            "voi_split": round(r.voi_split, 4),
            "voi_merge": round(r.voi_merge, 4),
            "splits": splits,
            "merges": merges,
            "skeleton_mm": round(length_mm, 4),
            "nodes_on_0": round(float((lab == 0).mean()), 4),
        }
        print(stem, json.dumps(rows[stem]), flush=True)
    with open(os.path.join(a.out, "nerl.json"), "w") as f:
        json.dump({"skeleton": os.path.abspath(a.skeleton), "rows": rows}, f, indent=1)


def collect(a):
    """Sum split / merge counts and skeleton length over several boxes, per setting (seg file name)."""
    tot = {}
    for d in a.runs:
        with open(os.path.join(d, "nerl.json")) as f:
            for k, r in json.load(f)["rows"].items():
                t = tot.setdefault(k, {"boxes": 0, "splits": 0, "merges": 0, "mm": 0.0, "nerl": []})
                t["boxes"] += 1
                t["splits"] += r["splits"]
                t["merges"] += r["merges"]
                t["mm"] += r["skeleton_mm"]
                t["nerl"].append(r["nerl"])
    md = [
        "| seg | boxes | skeleton mm | splits / mm | merges / mm | (splits + merges) / mm | mean nERL |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, t in sorted(
        tot.items(), key=lambda kv: (kv[1]["splits"] + kv[1]["merges"]) / kv[1]["mm"]
    ):
        md.append(
            f"| {k} | {t['boxes']} | {t['mm']:.3f} | {t['splits'] / t['mm']:.1f} "
            f"| {t['merges'] / t['mm']:.1f} | {(t['splits'] + t['merges']) / t['mm']:.1f} "
            f"| {np.mean(t['nerl']):.3f} |"
        )
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "collect.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


# ------------------------------------------------------------------------------------- publish
def publish(a):
    box = load_box(a.out)
    (x0, y0, z0), _ = box["bbox_xyz"]
    rx, ry, rz = box["resolution_xyz_nm"]
    cmd = [
        sys.executable,
        os.path.join(REPO, "scripts", "h5_to_precomputed_cloud.py"),
        os.path.join(a.out, a.seg),
        a.layer,
        "--dataset",
        "main",
        "--src-axes",
        "zyx",
        "--out-dtype",
        "uint32",
        "--layer-type",
        "segmentation",
        "--resolution",
        str(rz),
        str(ry),
        str(rx),
        "--offset",
        str(z0),
        str(y0),
        str(x0),
        "--chunk-size",
        "64",
        "128",
        "128",
        "--write-z",
        "64",
    ]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("fetch")
    p.add_argument(
        "--aff",
        required=True,
        help="precomputed affinity layer URL, or an .h5 (3, Z, Y, X) of the box",
    )
    p.add_argument(
        "--bbox", type=int, nargs=6, required=True, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1")
    )
    p.add_argument("--resolution", type=float, nargs=3, default=[8, 8, 30], help="xyz nm to read")
    p.add_argument("--bbox-resolution", type=float, nargs=3, default=None, help="xyz nm of --bbox")
    p.add_argument("--channel-order", default="zyx", help="axis of the layer's channels 0, 1, 2")
    p.add_argument("--em", action="store_true", help="also cut the BossDB EM to em.h5")
    p = sp.add_parser("decode")
    p.add_argument("--ws-high", default="0.99,0.999", help="ABISS watershed high thresholds")
    p.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7", help="on 1 - mean affinity")
    p.add_argument("--crumb", type=int, default=1000, help="minimum segment size, voxels")
    p.add_argument("--abiss-home", default=os.environ.get("ABISS_HOME"), help="ABISS checkout")
    p = sp.add_parser("evaluate")
    p.add_argument("--force", action="store_true", help="re-run segmentations already scored")
    p = sp.add_parser("nerl")
    p.add_argument(
        "--skeleton", required=True, help="skeleton.pkl, positions xyz relative to the box"
    )
    p.add_argument("--merge-threshold", type=int, default=50, help="em_erl merge threshold, nodes")
    p.add_argument(
        "--min-nodes", type=int, default=2, help="nodes of a cell a segment needs to count a merge"
    )
    p = sp.add_parser("collect")
    p.add_argument("--runs", nargs="+", required=True, help="working directories scored by nerl")
    p = sp.add_parser("publish")
    p.add_argument("--seg", required=True, help="e.g. seg_h0.99_t0.3.h5")
    p.add_argument("--layer", required=True, help="gs://... or file://...")
    for p in sp.choices.values():
        p.add_argument("--out", required=True, help="working directory")
    a = ap.parse_args()
    {
        "fetch": fetch,
        "decode": decode,
        "evaluate": evaluate,
        "nerl": nerl,
        "collect": collect,
        "publish": publish,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
