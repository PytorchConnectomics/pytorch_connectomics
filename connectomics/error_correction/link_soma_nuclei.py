"""Link labeled somata to whole nucleus instances enclosed on a ZYX voxel grid.

Run this file directly with --help. With only a neuron segmentation, each
nonzero label wholly inside a closed soma cavity is a nucleus candidate.
With a registered nucleus label volume, nuclei may occupy either soma tissue
or a cavity. Each nucleus must lie strictly inside the filled soma, with at
least one soma/interior voxel between it and the exterior on every face.
A path to the exterior through face-adjacent voxels leaves a cavity open.

The JSON groups enclosed instances by soma, including empty and ambiguous
matches. IDs are decimal strings to preserve uint64 precision in JSON readers.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage as ndi


def _ids_from_report(path: Path) -> list:
    report = json.loads(path.read_text())
    # A proofreading snapshot carries the effective classes under "final".
    classes = report.get("final", report)["classes"]
    matches = [group for group in classes if group["id"] == "neuron_with_soma"]
    if len(matches) != 1:
        raise ValueError("expected one neuron_with_soma class in the soma report")
    return [segment["id"] for segment in matches[0]["segments"]]


def _label_block(dataset, region):
    block = dataset[region]
    if block.dtype.kind == "i" and block.min() < 0:
        raise ValueError("instance labels must be nonnegative")
    return block


def _inventory(somas, nuclei, ids):
    """Bound each selected soma and count candidate labels over the whole volume."""
    boxes = {}
    totals = Counter()
    indices = {int(value): index for index, value in enumerate(ids, start=1)}
    # Keep the inverse map and working label block bounded for whole-cube HDF5s.
    depth, height, width = somas.shape
    slab = max(1, min(depth, 8_000_000 // (height * width)))
    for z in range(0, depth, slab):
        region = slice(z, min(z + slab, depth))
        block = _label_block(somas, region)
        values, inverse, counts = np.unique(block, return_inverse=True, return_counts=True)
        compact = np.fromiter((indices.get(int(v), 0) for v in values), dtype=np.int32)
        objects = ndi.find_objects(compact[inverse].reshape(block.shape), max_label=len(ids))
        for soma_id, box in zip(ids, objects):
            if box is None:
                continue
            bounds = [(box[0].start + z, box[0].stop + z)]
            bounds.extend((axis.start, axis.stop) for axis in box[1:])
            if soma_id in boxes:
                bounds = [(min(a, c), max(b, d)) for (a, b), (c, d) in zip(boxes[soma_id], bounds)]
            boxes[soma_id] = bounds
        if nuclei is not None:
            values, counts = np.unique(_label_block(nuclei, region), return_counts=True)
        totals.update(dict(zip(map(int, values), map(int, counts))))
    return boxes, totals


def link_soma_nuclei(somas, soma_ids, nuclei=None, min_voxels=1):
    """Compute exact enclosure for selected soma IDs in registered instance arrays."""
    for data in (somas,) if nuclei is None else (somas, nuclei):
        if data.ndim != 3 or min(data.shape) < 1 or data.dtype.kind not in "iu":
            raise ValueError("expected a nonempty 3D integer ZYX instance label volume")
    if nuclei is not None and nuclei.shape != somas.shape:
        raise ValueError("soma and nucleus volumes must share the same ZYX grid")
    if min_voxels < 1:
        raise ValueError("min_voxels must be positive")
    ids = []
    for value in soma_ids:
        if not isinstance(value, (str, int, np.integer)) or isinstance(value, bool):
            raise ValueError(f"invalid soma ID: {value!r}")
        number = int(value)
        if not 0 < number <= np.iinfo(somas.dtype).max:
            raise ValueError(f"soma ID out of range: {number}")
        ids.append(number)
    ids = sorted(set(ids))
    boxes, totals = _inventory(somas, nuclei, ids) if ids else ({}, {})
    if missing := sorted(set(ids) - boxes.keys()):
        raise ValueError(f"soma IDs absent from segmentation: {missing}")

    rows = []
    host_count = Counter()
    for soma_id in ids:
        roi = tuple(slice(lo, hi) for lo, hi in boxes[soma_id])
        block = somas[roi]
        host = block == soma_id
        # Exterior flood from all six faces of the tight box. Every voxel beyond
        # the box is exterior to this host, including unobserved volume faces.
        filled = ndi.binary_fill_holes(host)
        if nuclei is None:
            inside = block[filled & ~host]
        else:
            inside = nuclei[roi][ndi.binary_erosion(filled)]
        labels, counts = np.unique(inside, return_counts=True)
        # The global count rejects a disconnected piece of the same ID outside
        # this cavity, even when it lies beyond the host bounding box.
        enclosed = [
            {"id": str(label), "voxels": int(count)}
            for label, count in zip(labels, counts)
            if label and count >= min_voxels and count == totals[int(label)]
        ]
        enclosed.sort(key=lambda item: (-item["voxels"], int(item["id"])))
        host_count.update(item["id"] for item in enclosed)
        rows.append({"soma_id": str(soma_id), "enclosed": enclosed})
    for row in rows:
        enclosed = row["enclosed"]
        if not enclosed:
            row["status"] = "unmatched"
        elif len(enclosed) > 1 or host_count[enclosed[0]["id"]] > 1:
            row["status"] = "ambiguous"
        else:
            row["status"] = "unique"
    return {
        "candidate_source": "neuron_segmentation" if nuclei is None else "nucleus_labels",
        "min_voxels": min_voxels,
        "somas": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seg", type=Path, required=True, help="HDF5 neuron/soma labels")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--soma-ids", nargs="+", type=int, help="positive soma instance IDs")
    source.add_argument(
        "--soma-report", type=Path, help="review JSON with a neuron_with_soma class"
    )
    parser.add_argument("--nuclei", type=Path, help="registered HDF5 nucleus instance labels")
    parser.add_argument("--seg-key", default="main")
    parser.add_argument("--nuclei-key", default="main")
    parser.add_argument("--min-voxels", type=int, default=1, help="minimum enclosed instance size")
    parser.add_argument("-o", "--output", type=Path, help="write a new JSON file (default stdout)")
    args = parser.parse_args()
    try:
        ids = args.soma_ids if args.soma_report is None else _ids_from_report(args.soma_report)
        with ExitStack() as stack:
            somas = stack.enter_context(h5py.File(args.seg, "r"))[args.seg_key]
            nuclei = None
            if args.nuclei:
                nuclei = stack.enter_context(h5py.File(args.nuclei, "r"))[args.nuclei_key]
                for key in (
                    "voxel_nm_zyx",
                    "grid_phase_l0",
                    "factor_zyx",
                    "origin_nm_zyx",
                    "offset_nm_zyx",
                ):
                    if key in somas.attrs and key in nuclei.attrs:
                        if not np.array_equal(somas.attrs[key], nuclei.attrs[key]):
                            raise ValueError(f"volume grid metadata differs: {key}")
            result = link_soma_nuclei(somas, ids, nuclei, args.min_voxels)
            result["segmentation"] = {"path": str(args.seg), "dataset": args.seg_key}
            if args.nuclei:
                result["nuclei"] = {"path": str(args.nuclei), "dataset": args.nuclei_key}
            if args.soma_report:
                result["soma_report"] = str(args.soma_report)
        output = json.dumps(result, indent=2)
        if args.output is None:
            print(output)
        else:
            # Publish the complete report without replacing an input or an existing run.
            with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent) as stream:
                print(output, file=stream)
                stream.flush()
                args.output.hardlink_to(stream.name)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
