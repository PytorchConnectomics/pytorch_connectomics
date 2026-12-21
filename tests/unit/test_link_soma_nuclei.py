"""Exercise the soma linker via its standalone postprocessing entry point."""

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "connectomics/error_correction/link_soma_nuclei.py"


def write_labels(path, data, **attrs):
    with h5py.File(path, "w") as out:
        dataset = out.create_dataset("main", data=data)
        dataset.attrs.update(attrs)
    return path


def run(seg, *args, check=True):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--seg", str(seg), *map(str, args)],
        capture_output=True,
        text=True,
        check=check,
    )


def shell(seg, label):
    seg[1:8, 1:8, 1:8] = label
    seg[2:7, 2:7, 2:7] = 0


def test_fused_candidates_from_class_report(tmp_path):
    labels = np.zeros((10, 10, 10), dtype=np.uint64)
    host, candidate = 2**63 + 2, 2**63 + 9
    shell(labels, host)
    labels[3:5, 3, 3] = candidate
    labels[5, 4, 4] = 9
    labels[5, 5, 5] = labels[9, 9, 9] = 17  # Same ID also occurs outside the ROI.
    labels[1, 0, 1] = 4  # Touches host on its outer face.
    seg = write_labels(tmp_path / "fusion.h5", labels)
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "classes": [
                    {"id": "neuron_with_soma", "segments": [{"id": str(host)}, {"id": "4"}]},
                    {"id": "dendrite", "segments": [{"id": "17"}]},
                ]
            }
        )
    )
    result = json.loads(run(seg, "--soma-report", report).stdout)
    assert result["candidate_source"] == "neuron_segmentation"
    assert result["somas"] == [
        {"soma_id": "4", "status": "unmatched", "enclosed": []},
        {
            "soma_id": str(host),
            "status": "ambiguous",
            "enclosed": [{"id": str(candidate), "voxels": 2}, {"id": "9", "voxels": 1}],
        },
    ]
    output = tmp_path / "links.json"
    run(seg, "--soma-ids", host, "--min-voxels", 2, "-o", output)
    (row,) = json.loads(output.read_text())["somas"]
    assert row == {
        "soma_id": str(host),
        "status": "unique",
        "enclosed": [{"id": str(candidate), "voxels": 2}],
    }
    assert run(seg, "--soma-ids", host, "-o", output, check=False).returncode != 0


@pytest.mark.parametrize("cut_face", [False, True])
def test_open_pocket_is_unmatched(tmp_path, cut_face):
    labels = np.zeros((9, 9, 9), dtype=np.uint32)
    shell(labels, 123)
    labels[3, 3, 3] = 7
    if cut_face:
        labels = labels[2:]  # Cropped through a previously closed cavity.
    else:
        labels[1, 3, 3] = 0  # A one-voxel opening to exterior background.
    seg = write_labels(tmp_path / "seg.h5", labels)
    assert json.loads(run(seg, "--soma-ids", 123).stdout)["somas"] == [
        {"soma_id": "123", "status": "unmatched", "enclosed": []}
    ]


def test_registered_nuclei_inside_solid_and_hollow_somas(tmp_path):
    labels = np.zeros((10, 10, 20), dtype=np.uint16)
    labels[1:8, 1:8, 1:8] = 31
    shell(labels[:, :, 10:], 45)
    nuclei = np.zeros_like(labels)
    nuclei[3, 3, 3] = 31  # Independent namespaces can use the same numeric ID.
    nuclei[1, 2, 2] = 80  # On the outer face.
    nuclei[4, 4, 4] = nuclei[9, 9, 19] = 50  # Only partly contained.
    nuclei[3, 3, 13] = 88  # Occupies the cavity of soma 45.
    seg = write_labels(tmp_path / "seg.h5", labels)
    nuc = write_labels(tmp_path / "nuc.h5", nuclei)
    result = json.loads(run(seg, "--nuclei", nuc, "--soma-ids", 31, 45).stdout)
    assert result["candidate_source"] == "nucleus_labels"
    assert result["somas"] == [
        {"soma_id": "31", "status": "unique", "enclosed": [{"id": "31", "voxels": 1}]},
        {"soma_id": "45", "status": "unique", "enclosed": [{"id": "88", "voxels": 1}]},
    ]


def test_nested_somas_have_ambiguous_nucleus_owner(tmp_path):
    labels = np.zeros((10, 10, 10), dtype=np.uint32)
    shell(labels, 5)
    labels[3:6, 3:6, 3:6] = 8
    nuclei = np.zeros_like(labels)
    nuclei[4, 4, 4] = 1
    seg = write_labels(tmp_path / "seg.h5", labels)
    nuc = write_labels(tmp_path / "nuc.h5", nuclei)
    rows = json.loads(run(seg, "--soma-ids", 5, 8, "--nuclei", nuc).stdout)["somas"]
    assert [(r["soma_id"], r["status"], r["enclosed"]) for r in rows] == [
        ("5", "ambiguous", [{"id": "1", "voxels": 1}]),
        ("8", "ambiguous", [{"id": "1", "voxels": 1}]),
    ]


def test_refuse_unknown_ids_or_mismatched_inputs(tmp_path):
    data = np.ones((3, 4, 5), dtype=np.int32)
    seg = write_labels(tmp_path / "seg.h5", data, grid_phase_l0=[0, 0, 0])
    nuc = write_labels(tmp_path / "nuc.h5", data, grid_phase_l0=[0, 0, 1])
    assert "absent" in run(seg, "--soma-ids", 123, check=False).stderr
    assert "grid metadata differs" in run(seg, "--soma-ids", 1, "--nuclei", nuc, check=False).stderr
    write_labels(nuc, data[1:])
    assert "same ZYX grid" in run(seg, "--soma-ids", 1, "--nuclei", nuc, check=False).stderr
