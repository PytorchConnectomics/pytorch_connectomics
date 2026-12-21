"""Artifact contracts for the targeted splitter; no biological acceptance claims."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import h5py
import numpy as np
import pytest
import zarr
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from connectomics.error_correction.false_merge_split import (
    FragmentConfig,
    PointConstraint,
    SplitConfig,
    load_config,
    main,
    run,
    split_target,
)
from connectomics.error_correction.split_emission import plan_emission


def _fixture(tmp_path, *, floating=False):
    parent = 2**63 + 117
    segmentation = np.zeros((6, 20, 18), dtype=np.uint64)
    # One selected parent contains two disconnected objects of unequal size.
    segmentation[1:5, 1:5, 1:5] = parent
    segmentation[1:4, 1:4, 8:11] = parent
    # The second selected target has a thick bouton and a narrow extension.
    segmentation[1:5, 10:18, 2:10] = 7
    segmentation[2:4, 13:15, 10:16] = 7
    segmentation[4, 6:8, 13:16] = parent + 10  # unrelated large ID
    path = tmp_path / "input.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("mt0800", data=segmentation)
    values = np.ones((3, *segmentation.shape), dtype=np.float32)
    if not floating:
        values = (values * 255).astype(np.uint8)
    aff_path = tmp_path / "aff.zarr"
    aff = zarr.open(str(aff_path), mode="w", shape=values.shape, dtype=values.dtype)
    aff[:] = values
    config = SplitConfig(
        segmentation=str(path),
        segmentation_key="mt0800",
        affinities=str(aff_path),
        output_dir=str(tmp_path / "result"),
        targets=[str(parent), "7"],
        voxel_nm_zyx=[20.0, 10.0, 10.0],
        fragments=FragmentConfig(mode="watershed", min_seed_voxels=1),
        control_min_largest_share={"7": 0.95},
        io_block_depth=2,
    )
    return config, segmentation, parent


@pytest.mark.parametrize("floating", [False, True])
def test_complete_artifact_preserves_uint64_and_processes_control(tmp_path, floating):
    config, original, parent = _fixture(tmp_path, floating=floating)
    input_digest = hashlib.sha256((tmp_path / "input.h5").read_bytes()).hexdigest()
    report = run(config)
    assert hashlib.sha256((tmp_path / "input.h5").read_bytes()).hexdigest() == input_digest
    with h5py.File(tmp_path / "result/seg.h5", "r") as f:
        result = f["main"][:]
        assert result.dtype == np.uint64
        assert list(f["main"].attrs["voxel_nm_zyx"]) == [20, 10, 10]
    np.testing.assert_array_equal(result[original != parent], original[original != parent])
    assert set(np.unique(result[original == parent])) == {parent, parent + 11}
    assert result[1, 1, 1] == parent
    assert result[1, 1, 8] == parent + 11
    assert report["voxel_preservation_verified"] is True
    assert report["control_checks_passed"] is True
    control = next(row for row in report["targets"] if row["parent_id"] == "7")
    assert control["fragment_stats"]["target_voxels"] > 0
    assert control["largest_child_share"] == 1
    stored = json.loads((tmp_path / "result/report.json").read_text())
    assert (
        stored["sources"]["segmentation_content_sha256"]
        == hashlib.sha256(original.tobytes()).hexdigest()
    )
    for row in stored["targets"]:
        assert isinstance(row["parent_id"], str)
        assert sum(child["voxels"] for child in row["children"]) == row["target_voxels"]
        assert all(isinstance(child["id"], str) for child in row["children"])
    # Existing output and source must never be overwritten.
    with pytest.raises(FileExistsError):
        run(config)


def test_deterministic_allocation_independent_of_target_order(tmp_path):
    config, _, _ = _fixture(tmp_path)
    first = run(config)
    second = run(
        replace(config, targets=list(reversed(config.targets)), output_dir=str(tmp_path / "second"))
    )
    assert [r["children"] for r in first["targets"]] == [r["children"] for r in second["targets"]]
    with h5py.File(tmp_path / "result/seg.h5") as a, h5py.File(tmp_path / "second/seg.h5") as b:
        np.testing.assert_array_equal(a["main"][:], b["main"][:])


def test_weak_join_is_split_and_explicit_cannot_link_blocks_high_affinity(tmp_path):
    mask = np.zeros((5, 5, 13), bool)
    mask[1:4, 1:4, 1:12] = True
    aff = np.ones((3, *mask.shape), np.float32)
    aff[2, :, :, 6] = 0.7
    config = SplitConfig(
        voxel_nm_zyx=[20, 10, 10], fragments=FragmentConfig(mode="watershed", min_seed_voxels=1)
    )
    split, _, rec = split_target(mask, aff, config, parent_id=42)
    assert split[2, 2, 2] != split[2, 2, 10]
    assert rec["pieces"] == 2
    # With permissive linkage, explicit opposite-side point evidence still vetoes rejoining.
    config.merge_threshold = 0.1
    config.premerge_threshold = 0.5
    config.constraints = [PointConstraint("42", "cannot_link", [[2, 2, 2], [2, 2, 10]])]
    split, _, _ = split_target(mask, aff, config, parent_id=42)
    assert split[2, 2, 2] != split[2, 2, 10]
    config.constraints[0].relation = "must_link"
    split, _, _ = split_target(mask, aff, config, parent_id=42)
    assert split[2, 2, 2] == split[2, 2, 10]


def test_cannot_link_within_initial_piece_abstains_instead_of_claiming_success():
    mask = np.ones((3, 3, 3), bool)
    config = SplitConfig(
        voxel_nm_zyx=[1, 1, 1],
        fragments=FragmentConfig(mode="watershed", min_seed_voxels=1),
        constraints=[PointConstraint("2", "cannot_link", [[0, 0, 0], [2, 2, 2]])],
    )
    with pytest.raises(ValueError, match="same initial fragment"):
        split_target(mask, np.ones((3, *mask.shape), np.float32), config, parent_id=2)


def test_failed_control_is_retained_and_cli_returns_failure(tmp_path, capsys):
    config, _, parent = _fixture(tmp_path)
    config.control_min_largest_share[str(parent)] = 0.95
    config_path = tmp_path / "settings.yaml"
    OmegaConf.save(OmegaConf.structured(config), config_path)
    assert main(["--config", str(config_path)]) == 2
    summary = json.loads(capsys.readouterr().out)
    assert summary["control_checks_passed"] is False
    report = json.loads((tmp_path / "result/report.json").read_text())
    assert report["biological_acceptance"] == "not_evaluated"
    assert (tmp_path / "result/seg.h5").exists()


def test_config_unknown_keys_fail(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("merge_thresold: 0.8\n")
    with pytest.raises(ConfigKeyError):
        load_config(path)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"targets": ["123"], "control_min_largest_share": {}}, "absent"),
        ({"voxel_nm_zyx": [1, 0, 1]}, "positive"),
        ({"merge_threshold": 0.95, "premerge_threshold": 0.9}, "threshold"),
        ({"targets": ["7", "7"]}, "unique"),
        ({"max_roi_voxels": 2}, "max_roi_voxels"),
        ({"segmentation_key": "absent"}, None),
    ],
)
def test_invalid_input_leaves_no_completed_artifact(tmp_path, change, match):
    config, _, _ = _fixture(tmp_path)
    with pytest.raises((ValueError, KeyError), match=match):
        run(replace(config, **change))
    assert not (tmp_path / "result").exists()
    assert (tmp_path / "input.h5").exists()


def test_uint64_overflow_refuses_child_ids():
    with pytest.raises(OverflowError, match="uint64"):
        plan_emission(
            np.array([[[1, 2]]], np.uint32),
            parent_id=7,
            maximum_id=int(np.iinfo(np.uint64).max),
            min_resolved_voxels=0,
        )


def test_affinity_shape_mismatch(tmp_path):
    config, _, _ = _fixture(tmp_path)
    bad = tmp_path / "bad_aff.zarr"
    zarr.open(str(bad), mode="w", shape=(6, 6, 20, 18), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        run(replace(config, affinities=str(bad)))
    assert not (tmp_path / "result").exists()


def test_enclosure_rejoins_nuclear_candidate_without_filling_background_gap():
    from connectomics.error_correction.false_merge_split import EnclosureConfig

    grid = np.indices((21, 21, 21)) - 10
    radius = np.sqrt((grid**2).sum(axis=0))
    nucleus = radius <= 2
    host = (radius >= 3.5) & (radius <= 6)
    mask = nucleus | host
    config = SplitConfig(
        voxel_nm_zyx=[1000.0, 1000.0, 1000.0],
        fragments=FragmentConfig(mode="watershed", min_seed_voxels=1),
        enclosure=EnclosureConfig(
            enabled=True, shell_nm=2500.0, min_volume_um3=1.0, min_radius_nm=1000.0
        ),
    )
    pieces, _, report = split_target(
        mask, np.ones((3, *mask.shape), np.float32), config, parent_id=12
    )
    assert report["premerge_clusters"] == 2
    assert report["pieces"] == 1
    assert any(r["accepted"] for r in report["enclosure"])
    np.testing.assert_array_equal(pieces > 0, mask)
    # Explicit reviewed separation overrides the provisional enclosure relation.
    config.constraints = [PointConstraint("12", "cannot_link", [[10, 10, 10], [10, 10, 15]])]
    pieces, _, report = split_target(
        mask, np.ones((3, *mask.shape), np.float32), config, parent_id=12
    )
    assert report["pieces"] == 2
    assert any(r["reason"] == "explicit_cannot_link_conflict" for r in report["enclosure"])


def test_explicit_constraint_survives_materialization(tmp_path):
    config, _, parent = _fixture(tmp_path)
    config.constraints = [PointConstraint(str(parent), "cannot_link", [[1, 1, 1], [1, 1, 8]])]
    report = run(config)
    stored = report["persisted_point_constraints"][0]
    assert stored["verified"]
    assert stored["child_ids"][0] != stored["child_ids"][1]


def test_unresolved_placeholders_do_not_improve_control_score(tmp_path):
    config, original, parent = _fixture(tmp_path)
    config.min_resolved_voxels = 50
    config.save_intermediates = False
    config.control_min_largest_share[str(parent)] = 0.95
    report = run(config)
    row = next(r for r in report["targets"] if r["parent_id"] == str(parent))
    assert row["pieces"] == 2
    assert row["emission"]["unresolved_voxels"] == 27
    assert row["emission"]["accepted_piece_count"] == 1
    assert row["largest_child_share"] == pytest.approx(64 / 91)
    assert report["control_checks_passed"] is False
    with h5py.File(tmp_path / "result/seg.h5") as f:
        labels = f["main"][:]
        unknown = f["unresolved"][:].astype(bool)
        assignments = f["object_assignment"][:]
        assert f["main"].attrs["requires_status_mask"]
    # Operational labels retain source membership at abstained voxels; the
    # assignment layer and control score explicitly refuse to treat it as repair.
    np.testing.assert_array_equal(labels, original)
    assert unknown.sum() == 27
    assert (assignments[unknown] == 0).all()
    np.testing.assert_array_equal(assignments[~unknown], labels[~unknown])
    with h5py.File(tmp_path / f"result/parent_{parent}.h5") as f:
        assert "pieces" in f
        assert "fragments" not in f
        assert len(np.unique(f["pieces"][:])) == 3


def test_explicit_small_piece_identity_is_not_abstained(tmp_path):
    config, _, parent = _fixture(tmp_path)
    config.min_resolved_voxels = 50
    config.constraints = [PointConstraint(str(parent), "cannot_link", [[1, 1, 1], [1, 1, 8]])]
    report = run(config)
    row = next(r for r in report["targets"] if r["parent_id"] == str(parent))
    assert row["emission"]["unresolved_voxels"] == 0
    with h5py.File(tmp_path / "result/seg.h5") as f:
        assert f["object_assignment"][1, 1, 1] != f["object_assignment"][1, 1, 8]
        assert not f["unresolved"][1, 1, 8]
    assert report["persisted_point_constraints"][0]["verified"]


def test_writer_derives_volume_faces_from_global_roi(tmp_path, monkeypatch):
    from connectomics.error_correction import false_merge_split as module

    config, _, parent = _fixture(tmp_path)
    config.enclosure.enabled = True
    config.enclosure.boundary_mode = "observed"
    config.enclosure.shell_nm = 1.0
    calls = []

    def inspect_boundary(clusters, **kwargs):
        if np.any(clusters):  # Skip empty parameter validation.
            calls.append(tuple(kwargs["volume_boundary_faces"]))
        return [], []

    monkeypatch.setattr(module, "nucleus_enclosure_links", inspect_boundary)
    report = run(config)
    row = next(r for r in report["targets"] if r["parent_id"] == str(parent))
    expected = [True, True, True, False, True, False]
    assert row["volume_boundary_faces"] == expected
    assert tuple(expected) in calls
