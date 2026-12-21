"""Synthetic checks for conservative, physical enclosure proposals."""

import numpy as np
import pytest

from connectomics.error_correction.split_enclosure import nucleus_enclosure_links

SPACING = (200.0, 100.0, 100.0)


def enclosed_fixture():
    shape = (29, 51, 51)
    coordinates = np.ogrid[tuple(slice(0, size) for size in shape)]
    radius_squared = sum(
        ((coordinate - size // 2) * spacing) ** 2
        for coordinate, size, spacing in zip(coordinates, shape, SPACING)
    )
    labels = np.zeros(shape, dtype=np.uint32)
    labels[radius_squared <= 800**2] = 1
    labels[(radius_squared >= 1050**2) & (radius_squared <= 1900**2)] = 2
    return labels


def run_enclosure(labels, **kwargs):
    defaults = {
        "voxel_nm_zyx": SPACING,
        "shell_nm": 500.0,
        "min_volume_um3": 1.0,
        "min_radius_nm": 600.0,
        "max_elongation": 1.5,
    }
    defaults.update(kwargs)
    return nucleus_enclosure_links(labels, **defaults)


def candidate_record(records, candidate=1):
    return next(record for record in records if record["candidate_id"] == candidate)


def test_enclosed_round_cluster_links_across_background_gap_in_physical_units():
    labels = enclosed_fixture()
    original = labels.copy()
    links, records = run_enclosure(labels)
    record = candidate_record(records)
    assert links == [(1, 2)]
    assert record["accepted"]
    assert record["reason"] == "experimental_enclosure_link"
    assert record["shell_coverage_fraction"] == 1
    assert record["gap_voxels"] > 0
    assert record["host_fraction"] == 1
    assert record["host_surface_fraction"] == 1
    assert record["host_covered_surface_voxels"] == record["candidate_surface_voxels"]
    assert 0.1 < record["occupied_fraction"] < 1
    assert record["full_shell_voxels"] == record["gap_voxels"] + record["observed_support_voxels"]
    assert record["radius_nm"] >= 600
    assert record["elongation"] < 1.1
    assert record["volume_um3"] == pytest.approx(np.count_nonzero(labels == 1) * 0.002)
    np.testing.assert_array_equal(labels, original)


def test_two_hosts_do_not_resolve_as_enclosure():
    labels = enclosed_fixture()
    split = np.indices(labels.shape)[2] > labels.shape[2] // 2
    labels[(labels == 2) & split] = 3
    links, records = run_enclosure(labels)
    record = candidate_record(records)
    assert (1, 2) not in links and (1, 3) not in links
    assert record["reason"] == "insufficient_host_fraction"
    assert set(record["neighbor_counts"]) == {2, 3}


def test_unrelated_parent_occupancy_is_not_treated_as_background_gap():
    labels = enclosed_fixture()
    exterior = np.zeros_like(labels, dtype=np.uint64)
    other = (labels == 2) & (np.indices(labels.shape)[2] > labels.shape[2] // 2 + 3)
    exterior[other] = np.uint64(2**63 + 7)
    labels[other] = 0
    original = exterior.copy()
    links, records = run_enclosure(labels, exterior_labels=exterior, min_host_fraction=0.5)
    record = candidate_record(records)
    assert (1, 2) not in links
    assert record["reason"] == "unrelated_parent_support"
    assert record["unrelated_voxels"] > 0
    assert record["other_fraction"] > 0.05
    assert record["host_fraction"] + record["other_fraction"] == pytest.approx(1)
    np.testing.assert_array_equal(exterior, original)


def test_one_host_voxel_in_otherwise_empty_shell_is_insufficient():
    labels = enclosed_fixture()
    labels[labels == 2] = 0
    labels[14, 25, 37] = 2
    links, records = run_enclosure(labels)
    record = candidate_record(records)
    assert not links
    assert record["observed_support_voxels"] == 1
    assert record["reason"] == "insufficient_occupied_shell"
    assert record["occupied_fraction"] < 0.1


def test_shell_truncation_is_rejected_even_when_candidate_is_complete():
    labels = enclosed_fixture()[:, :, 15:]
    links, records = run_enclosure(labels)
    record = candidate_record(records)
    assert not record["candidate_touches_roi_edge"]
    assert record["reason"] == "shell_truncated_by_roi_edge"
    assert record["observed_shell_voxels"] < record["full_shell_voxels"]
    assert record["shell_coverage_fraction"] < 1
    assert (1, 2) not in links


def test_candidate_touching_roi_edge_is_rejected():
    labels = enclosed_fixture()[:, :, 18:]
    links, records = run_enclosure(labels)
    record = candidate_record(records)
    assert record["candidate_touches_roi_edge"]
    assert record["reason"] == "candidate_truncated_by_roi_edge"
    assert not record["accepted"]
    assert (1, 2) not in links


def test_elongated_bouton_is_not_claimed_to_be_a_nucleus():
    labels = np.zeros((25, 25, 61), dtype=np.uint32)
    z, y, x = np.ogrid[:25, :25, :61]
    radius = ((z - 12) / 4) ** 2 + ((y - 12) / 4) ** 2 + ((x - 30) / 18) ** 2
    labels[radius <= 1] = 1
    labels[(radius > 1.7) & (radius < 3)] = 2
    links, records = run_enclosure(labels, voxel_nm_zyx=(100, 100, 100), min_volume_um3=0)
    assert not links
    record = candidate_record(records)
    assert record["elongation"] > 3
    assert record["reason"] == "elongated_or_degenerate"


def test_equal_sized_round_candidates_do_not_create_cyclic_links():
    labels = np.zeros((25, 25, 33), dtype=np.uint32)
    z, y, x = np.ogrid[:25, :25, :33]
    labels[(z - 12) ** 2 + (y - 12) ** 2 + (x - 10) ** 2 <= 4**2] = 1
    labels[(z - 12) ** 2 + (y - 12) ** 2 + (x - 21) ** 2 <= 4**2] = 2
    links, records = run_enclosure(
        labels,
        voxel_nm_zyx=(100, 100, 100),
        shell_nm=600,
        min_volume_um3=0,
        min_radius_nm=0,
        min_occupied_fraction=0,
    )
    assert not links
    assert all(record["reason"] == "host_not_larger_than_candidate" for record in records)


def test_round_candidate_beside_larger_host_is_not_enclosed():
    labels = np.zeros((51, 51, 65), dtype=np.uint32)
    z, y, x = np.ogrid[:51, :51, :65]
    labels[(z - 25) ** 2 + (y - 25) ** 2 + (x - 15) ** 2 <= 6**2] = 1
    labels[((z - 25) ** 2 + (y - 25) ** 2 + (x - 39) ** 2 <= 18**2) & (labels == 0)] = 2
    links, records = run_enclosure(
        labels,
        voxel_nm_zyx=(100, 100, 100),
        shell_nm=600,
        min_volume_um3=0,
        min_radius_nm=0,
    )
    record = candidate_record(records)
    assert not links
    assert record["host_fraction"] == 1
    assert record["occupied_fraction"] >= 0.1
    assert 0 < record["host_surface_fraction"] < 0.8
    assert record["reason"] == "insufficient_host_surface_coverage"
    assert record["host_covered_surface_voxels"] < record["candidate_surface_voxels"]


def test_split_target_enclosure_is_opt_in_and_respects_explicit_cannot_link():
    from connectomics.error_correction.false_merge_split import (
        EnclosureConfig,
        FragmentConfig,
        PointConstraint,
        SplitConfig,
        split_target,
    )

    mask = enclosed_fixture() > 0
    affinity = np.ones((3, *mask.shape), np.float32)
    config = SplitConfig(
        voxel_nm_zyx=list(SPACING),
        fragments=FragmentConfig(mode="watershed", min_seed_voxels=1),
        enclosure=EnclosureConfig(
            shell_nm=500, min_volume_um3=1, min_radius_nm=600, min_host_surface_fraction=0.8
        ),
    )
    nucleus_point, host_point = (14, 25, 25), (14, 25, 39)
    disabled, _, disabled_report = split_target(mask, affinity, config, parent_id=42)
    assert disabled[nucleus_point] != disabled[host_point]
    assert disabled_report["enclosure"] == []

    config.enclosure.enabled = True
    enabled, _, enabled_report = split_target(mask, affinity, config, parent_id=42)
    assert enabled[nucleus_point] == enabled[host_point]
    assert any(record["accepted"] for record in enabled_report["enclosure"])
    np.testing.assert_array_equal(enabled > 0, mask)

    config.constraints = [
        PointConstraint("42", "cannot_link", [list(nucleus_point), list(host_point)])
    ]
    forbidden, _, forbidden_report = split_target(mask, affinity, config, parent_id=42)
    assert forbidden[nucleus_point] != forbidden[host_point]
    assert any(
        record["reason"] == "explicit_cannot_link_conflict" and not record["accepted"]
        for record in forbidden_report["enclosure"]
    )
    np.testing.assert_array_equal(forbidden > 0, mask)


def clipped_enclosure_fixture():
    z, y, x = np.ogrid[:35, :63, :63]
    radius_squared = ((z - 17) * 200) ** 2 + ((y - 31) * 100) ** 2 + ((x - 31) * 100) ** 2
    labels = np.zeros((35, 63, 63), np.uint32)
    labels[radius_squared <= 1200**2] = 1
    labels[(radius_squared >= 1400**2) & (radius_squared <= 2400**2)] = 2
    return labels


def run_observed(labels, **kwargs):
    settings = {
        "shell_nm": 400,
        "min_radius_nm": 400,
        "boundary_mode": "observed",
        "volume_boundary_faces": [False, False, False, False, True, False],
    }
    settings.update(kwargs)
    return run_enclosure(labels, **settings)


def test_volume_cut_enclosure_uses_only_observed_surface_and_censors_shape():
    labels = clipped_enclosure_fixture()[:, :, 31:]
    links, records = run_observed(labels)
    record = candidate_record(records)
    assert links == [(1, 2)]
    assert record["reason"] == "experimental_observed_surface_link"
    assert record["shape_censored"]
    assert not record["shape_gate_used"]
    assert record["shape_gate_reason"] == "volume_cut_covariance_censored"
    assert record["elongation"] > 1.5  # A cut sphere's covariance is biased.
    assert record["volume_radius_are_lower_bounds"]
    assert record["volume_um3"] >= 1 and record["radius_nm"] >= 400
    assert record["full_shell_voxels"] is None
    assert record["shell_coverage_fraction"] is None
    assert record["virtual_shell_voxels"] > record["observed_shell_voxels"]
    assert record["cut_face_voxel_counts"][4] > 0
    assert record["candidate_cut_faces"] == [False, False, False, False, True, False]
    assert 0.5 <= record["observed_surface_fraction"] < 1
    assert record["host_surface_fraction"] == 1
    assert record["censored_surface_voxels"] > 0
    assert record["candidate_surface_voxels"] == record["eligible_surface_voxels"]
    assert (
        record["evidence_shell_voxels"] == record["gap_voxels"] + record["observed_support_voxels"]
    )
    assert record["observed_support_voxels"] == sum(record["neighbor_counts"].values())

    # The legacy/default rule and lower-bound gates remain independently active.
    assert not run_observed(labels, boundary_mode="abstain")[0]
    assert (
        candidate_record(run_observed(labels, min_radius_nm=700)[1])["reason"] == "below_min_radius"
    )
    assert (
        candidate_record(run_observed(labels, min_volume_um3=5)[1])["reason"] == "below_min_volume"
    )


@pytest.mark.parametrize(
    "cut,reason",
    [(20, "candidate_truncated_by_roi_crop"), (16, "shell_truncated_by_roi_crop")],
)
def test_arbitrary_roi_cut_requires_enlargement_instead_of_censoring(cut, reason):
    full = clipped_enclosure_fixture()
    links, records = run_observed(full[:, :, cut:], volume_boundary_faces=[False] * 6)
    assert (1, 2) not in links
    assert candidate_record(records)["reason"] == reason
    enlarged, enlarged_records = run_observed(full, volume_boundary_faces=[False] * 6)
    assert enlarged == [(1, 2)]
    assert not candidate_record(enlarged_records)["observed_surface_rule_used"]


def test_small_remaining_surface_abstains_despite_enclosing_host():
    labels = clipped_enclosure_fixture()[:, :, 34:]
    links, records = run_observed(labels)
    record = candidate_record(records)
    assert not links
    assert record["reason"] == "insufficient_observed_surface_context"
    assert record["observed_surface_rule_used"]
    assert 0 < record["observed_surface_fraction"] < 0.5
    assert record["host_surface_fraction"] is None


@pytest.mark.parametrize("axis,cut", [(0, 19), (0, 25), (2, 15)])
def test_volume_clipped_one_sided_host_does_not_become_enclosure(axis, cut):
    labels = np.zeros((51, 51, 65), dtype=np.uint32)
    z, y, x = np.ogrid[:51, :51, :65]
    labels[(z - 25) ** 2 + (y - 25) ** 2 + (x - 15) ** 2 <= 6**2] = 1
    labels[((z - 25) ** 2 + (y - 25) ** 2 + (x - 39) ** 2 <= 18**2) & (labels == 0)] = 2
    roi = [slice(None)] * 3
    roi[axis] = slice(cut, None)
    faces = [False] * 6
    faces[2 * axis] = True
    links, records = run_observed(
        labels[tuple(roi)],
        voxel_nm_zyx=(100, 100, 100),
        shell_nm=600,
        min_volume_um3=0,
        min_radius_nm=0,
        volume_boundary_faces=faces,
    )
    assert not links
    record = candidate_record(records)
    assert record["reason"] in {
        "insufficient_observed_surface_context",
        "insufficient_host_surface_coverage",
    }


def test_observed_geometry_respects_anisotropy_under_axis_permutation():
    labels = clipped_enclosure_fixture()[:, :, 31:]
    links, records = run_observed(labels)
    rotated_links, rotated_records = run_observed(
        labels.transpose(2, 1, 0),
        voxel_nm_zyx=SPACING[::-1],
        volume_boundary_faces=[True, False, False, False, False, False],
    )
    assert rotated_links == links
    original, rotated = candidate_record(records), candidate_record(rotated_records)
    for field in (
        "radius_nm",
        "elongation",
        "volume_um3",
        "eligible_surface_voxels",
        "censored_surface_voxels",
        "evidence_shell_voxels",
        "occupied_fraction",
        "host_surface_fraction",
        "observed_surface_fraction",
    ):
        assert rotated[field] == pytest.approx(original[field]), field


@pytest.mark.parametrize(
    "kwargs",
    [
        {"voxel_nm_zyx": (100, 100)},
        {"voxel_nm_zyx": (100, np.nan, 100)},
        {"voxel_nm_zyx": (100, 0, 100)},
        {"shell_nm": np.inf},
        {"shell_nm": "invalid"},
        {"shell_nm": 0},
        {"min_volume_um3": -1},
        {"min_radius_nm": -1},
        {"max_elongation": 0.5},
        {"min_host_fraction": 1.1},
        {"max_other_fraction": -0.1},
        {"min_occupied_fraction": np.nan},
        {"min_host_surface_fraction": 1.1},
        {"min_host_surface_fraction": np.nan},
        {"min_observed_surface_fraction": np.nan},
        {"min_observed_surface_fraction": 1.1},
        {"boundary_mode": "unknown"},
        {"volume_boundary_faces": [True] * 5},
        {"volume_boundary_faces": [0] * 6},
    ],
)
def test_invalid_physical_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        run_enclosure(enclosed_fixture(), **kwargs)


def test_input_contract_rejects_noncompact_labels_and_exterior_overlap():
    labels = enclosed_fixture()
    labels[labels == 2] = 17
    with pytest.raises(ValueError, match="compact"):
        run_enclosure(labels)
    labels = enclosed_fixture()
    with pytest.raises(ValueError, match="overlap"):
        run_enclosure(labels, exterior_labels=labels != 0)
    with pytest.raises(ValueError, match="uint32"):
        run_enclosure(labels.astype(np.float32))
    assert run_enclosure(np.zeros((3, 3, 3), dtype=np.uint32)) == ([], [])
