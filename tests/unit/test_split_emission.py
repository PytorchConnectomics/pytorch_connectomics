"""Abstention labels conserve support without inventing small-object claims."""

import numpy as np
import pytest

from connectomics.error_correction import split_emission
from connectomics.error_correction.split_emission import piece_counts, plan_emission


def _pieces(counts):
    return np.repeat(np.arange(len(counts), dtype=np.uint32), counts).reshape(1, 1, -1)


def test_unresolved_mass_is_placeholder_not_control_gain():
    pieces = _pieces([1, 7, 5, 2, 1])
    before = pieces.copy()
    lut, maximum, report = plan_emission(
        pieces, parent_id=17, maximum_id=100, min_resolved_voxels=5
    )
    assert maximum == 101
    np.testing.assert_array_equal(lut, [0, 17, 101, 17, 17])
    np.testing.assert_array_equal(pieces, before)
    assert report["requires_status_mask"] is True
    assert report["resolved_piece_ids"] == [1, 2]
    assert report["unresolved_piece_ids"] == [3, 4]
    assert report["raw_largest_child_share"] == pytest.approx(7 / 15)
    assert report["largest_resolved_share"] == pytest.approx(7 / 15)
    child = report["children"][0]
    assert child["id"] == "17"
    assert child["voxels"] == 10
    assert child["resolved_voxels"] == 7
    assert child["unresolved_voxels"] == 3
    assert child["local_pieces"] == [1, 3, 4]
    assert child["label_role"] == "resolved_proposal_with_unresolved_placeholder"
    assert report["largest_resolved_share"] < child["voxels"] / report["target_voxels"]
    assert sum(c["voxels"] for c in report["children"]) == report["target_voxels"]

    # Writer contract: main alone is not an authoritative object assignment.
    operational = lut[pieces]
    unresolved = np.isin(pieces, report["unresolved_piece_ids"])
    assignments = operational.copy()
    assignments[unresolved] = 0
    np.testing.assert_array_equal(operational > 0, pieces > 0)
    assert np.count_nonzero(unresolved) == 3
    assert np.count_nonzero(assignments) == 12
    assert not np.any(assignments[unresolved])


def test_all_unresolved_has_no_accepted_child_or_new_id():
    pieces = _pieces([2, 3, 2])
    lut, maximum, report = plan_emission(pieces, parent_id=17, maximum_id=100)
    np.testing.assert_array_equal(lut, [0, 17, 17])
    assert maximum == 100
    assert report["accepted_piece_count"] == 0
    assert report["resolved_piece_count"] == 0
    assert report["allocated_new_ids"] == 0
    assert report["largest_resolved_share"] == 0
    assert report["raw_largest_child_share"] == pytest.approx(3 / 5)
    child = report["children"][0]
    assert child["resolved_piece_id"] is None
    assert child["resolved_voxels"] == 0
    assert child["unresolved_voxels"] == 5
    assert child["label_role"] == "unresolved_baseline_placeholder"
    assert report["biological_acceptance"] == "not_evaluated"


def test_protected_cannot_link_endpoints_remain_distinct_even_when_tiny():
    pieces = _pieces([0, 3, 1, 2])
    lut, maximum, report = plan_emission(
        pieces, parent_id=17, maximum_id=100, protected_pieces=(p for p in [2, 3])
    )
    assert int(lut[2]) == 101
    assert int(lut[3]) == 17
    assert lut[2] != lut[3]
    assert maximum == 101
    assert report["protected_piece_ids"] == [2, 3]
    assert report["unresolved_piece_ids"] == [1]
    assert report["raw_largest_child_share"] == pytest.approx(3 / 6)
    assert report["largest_resolved_share"] == pytest.approx(2 / 6)


def test_equal_sized_resolved_pieces_use_local_id_tiebreak():
    lut, maximum, report = plan_emission(
        _pieces([0, 4, 4, 4]), parent_id=9, maximum_id=10, min_resolved_voxels=4
    )
    np.testing.assert_array_equal(lut, [0, 9, 11, 12])
    assert maximum == 12
    assert report["unresolved_voxels"] == 0
    assert report["proposal_piece_count"] == report["accepted_piece_count"] == 3


def test_zero_cutoff_preserves_complete_proposal_emission():
    lut, maximum, report = plan_emission(
        _pieces([1, 2, 1]), parent_id=9, maximum_id=10, min_resolved_voxels=0
    )
    np.testing.assert_array_equal(lut, [0, 9, 11])
    assert maximum == 11
    assert report["unresolved_piece_ids"] == []
    assert report["proposal_piece_count"] == report["accepted_piece_count"] == 2


def test_global_ids_remain_exact_above_float_precision_limit():
    parent = (1 << 63) + 123
    maximum = parent + 20
    lut, updated, report = plan_emission(
        _pieces([1, 4, 3, 1]),
        parent_id=parent,
        maximum_id=maximum,
        min_resolved_voxels=3,
    )
    assert lut.dtype == np.uint64
    assert int(lut[1]) == int(lut[3]) == parent
    assert int(lut[2]) == maximum + 1 == updated
    assert report["piece_to_global"] == ["0", str(parent), str(maximum + 1), str(parent)]


def test_id_overflow_is_rejected_only_when_new_ids_are_needed():
    maximum = int(np.iinfo(np.uint64).max)
    with pytest.raises(OverflowError):
        plan_emission(_pieces([0, 2, 2]), parent_id=1, maximum_id=maximum, min_resolved_voxels=0)
    _, updated, report = plan_emission(_pieces([0, 2, 2]), parent_id=1, maximum_id=maximum)
    assert updated == maximum
    assert report["allocated_new_ids"] == 0


def test_empty_support_allocates_nothing():
    lut, maximum, report = plan_emission(
        np.zeros((0, 2, 3), dtype=np.uint32), parent_id=17, maximum_id=100
    )
    np.testing.assert_array_equal(lut, [0])
    assert maximum == 100
    assert report["children"] == []
    assert report["target_voxels"] == 0
    assert report["largest_resolved_share"] == report["raw_largest_child_share"] == 0


def test_chunked_counting_retains_strided_readonly_input(monkeypatch):
    monkeypatch.setattr(split_emission, "_COUNT_BLOCK_VALUES", 3)
    storage = _pieces([2, 8, 6, 4])
    pieces = storage[..., ::2]
    pieces.flags.writeable = False
    counts = piece_counts(pieces)
    assert counts.dtype == np.uint64
    np.testing.assert_array_equal(counts, [4, 3, 2])
    _, _, report = plan_emission(pieces, parent_id=17, maximum_id=100, min_resolved_voxels=3)
    assert [p["voxels"] for p in report["piece_counts"]] == [4, 3, 2]
    assert report["target_voxels"] == 9
    np.testing.assert_array_equal(storage, _pieces([2, 8, 6, 4]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"parent_id": True},
        {"parent_id": 0},
        {"parent_id": 1.5},
        {"parent_id": 1 << 64},
        {"maximum_id": 0},
        {"maximum_id": float(100)},
        {"min_resolved_voxels": -1},
        {"protected_pieces": [0]},
        {"protected_pieces": [3]},
        {"protected_pieces": [True]},
    ],
)
def test_invalid_emission_inputs_fail_closed(kwargs):
    settings = {"parent_id": 1, "maximum_id": 100, **kwargs}
    with pytest.raises(ValueError):
        plan_emission(_pieces([0, 2, 2]), **settings)


def test_sparse_or_wrong_dtype_piece_labels_are_rejected():
    with pytest.raises(ValueError, match="compact"):
        plan_emission(np.array([[[1, 3]]], dtype=np.uint32), parent_id=1, maximum_id=100)
    with pytest.raises(ValueError, match="uint32 ZYX"):
        plan_emission(np.ones((2, 2, 2), dtype=np.uint64), parent_id=1, maximum_id=100)
