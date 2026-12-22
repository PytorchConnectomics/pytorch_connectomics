"""Synthetic checks for the EMNeuron correction on sparse instance labels."""

import numpy as np
import pytest

from connectomics.decoding.registry import get_decoder


def _shafts():
    a = np.zeros((14, 18, 42), np.uint64)
    a[5:9, 7:11, :16] = 2**54 + 1
    a[5:9, 7:11, 20:34] = 27
    return a


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_gap_links_tips_without_painting_or_mutating(axis):
    a = _shafts().swapaxes(2, axis)
    original = a.copy()
    result = get_decoder("reconnect_gaps")([a], max_gap=4)
    np.testing.assert_array_equal(result, np.where(original == 27, 2**54 + 1, original))
    np.testing.assert_array_equal(a, original)
    assert a.dtype == result.dtype


def test_gap_vetoes_blocker_and_retains_small_debris():
    link = get_decoder("reconnect_gaps")
    a = _shafts()
    a[:, :, 18] = 81
    np.testing.assert_array_equal(link([a], max_debris=16), a)
    a = _shafts()
    a[5:9, 7:11, 18] = 81
    np.testing.assert_array_equal(link([a], max_debris=16), np.where(a == 27, 2**54 + 1, a))


def test_gap_limit_in_physical_coordinates_and_lateral_veto():
    a = _shafts()
    link = get_decoder("reconnect_gaps")
    np.testing.assert_array_equal(link([a], max_gap=3.99), a)
    np.testing.assert_array_equal(link([a], max_gap=5, spacing_zyx=(1, 1, 2)), a)
    a[:, :, 20:] = np.roll(a[:, :, 20:], 4, axis=1)
    np.testing.assert_array_equal(link([a]), a)


def test_gap_abstains_when_one_fragment_has_two_options():
    labels = np.zeros((12, 12, 80), np.uint16)
    for k in range(3):
        labels[4:8, 4:8, 20 * k : 20 * k + 16] = k + 1
    np.testing.assert_array_equal(get_decoder("reconnect_gaps")([labels]), labels)


@pytest.mark.parametrize(
    "kwargs",
    [{"max_gap": np.inf}, {"fit_slices": 2}, {"spacing_zyx": [1, 0, 1]}, {"max_debris": 128}],
)
def test_bad_geometry(kwargs):
    with pytest.raises(ValueError):
        get_decoder("reconnect_gaps")([_shafts()], **kwargs)


def test_orphan_rejects_tied_competitors_and_bad_input():
    op = get_decoder("reconnect_orphans")
    labels = np.zeros((10, 12, 26), np.uint64)
    labels[:, :, :11] = 2**48
    labels[:, :, 11:15] = 2
    labels[:, :, 15:] = 3
    aff = np.zeros((3, *labels.shape), np.float32)
    aff[0, :, :, [11, 15]] = 0.57
    np.testing.assert_array_equal(op([labels], affinities=aff), labels)
    aff[1, 3, 4, 5] = np.nan
    with pytest.raises(ValueError):
        op([labels], affinities=aff)


def test_orphan_needs_evidence_and_preserves_sparse_parent():
    a = np.full((6, 10, 10), 2**48, np.uint64)
    a[2:4, 4:7, 4:7] = 15
    link = get_decoder("reconnect_orphans")
    aff = np.zeros((3, *a.shape), np.float32)
    np.testing.assert_array_equal(link([a], affinities=aff), a)
    np.testing.assert_array_equal(link([a], affinities=aff + 0.57), np.full_like(a, 2**48))


def test_gap_requires_a_missing_slice_and_follows_an_oblique_line():
    a = np.zeros((9, 40, 44), np.uint16)
    for x in range(36):
        y = 3 + x // 2
        a[2:6, y : y + 4, x] = 6 if x < 17 else 3
    link = get_decoder("reconnect_gaps")
    np.testing.assert_array_equal(link([a]), a)
    a[:, :, 17:21] = 0
    np.testing.assert_array_equal(link([a]), np.where(a == 3, 6, a))
