"""Synthetic contracts for target-local fragment proposals, without production IO."""

import numpy as np
import pytest
from scipy import ndimage

from connectomics.error_correction import split_fragments as fragment_module
from connectomics.error_correction.split_fragments import (
    _minimum_incident,
    normalize_affinities,
    split_fragments,
)


def _assert_partition(fragments, mask):
    assert fragments.dtype == np.uint32
    np.testing.assert_array_equal(fragments > 0, mask)
    ids = np.unique(fragments[mask])
    np.testing.assert_array_equal(ids, np.arange(1, len(ids) + 1))
    for label in ids:
        _, components = ndimage.label(fragments == label)
        assert components == 1


def test_normalization_is_explicit_and_does_not_modify_or_alias_input():
    raw = np.arange(24, dtype=np.uint8).reshape(3, 2, 2, 2)
    before = raw.copy()
    normalized = normalize_affinities(raw)
    assert normalized.dtype == np.float32
    np.testing.assert_allclose(normalized, raw / 255)
    np.testing.assert_array_equal(raw, before)
    assert not np.shares_memory(normalized, raw)
    copied = normalize_affinities(normalized)
    assert not np.shares_memory(copied, normalized)


@pytest.mark.parametrize(
    "raw",
    [
        np.ones((2, 3, 3, 3)),
        np.ones((3, 3, 3)),
        np.ones((3, 1, 1, 1), dtype=np.uint16),
        np.ones((3, 1, 1, 1), dtype=bool),
        np.full((3, 1, 1, 1), np.nan),
        np.full((3, 1, 1, 1), np.inf),
        np.full((3, 1, 1, 1), 1.01),
        np.full((3, 1, 1, 1), -0.01),
    ],
)
def test_normalization_rejects_ambiguous_encoding(raw):
    with pytest.raises(ValueError):
        normalize_affinities(raw)


def test_probability_validation_reaches_later_blocks(monkeypatch):
    monkeypatch.setattr(fragment_module, "_PROBABILITY_BLOCK_VALUES", 7)
    raw = np.ones((3, 2, 3, 4), dtype=np.float32)
    raw[-1, -1, -1, -1] = np.nan
    with pytest.raises(ValueError, match="finite probabilities"):
        normalize_affinities(raw)
    with pytest.raises(ValueError, match="finite probabilities"):
        split_fragments(np.ones(raw.shape[1:], dtype=bool), raw)


@pytest.mark.parametrize("mode", ["tubes", "watershed"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalized_readonly_strided_input_does_not_duplicate_tensor(monkeypatch, mode, dtype):
    storage = np.ones((3, 4, 5, 12), dtype=dtype)
    affinities = storage[..., ::2]
    affinities.flags.writeable = False
    minimum_incident = fragment_module._minimum_incident
    calls = []

    def inspect_input(array, axes):
        assert np.shares_memory(array, affinities)
        assert not array.flags.writeable
        calls.append(True)
        return minimum_incident(array, axes)

    monkeypatch.setattr(fragment_module, "_minimum_incident", inspect_input)
    mask = np.ones(affinities.shape[1:], dtype=bool)
    fragments, _ = split_fragments(mask, affinities, mode=mode)
    _assert_partition(fragments, mask)
    assert calls
    np.testing.assert_array_equal(storage, 1.0)


@pytest.mark.parametrize("axis", range(3))
def test_source_edge_lowers_both_incident_voxels_only(axis):
    affinities = np.ones((3, 4, 4, 4), dtype=np.float32)
    source = [1, 1, 1]
    destination = source.copy()
    destination[axis] += 1
    affinities[(axis, *source)] = 0.2
    expected = np.ones((4, 4, 4), dtype=np.float32)
    expected[tuple(source)] = expected[tuple(destination)] = 0.2
    np.testing.assert_array_equal(_minimum_incident(affinities, range(3)), expected)
    np.testing.assert_array_equal(
        _minimum_incident(affinities, [a for a in range(3) if a != axis]), 1.0
    )
    boundary = [slice(None)] * 3
    boundary[axis] = -1
    affinities[(axis, *boundary)] = 0.0
    np.testing.assert_array_equal(_minimum_incident(affinities, range(3)), expected)


@pytest.mark.parametrize("mode", ["tubes", "watershed"])
@pytest.mark.parametrize("axis", range(3))
def test_seedless_disconnected_tiny_components_keep_exact_support(mode, axis):
    mask = np.zeros((5, 6, 7), dtype=bool)
    mask[0, 0, 0] = True
    mask[2:5, 2:4, 3:6] = True
    mask[1, 5, 6] = True
    affinities = np.zeros((3, *mask.shape), dtype=np.float32)
    mask_before, aff_before = mask.copy(), affinities.copy()
    fragments, stats = split_fragments(mask, affinities, mode=mode, axis=axis)
    _assert_partition(fragments, mask)
    np.testing.assert_array_equal(mask, mask_before)
    np.testing.assert_array_equal(affinities, aff_before)
    assert stats["target_voxels"] == mask.sum()
    assert stats["fallback_seed_components"] > 0


@pytest.mark.parametrize("mode", ["tubes", "watershed"])
def test_empty_mask_and_singleton_are_valid(mode):
    for occupied in (False, True):
        mask = np.full((1, 1, 1), occupied)
        fragments, _ = split_fragments(mask, np.zeros((3, 1, 1, 1)), mode=mode)
        _assert_partition(fragments, mask)


@pytest.mark.parametrize("axis", range(3))
def test_watershed_separates_weak_interface_despite_one_confident_face(axis):
    mask = np.ones((8, 8, 8), dtype=bool)
    affinities = np.full((3, *mask.shape), 0.99, dtype=np.float32)
    interface = [slice(None)] * 3
    interface[axis] = 3
    affinities[(axis, *interface)] = 0.2
    leak = [0, 0, 0]
    leak[axis] = 3
    affinities[(axis, *leak)] = 0.95
    fragments, stats = split_fragments(
        mask, affinities, mode="watershed", seed_threshold=0.98, min_seed_voxels=2
    )
    _assert_partition(fragments, mask)
    assert stats["fragments"] == 2
    assert len(np.unique(np.take(fragments, 1, axis=axis))) == 1
    assert len(np.unique(np.take(fragments, 6, axis=axis))) == 1
    assert np.take(fragments, 1, axis=axis)[0, 0] != np.take(fragments, 6, axis=axis)[0, 0]


@pytest.mark.parametrize("axis", range(3))
def test_tube_tracking_preserves_two_tracks_through_temporary_join(axis):
    mask = np.zeros((7, 7, 10), dtype=bool)
    mask[:, 2:5, 1:4] = True
    mask[:, 2:5, 6:9] = True
    mask[2:5, 2:5, 4:6] = True
    mask = np.moveaxis(mask, 0, axis)
    affinities = np.ones((3, *mask.shape), dtype=np.float32)
    fragments, stats = split_fragments(
        mask,
        affinities,
        axis=axis,
        min_seed_voxels=1,
        min_overlap_voxels=1,
        min_overlap_fraction=0.1,
    )
    _assert_partition(fragments, mask)
    planes = np.moveaxis(fragments, axis, 0)
    left, right = planes[:, 3, 2], planes[:, 3, 7]
    assert len(np.unique(left)) == len(np.unique(right)) == 1
    assert left[0] != right[0]
    assert stats["forward_cuts"] > 0


def test_backward_sweep_keeps_forked_planar_components():
    mask = np.zeros((5, 7, 10), dtype=bool)
    mask[:, 2:5, 1:4] = True
    mask[:3, 2:5, 6:9] = True
    mask[0, 2:5, 4:6] = True
    fragments, stats = split_fragments(
        mask,
        np.ones((3, *mask.shape), dtype=np.float32),
        min_seed_voxels=1,
        min_overlap_voxels=1,
        min_overlap_fraction=0.1,
    )
    _assert_partition(fragments, mask)
    assert stats["backward_cuts"] > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "unknown"},
        {"axis": 3},
        {"axis": True},
        {"seed_threshold": np.nan},
        {"seed_threshold": 1.1},
        {"seed_threshold": "0.9"},
        {"seed_threshold": np.bool_(True)},
        {"min_seed_voxels": 0},
        {"min_overlap_voxels": 1.5},
        {"min_overlap_fraction": -0.1},
    ],
)
def test_invalid_parameters_fail_before_partitioning(kwargs):
    with pytest.raises(ValueError):
        split_fragments(np.ones((2, 2, 2), dtype=bool), np.ones((3, 2, 2, 2)), **kwargs)


def test_mask_and_affinity_contracts_are_not_coerced_silently():
    with pytest.raises(ValueError, match="boolean"):
        split_fragments(np.ones((2, 2, 2)), np.ones((3, 2, 2, 2)))
    with pytest.raises(ValueError, match="normalized floating"):
        split_fragments(np.ones((2, 2, 2), dtype=bool), np.ones((3, 2, 2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="spatial shape"):
        split_fragments(np.ones((2, 2, 2), dtype=bool), np.ones((3, 2, 2, 3)))
