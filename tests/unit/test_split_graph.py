"""Hand-calculated contact areas and constrained graph partitions."""

import numpy as np
import pytest

from connectomics.error_correction.split_graph import agglomerate, contacts


@pytest.mark.parametrize("axis, expected_area", [(0, 60.0), (1, 40.0), (2, 24.0)])
def test_contacts_use_source_channel_and_anisotropic_face_area(axis, expected_area):
    fragments = np.ones((2, 2, 2), np.uint32)
    high = [slice(None)] * 3
    high[axis] = 1
    fragments[tuple(high)] = 2
    affinity = np.full((3, 2, 2, 2), 0.125, np.float32)
    low = [slice(None)] * 3
    low[axis] = 0
    affinity[(axis, *low)] = 0.75
    graph = contacts(fragments, affinity, (2, 3, 5))
    assert graph == {(1, 2): (0.75 * expected_area, expected_area)}
    assert all(type(value) is int for value in next(iter(graph)))


def test_contacts_combine_different_face_areas_and_ignore_background():
    # One y face has area 2*5=10 at .25, one x face has area 2*3=6 at .75.
    fragments = np.array([[[1, 1], [1, 2]]], np.uint32)
    affinity = np.zeros((3, 1, 2, 2), np.float32)
    affinity[1, 0, 0, 1] = 0.25
    affinity[2, 0, 1, 0] = 0.75
    assert contacts(fragments, affinity, (2, 3, 5)) == {(1, 2): (7.0, 16.0)}
    separated = np.array([[[1, 0, 2]]], np.uint32)
    assert contacts(separated, np.ones((3, 1, 1, 3), np.float32), (2, 3, 5)) == {}


@pytest.mark.parametrize("axis, expected_area", [(0, 180.0), (1, 150.0), (2, 120.0)])
def test_contacts_own_slab_seam_once_and_accumulate_inplane_faces(monkeypatch, axis, expected_area):
    monkeypatch.setattr("connectomics.error_correction.split_graph._CONTACT_BLOCK_VOXELS", 1)
    fragments = np.ones((5, 4, 3), np.uint32)
    high = [slice(None)] * 3
    high[axis] = slice(2, None)
    fragments[tuple(high)] = 2
    affinity = np.full((3, *fragments.shape), 0.125, np.float32)
    source = [slice(None)] * 3
    source[axis] = 1
    affinity[(axis, *source)] = 0.75
    assert contacts(fragments, affinity, (2, 3, 5)) == {
        (1, 2): (0.75 * expected_area, expected_area)
    }


@pytest.mark.parametrize("shape", [(0, 2, 2), (1, 1, 1), (2, 2, 2)])
def test_contacts_allow_empty_support(shape):
    fragments = np.zeros(shape, np.uint32)
    assert contacts(fragments, np.ones((3, *shape), np.float32), (1, 1, 1)) == {}


@pytest.mark.parametrize("spacing", [(1, 2), (1, 0, 3), (1, -1, 3), (1, np.nan, 3)])
def test_contacts_reject_invalid_spacing(spacing):
    with pytest.raises(ValueError, match="three finite positive"):
        contacts(np.ones((1, 1, 1), np.uint32), np.ones((3, 1, 1, 1)), spacing)


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf])
def test_contacts_reject_unnormalized_affinity(value):
    with pytest.raises(ValueError, match="normalized"):
        contacts(np.ones((1, 1, 1), np.uint32), np.full((3, 1, 1, 1), value), (1, 1, 1))


def test_contacts_require_compact_uint32_labels_and_czyx_float_affinities():
    labels = np.array([[[1, 3]]], np.uint32)
    with pytest.raises(ValueError, match="compact"):
        contacts(labels, np.ones((3, 1, 1, 2)), (1, 1, 1))
    with pytest.raises(ValueError, match="uint32 ZYX"):
        contacts(labels.astype(np.int64), np.ones((3, 1, 1, 2)), (1, 1, 1))
    with pytest.raises(ValueError, match="floating point"):
        contacts(labels, np.ones((3, 1, 1, 2), np.uint8), (1, 1, 1))
    with pytest.raises(ValueError, match="shape"):
        contacts(labels, np.ones((1, 1, 2, 3)), (1, 1, 1))


def test_dynamic_average_uses_combined_support_and_does_not_mutate_inputs():
    # After merging 1-2, contact with 3 is (.5 + 3*.85)/4 = .7625.
    edges = {(1, 2): (0.9, 1), (2, 3): (2.55, 3), (1, 3): (0.5, 1)}
    original = dict(edges)
    lut, audit = agglomerate(3, edges, 0.8)
    np.testing.assert_array_equal(lut, [0, 1, 1, 3])
    assert audit["n_components"] == 2
    lut, audit = agglomerate(3, edges, 0.75)
    np.testing.assert_array_equal(lut, [0, 1, 1, 1])
    assert audit["affinity_merges"][1]["mean_affinity"] == pytest.approx(0.7625)
    assert audit["affinity_merges"][1]["area_nm2"] == 4
    assert edges == original
    assert lut.dtype == np.uint32


def test_equal_scores_are_deterministic_under_mapping_and_constraint_order():
    edges = {(2, 3): (0.9, 1), (1, 3): (0, 1), (1, 2): (0.9, 1)}
    first = agglomerate(4, edges, 0.8, cannot_link=[(3, 4), (1, 4)])
    second = agglomerate(4, dict(reversed(list(edges.items()))), 0.8, cannot_link=[(4, 1), (4, 3)])
    np.testing.assert_array_equal(first[0], [0, 1, 1, 3, 4])
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1] == second[1]


def test_cannot_link_propagates_through_both_components():
    edges = {(1, 2): (0.99, 1), (3, 4): (0.98, 1), (2, 3): (0.97, 1)}
    lut, audit = agglomerate(4, edges, 0.5, cannot_link=[(1, 4)])
    np.testing.assert_array_equal(lut, [0, 1, 1, 3, 3])
    assert audit["vetoed_merges"] == [{"roots": [1, 3], "mean_affinity": 0.97, "area_nm2": 1.0}]


def test_must_link_closure_precedes_contact_aggregation_and_preserves_cannot_link():
    edges = {(1, 3): (0.1, 1), (2, 3): (0.9, 1)}
    lut, audit = agglomerate(3, edges, 0.6, must_link=[(1, 2)])
    np.testing.assert_array_equal(lut, [0, 1, 1, 3])
    assert audit["affinity_merges"] == []
    lut, audit = agglomerate(3, edges, 0, must_link=[(1, 2)], cannot_link=[(2, 3)])
    np.testing.assert_array_equal(lut, [0, 1, 1, 3])
    assert audit["vetoed_merges"][0]["mean_affinity"] == 0.5


def test_must_links_can_join_disconnected_nodes_while_isolates_survive():
    lut, audit = agglomerate(4, {}, 1, must_link=[(4, 2)])
    np.testing.assert_array_equal(lut, [0, 1, 2, 3, 2])
    assert audit["must_link_merges"] == [[2, 4]]
    assert audit["n_components"] == 3
    lut, audit = agglomerate(0, {}, 0)
    np.testing.assert_array_equal(lut, [0])
    assert audit["n_components"] == 0


@pytest.mark.parametrize("must_link", [[(1, 3)], [(1, 2), (2, 3)]])
def test_contradictory_direct_or_transitive_constraints_raise(must_link):
    with pytest.raises(ValueError, match="contradictory"):
        agglomerate(3, {}, 1, must_link=must_link, cannot_link=[(1, 3)])
    with pytest.raises(ValueError, match="contradictory"):
        agglomerate(3, {}, 1, cannot_link=[(2, 2)])


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, np.inf, True, "0.5"])
def test_invalid_threshold_raises(threshold):
    with pytest.raises(ValueError, match="threshold"):
        agglomerate(1, {}, threshold)


@pytest.mark.parametrize("count", [-1, 1.5, True, 2**32])
def test_invalid_fragment_count_raises(count):
    with pytest.raises(ValueError, match="n_fragments"):
        agglomerate(count, {}, 0.5)


@pytest.mark.parametrize(
    "edges",
    [
        {(0, 1): (0.5, 1)},
        {(1, 3): (0.5, 1)},
        {(1.0, 2): (0.5, 1)},
        {(1, 1): (0.5, 1)},
        {(1, 2): (0, 0)},
        {(1, 2): (-0.1, 1)},
        {(1, 2): (1.1, 1)},
        {(1, 2): (np.nan, 1)},
        {(1, 2): (1, np.inf)},
        {(1, 2): (0.5, 1), (2, 1): (0.5, 1)},
    ],
)
def test_invalid_edges_raise(edges):
    with pytest.raises(ValueError):
        agglomerate(2, edges, 0.5)


@pytest.mark.parametrize("kind", ["must_link", "cannot_link"])
def test_invalid_constraint_ids_raise(kind):
    with pytest.raises(ValueError, match="fragment IDs"):
        agglomerate(2, {}, 0.5, **{kind: [(1, 3)]})


def test_zero_and_one_thresholds_are_inclusive_with_positive_support():
    np.testing.assert_array_equal(agglomerate(2, {(1, 2): (0, 1)}, 0)[0], [0, 1, 1])
    np.testing.assert_array_equal(agglomerate(2, {(1, 2): (1, 1)}, 1)[0], [0, 1, 1])
