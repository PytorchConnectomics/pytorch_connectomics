import numpy as np
import pytest

from connectomics.data.processing.bbox import merge_id
from connectomics.decoding.decoders.branch import linking, sections


def test_merge_id_dense_and_sparse_canonical_min():
    # Dense path: multi-hop chain maps to component minimum; singletons untouched.
    lut = merge_id(np.array([5, 2, 10, 99]), np.array([2, 8, 10, 5]))
    assert lut.dtype == np.uint64
    assert len(lut) == 100
    assert lut[2] == lut[5] == lut[8] == lut[99] == 2
    assert lut[10] == 10 and lut[0] == 0 and lut[7] == 7

    # Sparse path (max_id >> 8 * E): preserves high sparse IDs accurately.
    sparse_lut = merge_id(
        np.array([100000, 3], dtype=np.uint64),
        np.array([200000, 5], dtype=np.uint64),
    )
    assert sparse_lut[100000] == sparse_lut[200000] == 100000
    assert sparse_lut[3] == sparse_lut[5] == 3
    assert sparse_lut[150000] == 150000
    assert merge_id(np.array([], dtype=np.uint64), np.array([], dtype=np.uint64)).size == 0


def test_seg_2d_keeps_sections_and_makes_ids_volume_unique(monkeypatch):
    local_sections = np.array([[[1, 1], [0, 2]]], dtype=np.uint64)

    monkeypatch.setattr(
        sections,
        "_watershed_concat",
        lambda _aff: local_sections.copy(),
    )

    affinity = np.zeros((3, 2, 2, 2), dtype=np.float32)
    affinity[2, :, 0, :] = 0.9
    affinity[2, :, 1, 1] = 0.9
    result = sections.seg_2d(affinity, thr=0.3)

    assert result.dtype == np.uint32
    assert set(np.unique(result[0])) == {0, 1, 2}
    assert set(np.unique(result[1])) == {0, 3, 4}
    assert not (set(np.unique(result[0])) - {0}) & (set(np.unique(result[1])) - {0})

    # Strong cross-boundary y-affinity merges sections 1 and 2 via mean-affinity agg.
    affinity[1, :, 1, 1] = 0.9
    merged = sections.seg_2d(affinity, thr=0.3)
    assert set(np.unique(merged[0])) == {0, 1}
    assert set(np.unique(merged[1])) == {0, 2}


def test_branch_link_joins_mutual_consecutive_sections():
    sections_2d = np.zeros((3, 5, 8), dtype=np.uint32)
    sections_2d[0, 1:4, 1:3] = 1
    sections_2d[0, 1:4, 5:7] = 2
    sections_2d[1, 1:4, 1:3] = 3
    sections_2d[1, 1:4, 5:7] = 4
    sections_2d[2, 1:4, 1:3] = 5
    sections_2d[2, 1:4, 5:7] = 6

    affinity = np.zeros((3,) + sections_2d.shape, dtype=np.float32)
    result = linking.branch_link(affinity, sections_2d)

    assert result.dtype == np.uint32
    left = [int(result[z, 2, 1]) for z in range(3)]
    right = [int(result[z, 2, 5]) for z in range(3)]
    assert len(set(left)) == 1
    assert len(set(right)) == 1
    assert left[0] != right[0]


def test_branch_link_rejects_non_unique_cross_slice_section_ids():
    sections_2d = np.zeros((2, 3, 3), dtype=np.uint32)
    sections_2d[0, 1, 1] = 1
    sections_2d[1, 1, 1] = 1
    affinity = np.zeros((3,) + sections_2d.shape, dtype=np.float32)

    with pytest.raises(AssertionError, match="appears on multiple z-slices"):
        linking.branch_link(affinity, sections_2d)


def test_branch_link_lut_preserves_sparse_high_ids_and_supports_inplace():
    segmentation = np.array([[[1, 2, 99]]], dtype=np.uint32)
    pairs = np.array([[1, 2]], dtype=np.uint64)

    result = linking._apply(segmentation, pairs, inplace=True)

    assert result is segmentation
    assert result[0, 0, 0] == result[0, 0, 1]
    assert result[0, 0, 2] == 99
