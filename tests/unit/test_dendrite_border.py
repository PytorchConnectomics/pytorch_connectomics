import numpy as np
import pytest
from scipy import ndimage as ndi

from connectomics.error_correction.dendrite_border import border_bridges, sparse_border_bridges


def hairpin():
    mask = np.zeros((24, 21, 9), bool)
    mask[:22, 4:7, 3:6] = True
    mask[:23, 14:17, 3:6] = True
    mask[:2, 6:15, 4] = True
    return mask


@pytest.mark.parametrize("axis,high", [(0, False), (1, True), (2, False)])
def test_clipped_return_yields_only_a_review_proposal(axis, high):
    mask = np.moveaxis(hairpin(), 0, axis)
    if high:
        mask = np.flip(mask, axis)
    faces = [False] * 6
    faces[2 * axis + high] = True
    rows, previews = border_bridges(mask, [60, 65, 70], faces, min_core_voxels=40)
    (row,) = rows
    (proposal,) = previews
    assert row["stable"] and row["status"] == "review"
    assert row["depths"][0]["cores_vox"] == [171, 162]
    crop = tuple(slice(i, i + n) for i, n in zip(proposal["origin_zyx"], proposal["parts"].shape))
    assert np.array_equal(proposal["parts"] > 0, mask[crop])
    assert all(ndi.label(proposal["parts"] == k)[1] == 1 for k in (1, 2))
    assert mask[tuple(row["contact_zyx"])]
    assert row["contact_depth_nm"] < 250


def test_roi_edges_and_preexisting_disconnections_do_not_trigger():
    mask = hairpin()
    assert border_bridges(mask, [63] * 3, [False] * 6, min_core_voxels=40) == ([], [])
    mask[:, 8:13] = False
    rows, previews = border_bridges(mask, [63] * 3, [True] + [False] * 5, min_core_voxels=40)
    assert len(rows) == 2 and not previews
    assert not any(r["stable"] for r in rows)


def test_short_spine_and_coincident_depth_samples():
    mask = hairpin()
    mask[4:, 14:17] = False
    rows, previews = border_bridges(mask, [63] * 3, [True] + [False] * 5, min_core_voxels=40)
    assert not rows[0]["stable"] and not previews
    rows, previews = border_bridges(
        hairpin(), [63] * 3, [True] + [False] * 5, min_core_voxels=40, depths_nm=(248, 250)
    )
    assert not rows[0]["stable"] and not previews


def test_sparse_flat_indices_do_not_connect_across_a_wrapped_row():
    mask = np.zeros((30, 43, 5), bool)
    mask[:, 10, 4] = True
    mask[:, 11, 0] = True
    rows, previews = sparse_border_bridges(
        np.flatnonzero(mask), mask.shape, [63] * 3, [True] + [False] * 5, min_core_voxels=8
    )
    assert len(rows) == 2 and not previews


def test_slab_cannot_exclude_deeper_reconnection():
    volume = np.zeros((45, 20, 8), bool)
    volume[:, 3:6, 2:5] = volume[:, 13:16, 2:5] = True
    volume[0, 5:14, 2] = volume[37, 5:14, 2] = True
    for mask, expected in ((volume[:30], True), (volume, False)):
        rows, previews = border_bridges(mask, [63] * 3, [True] + [False] * 5, min_core_voxels=20)
        assert rows[0]["stable"] == expected
        assert bool(previews) == expected
