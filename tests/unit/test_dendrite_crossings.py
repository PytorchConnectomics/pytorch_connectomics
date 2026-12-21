"""Crossing repair must preserve both trajectories and the parent's full support."""

import h5py
import numpy as np
import pytest
import zarr
from scipy import ndimage as ndi

from connectomics.error_correction.false_merge_split import (
    FragmentConfig,
    SplitConfig,
    run,
    split_target,
)


def crossing_fixture(branch=False, one_voxel=False):
    spacing = (60.0, 65.0, 63.0)
    center = np.array([8, 46, 46])
    z, y, x = np.ogrid[:17, :93, :93]
    lower = (z - 7) ** 2 + (y - 46) ** 2 <= 4
    upper = (z - 10) ** 2 + (x - 46) ** 2 <= 4
    mask = (lower & (x >= 3) & (x <= 89)) | (upper & (y >= 3) & (y <= 89))
    if branch:
        mask &= y >= 38  # keep a short spine on the opposite side of the shaft
    arms = [
        ([7, 46, 46], [0, 0, 1]),
        ([7, 46, 46], [0, 0, -1]),
        ([10, 46, 46], [0, 1, 0]),
        ([10, 46, 46], [0, -1, 0]),
    ]
    vertices = [center.tolist()]
    edges = []
    for start, delta in arms:
        prev = 0
        for i in range(1, 44):
            p = np.array(start) + np.array(delta) * i
            if not mask[tuple(p)]:
                continue
            vertices.append(p)
            edges.append((prev, len(vertices) - 1))
            prev = len(vertices) - 1
    if one_voxel:
        mask = np.zeros_like(mask)
        mask[8, 46, 3:90] = True
        mask[8, 3:90, 46] = True
        for p in vertices:
            p[0] = 8
    return mask, (np.array(vertices), np.array(edges)), spacing


def apply(mask, skeleton, spacing, crossing=True):
    cfg = SplitConfig(
        voxel_nm_zyx=list(spacing),
        fragments=FragmentConfig(
            mode="dendrite_crossings" if crossing else "watershed", min_seed_voxels=1
        ),
    )
    aff = np.ones((3, *mask.shape), np.float32)
    return split_target(mask, aff, cfg, parent_id=1, **({"skeleton": skeleton} if crossing else {}))


def test_crossing_retains_both_through_paths_on_high_affinity():
    mask, sk, spacing = crossing_fixture()
    old, _, _ = apply(mask, sk, spacing, False)
    labels, _, report = apply(mask, sk, spacing)
    assert len(np.unique(old[mask])) == 1
    assert report["pieces"] == 2
    a, b = labels[7, 46, 5], labels[10, 5, 46]
    assert a != b and a == labels[7, 46, 86] and b == labels[10, 86, 46]
    assert np.array_equal(labels > 0, mask)
    assert all(ndi.label(labels == i)[1] == 1 for i in (a, b))


def test_branch_and_impossible_one_voxel_crossing_remain_intact():
    for kwargs in ({"branch": True}, {"one_voxel": True}):
        mask, sk, spacing = crossing_fixture(**kwargs)
        labels, _, _ = apply(mask, sk, spacing)
        assert np.array_equal(labels, mask)


def test_archive_and_file_writer_use_global_voxel_centres(tmp_path):
    mask, (vertices, edges), spacing = crossing_fixture()
    offset = np.array([46, 3, 7])
    labels = np.pad(mask.astype(np.uint16) * 17, [(46, 46), (3, 6), (7, 3)])
    labels[0, 0, 0] = 201
    path = tmp_path / "input.h5"
    with h5py.File(path, "w") as f:
        f["main"] = labels
        f["main"].attrs["factor_zyx"] = [2, 3, 3]
    aff = zarr.open(str(tmp_path / "aff.zarr"), mode="w", shape=(3, *labels.shape), dtype="u1")
    aff[:] = 255
    verts_um = (vertices + offset + 0.5) * spacing / 1000
    archive = tmp_path / "skeletons.npz"

    def store(verts):
        np.savez(archive, **{"17_v": verts, "17_e": edges})

    store(verts_um)
    cfg = SplitConfig(
        segmentation=str(path),
        segmentation_key="main",
        affinities=str(tmp_path / "aff.zarr"),
        output_dir=str(tmp_path / "out"),
        targets=["17"],
        voxel_nm_zyx=list(spacing),
        dendrite_skeletons=str(archive),
        fragments=FragmentConfig(mode="dendrite_crossings"),
    )
    report = run(cfg)
    assert report["targets"][0]["pieces"] == 2
    with h5py.File(tmp_path / "out/seg.h5") as result:
        data = result["main"][:]
        assert np.array_equal(data[labels != 17], labels[labels != 17])
        assert set(np.unique(data[labels == 17])) == {17, 202}
        assert result["main"].attrs["factor_zyx"].tolist() == [2, 3, 3]
    store(verts_um + 0.01)
    cfg.output_dir = str(tmp_path / "bad")
    with pytest.raises(ValueError, match="native voxel grid"):
        run(cfg)
    assert not (tmp_path / "bad").exists()
