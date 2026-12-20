"""Morphological cell-type calls and class-specific error correction on synthetic shapes.

Every scene is built at anisotropic ``(30, 6, 6)`` nm resolution. Coordinates
passed to the shape helpers are in voxels (ZYX); radii are in nm.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import sys

import numpy as np
import pytest
from scipy import ndimage

from connectomics.decoding import (
    CELL_TYPES,
    CellTypeECConfig,
    MorphCellTypeConfig,
    apply_decode_pipeline,
    classify_segments,
    correct_by_cell_type,
    get_decoder,
)
from connectomics.decoding import morph_celltype as morph_celltype_mod

RES = (30.0, 6.0, 6.0)


# ---------------------------------------------------------------- scene helpers


@functools.lru_cache(maxsize=4)
def _positions(shape: tuple[int, int, int]) -> np.ndarray:
    grids = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, RES)], indexing="ij")
    return np.stack(grids, axis=-1).astype(np.float32)


def _tube(shape, start, end, radius_nm: float) -> np.ndarray:
    """Capsule between two voxel-coordinate points; points may lie outside the volume."""
    pos = _positions(tuple(shape))
    a, b = np.asarray(start, float) * RES, np.asarray(end, float) * RES
    axis = b - a
    length = np.linalg.norm(axis)
    axis /= length
    along = np.clip((pos - a) @ axis, 0, length)
    return np.linalg.norm(pos - a - along[..., None] * axis, axis=-1) <= radius_nm


def _x(shape) -> np.ndarray:
    return np.arange(shape[2])[None, None, :]


def _affinity(gt, channels: int = 3, axes: str = "zyx", storage: str = "destination"):
    """Affinity 1 between voxels of one nonzero ``gt`` label and 0 elsewhere."""
    aff = np.zeros((channels, *gt.shape), dtype=np.float32)
    for reach, base in ((1, 0), (3, 3)):
        if base >= channels:
            break
        for axis in range(3):
            low, high = [slice(None)] * 3, [slice(None)] * 3
            low[axis], high[axis] = slice(None, -reach), slice(reach, None)
            same = (gt[tuple(low)] == gt[tuple(high)]) & (gt[tuple(low)] > 0)
            channel = base + (axis if axes == "zyx" else 2 - axis)
            aff[channel][tuple(high if storage == "destination" else low)] = same
    return aff


def _jitter(mask: np.ndarray, seed: int = 0, depth: int = 2, p: float = 0.3) -> np.ndarray:
    """Roughen a mask's in-plane boundary by ``depth`` voxels."""
    rng = np.random.default_rng(seed)
    footprint: np.ndarray = np.zeros((3, 3, 3), dtype=bool)
    footprint[1] = ndimage.generate_binary_structure(2, 1)
    for _ in range(depth):
        inner = mask & ~ndimage.binary_erosion(mask, footprint, border_value=1)
        outer = ndimage.binary_dilation(mask, footprint) & ~mask
        mask = (mask & ~(inner & (rng.random(mask.shape) < p))) | (
            outer & (rng.random(mask.shape) < p)
        )
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def _classify_one(mask: np.ndarray, label: int = 7):
    return classify_segments(mask.astype(np.uint32) * label, RES)[label]


def _purity(out: np.ndarray, gt: np.ndarray) -> float:
    """Worst share of an output segment that comes from a single ``gt`` object."""
    worst = 1.0
    for label in np.unique(out[out > 0]):
        counts = np.bincount(gt[out == label])
        worst = min(worst, counts.max() / counts.sum())
    return worst


# ------------------------------------------------------------------- the scenes

AXON_SHAPE = (40, 64, 420)
SHAFT_SHAPE = (48, 200, 440)
SPLIT_SHAPE = (40, 96, 760)


def _interior_axon() -> np.ndarray:
    return _tube(AXON_SHAPE, (20, 32, 20), (20, 32, 400), 60)


def _traversing_axon() -> np.ndarray:
    return _tube(AXON_SHAPE, (20, 32, -20), (20, 32, 500), 60)


def _shaft_with_spine() -> tuple[np.ndarray, np.ndarray]:
    """Thick shaft leaving through both x faces, and a spine (neck plus head) on it."""
    shaft = _tube(SHAFT_SHAPE, (24, 70, -20), (24, 70, 500), 300)
    neck = _tube(SHAFT_SHAPE, (24, 70, 220), (24, 150, 220), 45)
    head = _tube(SHAFT_SHAPE, (24, 150, 220), (24, 160, 220), 130)
    return shaft, (neck | head) & ~shaft


def _flat_sheet() -> np.ndarray:
    sheet: np.ndarray = np.zeros(SHAFT_SHAPE, dtype=bool)
    sheet[30:32, 10:190, 20:420] = True
    return sheet


def _corrugated_sheet() -> np.ndarray:
    shape = (48, 200, 400)
    z = np.arange(shape[0])[:, None, None]
    sheet = np.abs(z - 24 - 6 * np.sin(_x(shape) / 12.0)) <= 1
    sheet = np.broadcast_to(sheet, shape).copy()
    sheet[:, :10] = sheet[:, -10:] = False
    sheet[:, :, :10] = sheet[:, :, -10:] = False
    return sheet


def _sponge() -> np.ndarray:
    """Three thin plates meeting at right angles: sprawling and mostly surface."""
    sponge: np.ndarray = np.zeros((48, 320, 320), dtype=bool)
    sponge[20:22, 60:260, 60:260] = True
    sponge[8:44, 158:163, 60:260] = True
    sponge[8:44, 60:260, 158:163] = True
    return sponge


def _oblique_sheet() -> np.ndarray:
    shape = (48, 320, 400)
    z = np.arange(shape[0])[:, None, None]
    y = np.arange(shape[1])[None, :, None]
    sheet = np.broadcast_to(np.abs((y - 160) * 6 - (z - 24) * 30 * 0.8) <= 40, shape).copy()
    sheet[:5] = sheet[-5:] = False
    sheet[:, :, :10] = sheet[:, :, -10:] = False
    return sheet


def _kissing_axons() -> tuple[np.ndarray, np.ndarray]:
    """Two perpendicular thin tubes at different depths that touch where they cross."""
    shape = (48, 240, 400)
    a = _tube(shape, (22, 120, -20), (22, 120, 500), 60)
    b = _tube(shape, (26, -20, 200), (26, 300, 200), 60) & ~a
    return (a | b).astype(np.uint32) * 5, np.where(a, 1, np.where(b, 2, 0))


def _bridged_axons() -> tuple[np.ndarray, np.ndarray]:
    """Two parallel thin tubes joined by a narrow bridge."""
    shape = (40, 128, 420)
    a = _tube(shape, (20, 50, -20), (20, 50, 500), 60)
    b = _tube(shape, (20, 76, -20), (20, 76, 500), 60)
    bridge = _tube(shape, (20, 50, 210), (20, 76, 210), 20) & ~(a | b)
    near_a = np.broadcast_to(np.arange(shape[1])[None, :, None] < 63, shape)
    gt = np.where(a | (bridge & near_a), 1, np.where(b | bridge, 2, 0))
    return (gt > 0).astype(np.uint32) * 5, gt


def _necked_axon() -> tuple[np.ndarray, np.ndarray]:
    """One straight tube with a thin neck in the middle, and its two halves."""
    shape = (40, 64, 420)
    tube = (
        _tube(shape, (20, 32, -20), (20, 32, 190), 60)
        | _tube(shape, (20, 32, 230), (20, 32, 500), 60)
        | _tube(shape, (20, 32, 180), (20, 32, 240), 24)
    )
    halves = np.where(tube & (_x(shape) < 210), 1, np.where(tube, 2, 0))
    return tube.astype(np.uint32) * 5, halves


def _split_axon(gap: int = 2, offset_y: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A straight thin tube split in two (labels 3 and 9) and the intact tube."""
    full = _tube(SPLIT_SHAPE, (20, 48, 10), (20, 48, 750), 60)
    left = full & (_x(SPLIT_SHAPE) < 380 - gap)
    right = full & (_x(SPLIT_SHAPE) >= 380)
    if offset_y:
        right = np.roll(right, offset_y, axis=1)
    seg = left.astype(np.uint32) * 3 + right.astype(np.uint32) * 9
    return seg, full.astype(np.uint32)


def _detached_spine_head() -> tuple[np.ndarray, np.ndarray]:
    """Shaft with a spine whose head (label 11) was split off, and the true labels."""
    shaft, spine = _shaft_with_spine()
    truth = (shaft | spine).astype(np.uint32) * 4
    seg = truth.copy()
    seg[spine & (np.arange(SHAFT_SHAPE[1])[None, :, None] > 135)] = 11
    return seg, truth


def _report_dict(report) -> dict:
    data = report.to_dict()
    data.pop("timings_s")
    return data


# --------------------------------------------------------------- classification


class TestClassification:
    def test_thin_cylinder_is_axon(self):
        record = _classify_one(_interior_axon())
        assert (record.cell_type, record.border_faces) == ("axon", 0)
        assert 50 <= record.r_med_nm <= 70
        assert record.r_cv < 0.1 and record.elongation > 10 and record.flatness < 2

    def test_border_traversing_axon_keeps_its_radius(self):
        inside, crossing = _classify_one(_interior_axon()), _classify_one(_traversing_axon())
        assert crossing.cell_type == "axon"
        assert crossing.border_faces == 2
        assert crossing.r_med_nm == pytest.approx(inside.r_med_nm, abs=1.0)
        assert crossing.border_surface_fraction < 0.05

    def test_axon_leaving_through_the_coarse_axis_is_axon(self):
        record = _classify_one(_tube((70, 64, 64), (-5, 32, 32), (80, 32, 32), 60))
        assert (record.cell_type, record.border_faces) == ("axon", 2)
        assert 50 <= record.r_med_nm <= 70

    def test_thick_shaft_with_spine_is_dendrite(self):
        shaft, spine = _shaft_with_spine()
        record = _classify_one(shaft | spine)
        assert record.cell_type == "dendrite"
        assert record.border_faces == 2
        assert record.r_med_nm == pytest.approx(300, abs=20)

    def test_dendrite_leaving_through_the_coarse_axis_is_dendrite(self):
        record = _classify_one(_tube((48, 128, 128), (-5, 64, 64), (80, 64, 64), 300))
        assert (record.cell_type, record.border_faces) == ("dendrite", 2)
        assert record.r_med_nm == pytest.approx(300, abs=20)

    @pytest.mark.parametrize(
        "build", [_flat_sheet, _corrugated_sheet, _sponge, _oblique_sheet], ids=lambda f: f.__name__
    )
    def test_sheets_and_sponges_are_glia(self, build):
        record = _classify_one(build())
        assert record.cell_type == "glia", record
        assert record.svr_um_inv > 30

    @pytest.mark.parametrize(
        ("mask", "reason"),
        [
            (lambda: _tube(AXON_SHAPE, (20, 32, 20), (20, 32, 60), 60), "too_small"),
            (lambda: _tube(AXON_SHAPE, (20, 32, -20), (20, 32, 500), 160), "intermediate_caliber"),
            # A quarter of a thick tube wedged into a volume corner: mostly cut surface.
            (lambda: _tube((30, 100, 300), (0, 0, -20), (0, 0, 200), 400), "border_truncated_stub"),
        ],
        ids=["short", "intermediate", "corner_stub"],
    )
    def test_small_ambiguous_and_clipped_objects_abstain(self, mask, reason):
        record = _classify_one(mask())
        assert (record.cell_type, record.reason) == ("abstain", reason)
        assert record.eligible == (reason != "too_small")

    def test_rough_membranes_do_not_change_the_calls(self):
        shaft, spine = _shaft_with_spine()
        assert _classify_one(_jitter(_traversing_axon())).cell_type == "axon"
        assert _classify_one(_jitter(shaft | spine)).cell_type == "dendrite"
        assert _classify_one(_jitter(_flat_sheet())).cell_type == "glia"

    def test_mixed_volume_with_large_sparse_uint64_labels(self):
        shaft, spine = _shaft_with_spine()
        ids = {"dendrite": 2**60 + 11, "axon": 2**40 + 5, "glia": 7, "abstain": 2**63 + 1}
        seg = np.zeros(SHAFT_SHAPE, dtype=np.uint64)
        seg[shaft | spine] = ids["dendrite"]
        seg[_tube(SHAFT_SHAPE, (6, 170, -20), (6, 170, 500), 60)] = ids["axon"]
        sheet = np.zeros(SHAFT_SHAPE, dtype=bool)
        sheet[42:44, 10:190, 20:420] = True
        seg[sheet] = ids["glia"]
        seg[4:8, 20:40, 20:40] = ids["abstain"]
        seg.setflags(write=False)
        records = classify_segments(seg, RES)
        assert {r.label: r.cell_type for r in records.values()} == {v: k for k, v in ids.items()}
        assert {r.cell_type for r in records.values()} == set(CELL_TYPES)
        json.dumps([r.to_dict() for r in records.values()])

    def test_scipy_fallback_matches_fast_distance_transform(self, monkeypatch):
        pytest.importorskip("edt")
        shaft, spine = _shaft_with_spine()
        seg = (shaft | spine).astype(np.uint16) * 4
        seg[_tube(SHAFT_SHAPE, (6, 170, -20), (6, 170, 500), 60)] = 9
        # Small (~1,500-voxel) below-threshold object must also agree across backends.
        small = _tube(SHAFT_SHAPE, (8, 170, 50), (8, 170, 80), 40) & (seg == 0)
        assert 500 <= int(small.sum()) <= 3_000
        seg[small] = 15
        fast = classify_segments(seg, RES)
        monkeypatch.setitem(sys.modules, "edt", None)
        slow = classify_segments(seg, RES)
        for label in (4, 9, 15):
            assert slow[label].cell_type == fast[label].cell_type
            assert slow[label].reason == fast[label].reason
            assert slow[label].core_voxels == fast[label].core_voxels
            assert slow[label].r_med_nm == pytest.approx(fast[label].r_med_nm, abs=0.5)
            assert slow[label].sheet_fraction == pytest.approx(fast[label].sheet_fraction, abs=1e-3)
            assert slow[label].aspect == pytest.approx(fast[label].aspect, abs=1e-2)

    def test_half_voxel_shifted_cylinders_are_not_glia(self):
        shape = (48, 128, 420)
        for radius, forbidden in ((42, "glia"), (60, "glia"), (90, "glia"), (210, "glia")):
            for dz, dy in ((0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
                mask = _tube(shape, (24 + dz, 64 + dy, -20), (24 + dz, 64 + dy, 500), radius)
                rec = _classify_one(mask)
                assert rec.cell_type != forbidden, (radius, dz, dy, rec)
                assert rec.sheet_fraction < 0.05, (radius, dz, dy, rec)
                if radius in (42, 60, 90):
                    assert rec.cell_type == "axon", (radius, dz, dy, rec)
        # Shifted along Y/X for a cylinder traversing the coarse Z axis.
        for z_depth, radius, expected in ((70, 60, "axon"), (48, 240, "dendrite")):
            mask = _tube((z_depth, 128, 128), (-5, 64.5, 64.5), (z_depth + 10, 64.5, 64.5), radius)
            rec = _classify_one(mask)
            assert rec.cell_type == expected and rec.sheet_fraction < 0.05, rec
        # Five parallel axons stacked directly on top of each other in Z stay axons
        # across widths from 10 to 20 XY voxels, and sheetness is translation-invariant
        # across every coarse-grid phase and alternative anisotropic resolutions.
        for resolution, widths in (
            ((30.0, 6.0, 6.0), (10, 12, 13, 16, 20)),
            ((24.0, 6.0, 6.0), (10, 16)),
        ):
            stride_y = int(round(resolution[0] / resolution[1]))
            for width in widths:
                baseline_sheet = None
                for dy in range(stride_y):
                    fascicle = np.zeros((32, 64, 520), dtype=np.uint16)
                    y0 = 10 + dy
                    for idx, z in enumerate(range(14, 19), start=1):
                        fascicle[z, y0 : y0 + width, :] = idx
                    records = classify_segments(fascicle, resolution)
                    for idx in range(1, 6):
                        assert (
                            records[idx].cell_type == "axon" and records[idx].sheet_fraction < 0.05
                        ), (
                            resolution,
                            width,
                            y0,
                            records[idx],
                        )
                    if baseline_sheet is None:
                        baseline_sheet = records[1].sheet_fraction
                    else:
                        assert records[1].sheet_fraction == baseline_sheet

        # Even right near a ribbon transition width, translation never changes sheet_fraction.
        for resolution, width in (((30.0, 6.0, 6.0), 26), ((24.0, 6.0, 6.0), 22)):
            stride_y = int(round(resolution[0] / resolution[1]))
            sheets = []
            for dy in range(stride_y):
                slab = np.zeros((24, 64, 200), dtype=np.uint8)
                slab[12, 10 + dy : 10 + dy + width, :] = 1
                sheets.append(classify_segments(slab, resolution)[1].sheet_fraction)
            assert len(set(sheets)) == 1, (resolution, width, sheets)

    def test_sheet_flags_handles_extreme_shape_without_int64_overflow(self):
        # Two widely separated compact labels on an isotropic (4092, 4092, 4092) grid
        # must never collide via int64 packed-key overflow.
        pts_a = np.array([[10, 10, x] for x in range(10, 18)], dtype=np.int64)
        pts_b = np.array([[10, y, x] for y in range(10, 18) for x in range(10, 18)], dtype=np.int64)
        zyx = np.concatenate([pts_a, pts_b], axis=0)
        labels = np.concatenate(
            [
                np.full(len(pts_a), 1, dtype=np.int32),
                np.full(len(pts_b), (1 << 28) + 1, dtype=np.int32),
            ]
        )
        flags = morph_celltype_mod._sheet_flags(
            zyx, labels, (4092, 4092, 4092), np.array([10.0, 10.0, 10.0])
        )
        assert not flags[: len(pts_a)].any()
        assert flags[len(pts_a) :].mean() > 0.5

        # Extreme fast-axis coordinate span (y = 2**57 on default RES where fast_ax == 1)
        # must fall back cleanly to overflow-safe structured keys.
        squares = [
            [2, 40 + dx, 45 + 100 * k + dy] for k in range(33) for dy in (0, 10) for dx in (0, 10)
        ]
        squares.append([2, 1 << 57, 0])
        pts_huge = np.array(squares, dtype=np.int64)
        fl_huge = morph_celltype_mod._sheet_flags(
            pts_huge,
            np.ones(len(pts_huge), dtype=np.int32),
            (10, (1 << 57) + 1, 4000),
            np.array(RES),
        )
        assert fl_huge[:-1].all() and not fl_huge[-1]

        # Coordinates right at int64 max must saturate upper search bounds without wrapping.
        m_i64 = np.iinfo(np.int64).max
        pts_max = np.array(
            [
                [2, 0, 0],
                [2, m_i64 - 11, 0],
                [2, m_i64 - 11, 10],
                [2, m_i64 - 1, 0],
                [2, m_i64 - 1, 10],
            ],
            dtype=np.int64,
        )
        fl_max = morph_celltype_mod._sheet_flags(
            pts_max, np.ones(len(pts_max), dtype=np.int32), (10, m_i64, 20), np.array(RES)
        )
        assert not fl_max[0] and fl_max[1:].all()

    def test_sheet_flags_matches_exact_kdtree_and_ignores_distant_islands(self):
        from scipy.spatial import cKDTree

        # 1. Exact agreement with independent cKDTree physical-ball reference.
        rng = np.random.default_rng(19)
        vol = np.zeros((8, 36, 48), dtype=np.uint8)
        vol[1:7, 6:30, 8:40] = (rng.random((6, 24, 32)) < 0.2).astype(np.uint8)
        vol[1:7, 6:18, 8:24] *= 2
        zyx = np.argwhere(vol > 0)
        labs = vol[vol > 0]
        sp = np.array(RES, dtype=np.float64)
        flags = morph_celltype_mod._sheet_flags(zyx, labs, vol.shape, sp)

        pts_all = zyx.astype(np.float64) * (sp / sp.max())
        ref = np.zeros(len(zyx), dtype=bool)
        for lab in np.unique(labs):
            idx = np.flatnonzero(labs == lab)
            pts = pts_all[idx]
            tree = cKDTree(pts)
            for k, nbrs in enumerate(tree.query_ball_tree(tree, 3.0 + 1e-9)):
                centred = pts[nbrs] - pts[nbrs].mean(axis=0)
                l2 = np.linalg.eigvalsh((centred.T @ centred) / len(nbrs))[1]
                ref[idx[k]] = l2 >= 1.0
        np.testing.assert_array_equal(flags, ref)

        # 2. Moving a distant same-label island outside the covariance ball
        # must not alter sheet_fraction or classification (including exact-threshold 1.0 cases).
        recs = []
        for y_island in (5, 6):
            seg = np.zeros((5, 80, 520), dtype=np.uint8)
            seg[2, 45:71, :] = 1
            seg[2, y_island : y_island + 7, 40:47] = 1
            recs.append(classify_segments(seg, RES)[1])
        assert recs[0].core_voxels == recs[1].core_voxels
        assert recs[0].sheet_fraction == recs[1].sheet_fraction
        assert recs[0].cell_type == recs[1].cell_type

        # 3. Exact-threshold lambda2 == 1.0 square corners stay True regardless of distant island
        # position or unrelated label IDs/renumbering.
        for y_island in (5, 6, 7):
            pts = np.array(
                [[2, y_island, 40], [2, 45, 40], [2, 45, 50], [2, 55, 40], [2, 55, 50]],
                dtype=np.int64,
            )
            fl = morph_celltype_mod._sheet_flags(
                pts, np.ones(len(pts), dtype=np.int32), (10, 80, 80), sp
            )
            assert fl[1:].all() and not fl[0], (y_island, fl)

        # Unrelated segment ID renumbering must not alter another label's sheet_fraction.
        base_pts = np.array(
            [[2, y, x] for y in (45, 55) for x in range(10, 200, 10)],
            dtype=np.int64,
        )
        other_pts = np.array(
            [[2, 10, x] for x in range(10, 400, 5)],
            dtype=np.int64,
        )
        zyx_two = np.concatenate([other_pts, base_pts], axis=0)
        fracs = []
        for other_id in (1, 3):
            labs_two = np.concatenate(
                [
                    np.full(len(other_pts), other_id, dtype=np.int32),
                    np.full(len(base_pts), 2, dtype=np.int32),
                ]
            )
            fl_two = morph_celltype_mod._sheet_flags(zyx_two, labs_two, (10, 80, 500), sp)
            fracs.append(float(fl_two[len(other_pts) :].mean()))
        assert fracs[0] == fracs[1] == 1.0

    def test_big_endian_sparse_integer_labels_work(self):
        for dtype in (">u4", ">u8", ">i4"):
            seg = np.zeros((3, 5, 7), dtype=dtype)
            big_id = (1 << 24) + 1
            seg[1, 1:4, 1:6] = big_id
            recs = classify_segments(seg, RES)
            assert list(recs) == [big_id]
            assert recs[big_id].voxels == 15

    def test_sheetness_is_invariant_to_internal_slab_size(self, monkeypatch):
        seg = (
            ndimage.gaussian_filter(
                np.random.default_rng(7).normal(size=(18, 55, 70)),
                [1, 4, 4],
            )
            > 0
        ).astype(np.uint8)
        baseline = classify_segments(seg, RES)[1]
        for step in (9, 3, 1):
            monkeypatch.setattr(morph_celltype_mod, "_SLAB_VOXELS", step * 55 * 70)
            rec = classify_segments(seg, RES)[1]
            assert rec.core_voxels == baseline.core_voxels
            assert rec.sheet_fraction == baseline.sheet_fraction
            assert rec.r_med_nm == baseline.r_med_nm

    def test_eligibility_gate_is_physical(self):
        mask = _tube(AXON_SHAPE, (20, 32, 20), (20, 32, 180), 60)  # about 1 um long
        assert _classify_one(mask).reason == "too_small"
        relaxed = MorphCellTypeConfig(min_extent_um=0.8)
        assert classify_segments(mask.astype(np.uint8), RES, relaxed)[1].cell_type == "axon"
        by_volume = MorphCellTypeConfig(min_volume_um3=0.005)
        assert classify_segments(mask.astype(np.uint8), RES, by_volume)[1].cell_type == "axon"

    def test_rejects_bad_input(self):
        with pytest.raises(TypeError):
            classify_segments(np.zeros((4, 4, 4), dtype=np.float32))
        with pytest.raises(ValueError):
            classify_segments(np.zeros((4, 4), dtype=np.uint8))
        with pytest.raises(ValueError):
            classify_segments(-np.ones((4, 4, 4), dtype=np.int32))
        with pytest.raises(ValueError):
            classify_segments(np.ones((4, 4, 4), dtype=np.uint8), resolution=(30, 6))


# ------------------------------------------------------------ axon false merges


class TestAxonCut:
    @pytest.mark.parametrize("build", [_kissing_axons, _bridged_axons], ids=lambda f: f.__name__)
    @pytest.mark.parametrize("channels", [None, 3, 6])
    def test_touching_axons_are_cut_in_two(self, build, channels):
        seg, gt = build()
        affinity = None if channels is None else _affinity(gt, channels)
        out, report = correct_by_cell_type(seg, affinity, resolution=RES)
        assert report.cuts_applied == 1 and report.merges_applied == 0
        np.testing.assert_array_equal(out > 0, seg > 0)  # every voxel kept, no holes
        assert np.unique(out).tolist() == [0, 5, 6]  # new label is above the old maximum
        assert _purity(out, gt) > 0.95
        (edit,) = report.edits
        assert edit["type"] == "axon_cut" and edit["label"] == 5 and edit["new_labels"] == [6]
        assert sum(edit["piece_voxels"]) == int((seg > 0).sum())
        (interface,) = edit["interfaces"]
        assert interface["geometry"] == "cross" and interface["neck_ratio"] < 0.7
        assert (interface["affinity_unit"] is None) == (channels is None)
        assert (interface["affinity_long"] is not None) == (channels == 6)

    def test_rough_touching_axons_are_still_cut(self):
        seg, gt = _bridged_axons()
        out, report = correct_by_cell_type(_jitter(seg > 0).astype(np.uint32), resolution=RES)
        assert report.cuts_applied == 1 and len(np.unique(out)) == 3

    @pytest.mark.parametrize("rough", [False, True])
    @pytest.mark.parametrize("with_affinity", [False, True])
    def test_intact_axon_is_not_cut(self, rough, with_affinity):
        mask = _jitter(_traversing_axon()) if rough else _traversing_axon()
        seg = mask.astype(np.uint32) * 5
        out, report = correct_by_cell_type(
            seg, _affinity(seg) if with_affinity else None, resolution=RES
        )
        assert report.counts_by_class["axon"] == 1
        assert report.cuts_applied == 0 and report.edits == []
        np.testing.assert_array_equal(out, seg)

    def test_thin_neck_on_a_straight_axon_is_a_continuation(self):
        seg, halves = _necked_axon()
        # Geometry alone: the two sides continue each other, so no cut.
        out, report = correct_by_cell_type(seg, resolution=RES)
        assert report.cuts_applied == 0
        assert report.abstentions == {"cut_smooth_continuation": 1}
        np.testing.assert_array_equal(out, seg)
        # Affinity says the neck is inside one cell: vetoed.
        out, report = correct_by_cell_type(seg, _affinity(seg), resolution=RES)
        assert report.cuts_applied == 0 and report.abstentions == {"cut_affinity_veto": 1}
        # Affinity across the neck is clearly very low: cut despite the continuation.
        out, report = correct_by_cell_type(seg, _affinity(halves), resolution=RES)
        assert report.cuts_applied == 1
        assert report.edits[0]["interfaces"][0]["geometry"] == "continuation"
        assert _purity(out, halves) > 0.95

    def test_inclusive_cut_affinity_boundaries_resist_float_rounding(self):
        # 1. Uniform float64 0.9 across a narrow bridge must trigger the cut veto,
        # while np.nextafter(0.9, 0.0) (1 ULP below) permits the cut.
        seg_b, _ = _bridged_axons()
        aff_veto = np.full((3, *seg_b.shape), 0.9, dtype=np.float64)
        out_v, rep_v = correct_by_cell_type(seg_b, aff_veto, resolution=RES)
        assert rep_v.cuts_applied == 0 and rep_v.abstentions == {"cut_affinity_veto": 1}
        np.testing.assert_array_equal(out_v, seg_b)

        aff_below = np.full((3, *seg_b.shape), np.nextafter(0.9, 0.0), dtype=np.float64)
        out_cut, rep_cut = correct_by_cell_type(seg_b, aff_below, resolution=RES)
        assert rep_cut.cuts_applied == 1 and len(np.unique(out_cut)) == 3

        # 2. Mixed and uniform exact-boundary neck confirmation (mean == 0.2 cuts;
        # 1 ULP above 0.2 abstains), including uint8 [0, 0, 0, 204, 51].
        z, y, x = np.ogrid[:13, :43, :420]
        r2 = ((z - 6) * 5) ** 2 + (y - 21) ** 2
        for rad in (1, 2, 5):
            neck_seg = np.where(
                (r2 + np.maximum(20 - np.abs(x - 210), 0) ** 2 <= 100) | (r2 <= rad**2), 5, 0
            ).astype(np.uint8)
            aff_51 = np.full((3, *neck_seg.shape), 51, dtype=np.uint8)
            _, rep_51 = correct_by_cell_type(neck_seg, aff_51, resolution=RES)
            assert rep_51.cuts_applied == 1, (rad, rep_51)
            aff_above = np.full((3, *neck_seg.shape), np.nextafter(0.2, 1.0), dtype=np.float64)
            _, rep_above = correct_by_cell_type(neck_seg, aff_above, resolution=RES)
            assert rep_above.cuts_applied == 0 and rep_above.abstentions == {
                "cut_smooth_continuation": 1
            }
        # Five neck edges with uint8 [0, 0, 0, 204, 51] (exact mean 0.2) must cut.
        neck5 = np.where(
            (r2 + np.maximum(20 - np.abs(x - 210), 0) ** 2 <= 100) | (r2 <= 4), 5, 0
        ).astype(np.uint8)
        aff_mix5 = np.zeros((3, *neck5.shape), dtype=np.uint8)
        aff_mix5[2, 6, 19:24, 210] = [0, 0, 0, 204, 51]
        assert correct_by_cell_type(neck5, aff_mix5, resolution=RES)[1].cuts_applied == 1

        # 3. Exact split-merge and orphan-merge boundaries reject 1 ULP below threshold,
        # including mixed split edges [nextafter(0.125, 0), 0.875] with remaining edges 0.5.
        sp_seg, sp_full = _split_axon()
        sp_below = _affinity(sp_full, 3).astype(np.float64) * np.nextafter(0.5, 0.0)
        assert correct_by_cell_type(sp_seg, sp_below, resolution=RES)[1].merges_applied == 0
        sp_exact = _affinity(sp_full, 3).astype(np.float64) * 0.5
        assert correct_by_cell_type(sp_seg, sp_exact, resolution=RES)[1].axon_merges_applied == 1

        sp_mix = np.full((3, *sp_seg.shape), 0.5, dtype=np.float64)
        sp_mix[2, 20, 47:49, 378] = [np.nextafter(0.125, 0.0), 0.875]
        _, rep_sp_mix = correct_by_cell_type(sp_seg, sp_mix, resolution=RES)
        assert rep_sp_mix.merges_applied == 0 and rep_sp_mix.abstentions == {
            "axon_merge_low_affinity": 1
        }

        or_seg, or_truth = _detached_spine_head()
        or_below = _affinity(or_truth, 3).astype(np.float64) * np.nextafter(0.5, 0.0)
        assert correct_by_cell_type(or_seg, or_below, resolution=RES)[1].merges_applied == 0
        or_exact = _affinity(or_truth, 3).astype(np.float64) * 0.5
        assert (
            correct_by_cell_type(or_seg, or_exact, resolution=RES)[1].dendrite_merges_applied == 1
        )

        # 4. Mixed exact-mean orphan faces repeating [0.0, 0.53125, 0.96875] (mean == 0.5)
        # and large uint8(204) == 0.8 orphan faces at 4.1 nm spacing must match exact rationals.
        iso_res = (4.1, 4.1, 4.1)
        mix_seg = np.zeros((20, 20, 32), dtype=np.uint8)
        mix_seg[:, :, :16] = 1
        mix_seg[4:16, 4:16, 16:28] = 2
        mix_recs = classify_segments(mix_seg, iso_res)
        mix_recs[1] = dataclasses.replace(mix_recs[1], cell_type="dendrite")
        mix_recs[2] = dataclasses.replace(mix_recs[2], cell_type="abstain")
        aff_or_mix = np.full((3, *mix_seg.shape), 0.5, dtype=np.float64)
        aff_or_mix[2, 4:16, 4:16, 16] = np.resize([0.0, 0.53125, 0.96875], (12, 12))
        _, rep_or_mix = correct_by_cell_type(
            mix_seg, aff_or_mix, resolution=iso_res, classification=mix_recs
        )
        assert rep_or_mix.dendrite_merges_applied == 1

        big_seg = np.zeros((50, 50, 50), dtype=np.uint8)
        big_seg[2:46, 2:46, 2:44] = 2
        big_seg[2:46, 2:46, 44:48] = 1
        big_seg[0:2, 2:46, 2:44] = 1
        big_seg[46:48, 2:46, 2:44] = 1
        recs = classify_segments(big_seg, iso_res)
        recs[1] = dataclasses.replace(recs[1], cell_type="dendrite")
        recs[2] = dataclasses.replace(recs[2], cell_type="abstain")
        cfg_08 = CellTypeECConfig(orphan_min_affinity=0.8, orphan_max_contact_extent_um=1.0)
        aff_204 = np.full((3, *big_seg.shape), 204, dtype=np.uint8)
        _, rep_204 = correct_by_cell_type(
            big_seg, aff_204, resolution=iso_res, classification=recs, config=cfg_08
        )
        assert rep_204.dendrite_merges_applied == 1
        aff_below08 = np.full((3, *big_seg.shape), np.nextafter(0.8, 0.0), dtype=np.float64)
        _, rep_b08 = correct_by_cell_type(
            big_seg, aff_below08, resolution=iso_res, classification=recs, config=cfg_08
        )
        assert rep_b08.merges_applied == 0 and rep_b08.abstentions == {"orphan_low_affinity": 1}

    def test_cut_can_be_disabled_and_respects_a_class_override(self):
        seg, _ = _bridged_axons()
        off = CellTypeECConfig(enable_axon_cut=False)
        assert correct_by_cell_type(seg, resolution=RES, config=off)[1].cuts_applied == 0
        records = classify_segments(seg, RES)
        assert records[5].cell_type == "axon"
        records[5] = dataclasses.replace(records[5], cell_type="glia")
        out, report = correct_by_cell_type(seg, resolution=RES, classification=records)
        assert report.counts_by_class["glia"] == 1 and report.cuts_applied == 0
        np.testing.assert_array_equal(out, seg)

    def test_disconnected_component_in_axon_label_is_not_extra_cut(self):
        seg, gt = _bridged_axons()
        # Add an unrelated detached tube (~8,550 voxels) sharing label 5.
        detached = _tube(seg.shape, (8, 20, 40), (8, 20, 230), 40) & (seg == 0)
        assert detached.sum() > 5_000
        seg = seg.copy()
        seg[detached] = 5
        out, report = correct_by_cell_type(seg, resolution=RES)
        assert report.cuts_applied == 1
        assert np.unique(out).tolist() == [0, 5, 6]
        assert np.all(out[detached] == 5)
        assert _purity(np.where(detached, 0, out), gt) > 0.95


# ------------------------------------------------------------ axon false splits


class TestAxonSplitMerge:
    @pytest.mark.parametrize("channels", [None, 3, 6])
    def test_collinear_halves_with_supported_bridge_are_rejoined(self, channels):
        seg, full = _split_axon()
        affinity = None if channels is None else _affinity(full, channels)
        out, report = correct_by_cell_type(seg, affinity, resolution=RES)
        assert report.axon_merges_applied == 1 and report.merges_applied == 1
        assert report.cuts_applied == 0
        assert np.unique(out).tolist() == [0, 9]  # the larger half keeps its label
        np.testing.assert_array_equal(out > 0, seg > 0)  # the gap is not painted in
        (edit,) = report.edits
        assert edit["type"] == "axon_merge" and sorted(edit["labels"]) == [3, 9]
        assert edit["kept_label"] == 9 and edit["angle_deg"] < 5
        if channels:
            assert edit["affinity_unit"] == pytest.approx(1.0)
        assert (edit["affinity_long"] is not None) == (channels == 6)

    def test_unsupported_bridge_abstains(self):
        seg, _ = _split_axon()
        out, report = correct_by_cell_type(seg, _affinity(seg), resolution=RES)
        assert report.merges_applied == 0
        assert report.abstentions == {"axon_merge_low_affinity": 1}
        np.testing.assert_array_equal(out, seg)

    def test_misaligned_halves_are_not_rejoined(self):
        seg, _ = _split_axon(offset_y=24)  # shifted sideways by more than the caliber
        records = classify_segments(seg, RES)
        assert [records[k].cell_type for k in (3, 9)] == ["axon", "axon"]
        out, report = correct_by_cell_type(seg, resolution=RES)
        assert report.merges_applied == 0
        np.testing.assert_array_equal(out, seg)

    def test_halves_meeting_at_an_angle_are_not_rejoined(self):
        shape = (40, 400, 760)
        left = _tube(shape, (20, 40, 10), (20, 40, 500), 60) & (_x(shape) < 378)
        right = _tube(shape, (20, 40, 370), (20, 390, 720), 60) & (_x(shape) >= 380)
        seg = left.astype(np.uint32) * 3 + right.astype(np.uint32) * 9
        records = classify_segments(seg, RES)
        assert [records[k].cell_type for k in (3, 9)] == ["axon", "axon"]
        out, report = correct_by_cell_type(seg, resolution=RES)
        assert report.merges_applied == 0
        np.testing.assert_array_equal(out, seg)

    def test_tip_with_two_candidates_abstains(self):
        shape = SPLIT_SHAPE
        left = _tube(shape, (20, 48, 10), (20, 48, 500), 60) & (_x(shape) < 378)
        upper = _tube(shape, (20, 55, 370), (20, 70, 750), 40) & (_x(shape) >= 380)
        lower = _tube(shape, (20, 41, 370), (20, 26, 750), 40) & (_x(shape) >= 380) & ~upper
        seg = left.astype(np.uint32) * 3 + upper.astype(np.uint32) * 9
        seg[lower] = 12
        records = classify_segments(seg, RES)
        assert [records[k].cell_type for k in (3, 9, 12)] == ["axon"] * 3
        out, report = correct_by_cell_type(seg, resolution=RES)
        assert report.merges_applied == 0
        assert report.abstentions == {"axon_merge_ambiguous": 2}
        np.testing.assert_array_equal(out, seg)
        # With only one candidate left the same tip is rejoined.
        seg[lower] = 0
        assert correct_by_cell_type(seg, resolution=RES)[1].axon_merges_applied == 1

    def test_merge_can_be_disabled(self):
        seg, _ = _split_axon()
        off = CellTypeECConfig(enable_axon_split_merge=False)
        out, report = correct_by_cell_type(seg, resolution=RES, config=off)
        assert report.merges_applied == 0
        np.testing.assert_array_equal(out, seg)

    def test_zero_interface_affinity_is_not_diluted_by_gap_interior(self):
        seg, full = _split_axon(gap=5)  # left: x < 375, gap: 375..379, right: x >= 380
        # Zero affinity at both segment/gap interfaces, 1.0 everywhere inside the gap.
        aff = _affinity(full, channels=3)
        aff[2, :, :, 375] = 0.0  # 374 -> 375 interface
        aff[2, :, :, 380] = 0.0  # 379 -> 380 interface
        out, report = correct_by_cell_type(seg, aff, resolution=RES)
        assert report.merges_applied == 0
        assert report.abstentions == {"axon_merge_low_affinity": 1}
        np.testing.assert_array_equal(out, seg)

        # Single dead interface (right boundary 0, left boundary and gap 1) also rejects.
        aff2 = _affinity(full, channels=3)
        aff2[2, :, :, 380] = 0.0
        out2, report2 = correct_by_cell_type(seg, aff2, resolution=RES)
        assert report2.merges_applied == 0
        assert report2.abstentions == {"axon_merge_low_affinity": 1}
        np.testing.assert_array_equal(out2, seg)

        # Zero-affinity wall inside the middle of the gap also rejects.
        aff3 = _affinity(full, channels=3)
        aff3[2, :, :, 378] = 0.0  # 377 -> 378 pure-gap slice
        out3, report3 = correct_by_cell_type(seg, aff3, resolution=RES)
        assert report3.merges_applied == 0
        assert report3.abstentions == {"axon_merge_low_affinity": 1}
        np.testing.assert_array_equal(out3, seg)

    def test_oblique_zero_affinity_wall_blocks_bridge(self):
        for gap in (8, 10):
            seg, _ = _split_axon(gap=gap)
            z, y, x = np.ogrid[:40, :96, :760]
            side = x >= 376 + np.clip(y - 48, -3, 3)
            aff = np.ones((3, *seg.shape), dtype=np.float32)
            aff[2, :, :, 1:] = ~np.diff(side, axis=2)
            aff[1, :, 1:, :] = ~np.diff(side, axis=1)
            out, report = correct_by_cell_type(seg, aff, resolution=RES)
            assert report.merges_applied == 0
            assert report.abstentions == {"axon_merge_low_affinity": 1}
            np.testing.assert_array_equal(out, seg)

    def test_detached_same_label_voxel_cannot_bypass_affinity_wall(self):
        # Axis-aligned wall with a detached label-3 speck placed beyond the wall.
        seg, _ = _split_axon(gap=10)
        aff = np.ones((3, *seg.shape), dtype=np.float32)
        aff[2, :, :, 375] = 0.0
        seg = seg.copy()
        seg[20, 48, 378] = 3
        out, report = correct_by_cell_type(seg, aff, resolution=RES)
        assert report.merges_applied == 0
        assert report.abstentions == {"axon_merge_low_affinity": 1}
        np.testing.assert_array_equal(out, seg)

        # Same bypass attempt across a 3D oblique wall must also be blocked.
        z, y, x = np.ogrid[:40, :96, :760]
        side = x >= 375 + np.clip(y - 48, -2, 2) + (z - 20)
        aff_ob = np.ones((3, *seg.shape), dtype=np.float32)
        aff_ob[2, :, :, 1:] = ~np.diff(side, axis=2)
        aff_ob[1, :, 1:, :] = ~np.diff(side, axis=1)
        aff_ob[0, 1:, :, :] = ~np.diff(side, axis=0)
        out_ob, rep_ob = correct_by_cell_type(seg, aff_ob, resolution=RES)
        assert rep_ob.merges_applied == 0
        assert rep_ob.abstentions == {"axon_merge_low_affinity": 1}
        np.testing.assert_array_equal(out_ob, seg)

    @pytest.mark.parametrize("storage", ["destination", "source"])
    def test_bridge_long_affinity_uses_centered_distance3_edges(self, storage):
        seg, full = _split_axon(gap=0)  # touching at x = 379 | 380
        # Centered dist-3 edge is (378 -> 381); off-center edges are (377 -> 380) and (379 -> 382).
        centered_x = 381 if storage == "destination" else 378
        off_lo_x = 380 if storage == "destination" else 377
        off_hi_x = 382 if storage == "destination" else 379

        # Centered edge = 0, both off-center edges = 1 -> must reject (not average to 0.67).
        aff = _affinity(full, channels=6, storage=storage)
        aff[5, :, :, centered_x] = 0.0
        aff[5, :, :, off_lo_x] = 1.0
        aff[5, :, :, off_hi_x] = 1.0
        out, report = correct_by_cell_type(seg, aff, resolution=RES, edge_storage=storage)
        assert report.merges_applied == 0
        assert report.abstentions == {"axon_merge_low_affinity": 1}
        np.testing.assert_array_equal(out, seg)

        # Centered edge = 1, off-center edges = 0 -> must accept with affinity_long == 1.0.
        aff[5, :, :, centered_x] = 1.0
        aff[5, :, :, off_lo_x] = 0.0
        aff[5, :, :, off_hi_x] = 0.0
        out2, report2 = correct_by_cell_type(seg, aff, resolution=RES, edge_storage=storage)
        assert report2.axon_merges_applied == 1
        assert report2.edits[0]["affinity_long"] == pytest.approx(1.0)
        assert np.unique(out2).tolist() == [0, 9]

    def test_curved_and_branched_axons_localize_true_tips(self):
        # U-shaped axon whose two arms point +X (global PCA points along Y at the bend, not the tips),
        # split along the lower arm so the free tip faces a collinear straight axon.
        shape = (40, 260, 760)
        top_arm = _tube(shape, (20, 60, 60), (20, 60, 380), 60)
        bend = _tube(shape, (20, 60, 60), (20, 200, 60), 60)
        bot_arm = _tube(shape, (20, 200, 60), (20, 200, 378), 60) & (_x(shape) < 378)
        u_axon = top_arm | bend | bot_arm
        partner = _tube(shape, (20, 200, 380), (20, 200, 750), 60) & (_x(shape) >= 380)
        seg = u_axon.astype(np.uint32) * 3 + partner.astype(np.uint32) * 9
        records = classify_segments(seg, RES)
        assert [records[k].cell_type for k in (3, 9)] == ["axon", "axon"]
        out, report = correct_by_cell_type(seg, resolution=RES, classification=records)
        assert report.axon_merges_applied == 1
        assert np.unique(out).tolist() == [0, 3]

        # Y-branched axon with a 3rd branch split across a small gap.
        y_shape = (40, 320, 760)
        trunk = _tube(y_shape, (20, 160, 10), (20, 160, 378), 60) & (_x(y_shape) < 378)
        arm1 = _tube(y_shape, (20, 160, 200), (20, 30, 300), 60)
        arm2 = _tube(y_shape, (20, 160, 200), (20, 290, 300), 60)
        y_axon = trunk | arm1 | arm2
        y_partner = _tube(y_shape, (20, 160, 380), (20, 160, 750), 60) & (_x(y_shape) >= 380)
        y_seg = y_axon.astype(np.uint32) * 3 + y_partner.astype(np.uint32) * 9
        y_records = classify_segments(y_seg, RES)
        assert [y_records[k].cell_type for k in (3, 9)] == ["axon", "axon"]
        y_out, y_report = correct_by_cell_type(y_seg, resolution=RES, classification=y_records)
        assert y_report.axon_merges_applied == 1
        assert len(np.unique(y_out)) == 2

    def test_duplicate_parallel_axon_bridges_count_as_one_merge(self):
        shape = (13, 100, 760)
        tube1 = _tube(shape, (6, 22, 10), (6, 22, 750), 60)
        tube2 = _tube(shape, (6, 77, 10), (6, 77, 750), 60)
        full = tube1 | tube2
        seg = np.zeros(shape, dtype=np.uint32)
        seg[full & (_x(shape) < 375)] = 3
        seg[full & (_x(shape) >= 385)] = 9
        aff = _affinity(full.astype(np.uint8), channels=3)
        out, report = correct_by_cell_type(seg, aff, resolution=RES)
        assert report.counts_by_class["axon"] == 2
        assert report.axon_merges_applied == 1
        assert report.merges_applied == 1
        assert len(report.edits) == 1
        assert len(report.edits[0]["supporting_bridges"]) == 2
        assert all(sorted(b["labels"]) == [3, 9] for b in report.edits[0]["supporting_bridges"])
        assert np.unique(out).tolist() == [0, report.edits[0]["kept_label"]]


# ------------------------------------------------------------ dendrite orphans


class TestDendriteOrphan:
    @pytest.mark.parametrize("channels", [None, 3, 6])
    def test_detached_spine_head_is_reconnected(self, channels):
        seg, truth = _detached_spine_head()
        affinity = None if channels is None else _affinity(truth, channels)
        out, report = correct_by_cell_type(seg, affinity, resolution=RES)
        assert report.dendrite_merges_applied == 1 and report.merges_applied == 1
        assert report.cuts_applied == 0
        np.testing.assert_array_equal(out, truth)
        (edit,) = report.edits
        assert edit["type"] == "dendrite_orphan_merge"
        assert edit["labels"] == [11, 4] and edit["kept_label"] == 4
        assert edit["dominance"] == pytest.approx(1.0)
        assert (edit["affinity_long"] is not None) == (channels == 6)

    def test_membrane_between_orphan_and_shaft_abstains(self):
        seg, _ = _detached_spine_head()
        out, report = correct_by_cell_type(seg, _affinity(seg), resolution=RES)
        assert report.merges_applied == 0
        assert report.abstentions == {"orphan_low_affinity": 1}
        np.testing.assert_array_equal(out, seg)

    def test_attached_spine_neck_is_never_cut(self):
        shaft, spine = _shaft_with_spine()
        seg = (shaft | spine).astype(np.uint32) * 4
        for affinity in (None, _affinity(np.where(shaft, 1, np.where(spine, 2, 0)))):
            out, report = correct_by_cell_type(seg, affinity, resolution=RES)
            assert report.counts_by_class["dendrite"] == 1
            assert report.cuts_applied == 0 and report.edits == []
            np.testing.assert_array_equal(out, seg)

    def test_two_touching_shafts_are_not_merged(self):
        first = _tube(SHAFT_SHAPE, (24, 50, -20), (24, 50, 500), 280)
        second = _tube(SHAFT_SHAPE, (24, 138, -20), (24, 138, 500), 280) & ~first
        seg = first.astype(np.uint32) * 4 + second.astype(np.uint32) * 6
        assert ((seg[:, 1:] != seg[:, :-1]) & (seg[:, 1:] > 0) & (seg[:, :-1] > 0)).sum() > 1000
        for affinity in (None, _affinity((seg > 0).astype(np.uint8))):
            out, report = correct_by_cell_type(seg, affinity, resolution=RES)
            assert report.counts_by_class["dendrite"] == 2
            assert report.merges_applied == 0 and report.edits == []
            np.testing.assert_array_equal(out, seg)

    def test_orphan_size_and_border_gates(self):
        seg, _ = _detached_spine_head()
        too_big = CellTypeECConfig(orphan_max_voxels=1_000)
        assert correct_by_cell_type(seg, resolution=RES, config=too_big)[1].merges_applied == 0
        by_volume = CellTypeECConfig(orphan_volume_range_um3=(0.001, 0.1))
        assert correct_by_cell_type(seg, resolution=RES, config=by_volume)[1].merges_applied == 1
        off = CellTypeECConfig(enable_dendrite_orphan_merge=False)
        assert correct_by_cell_type(seg, resolution=RES, config=off)[1].merges_applied == 0

        # Border-touching orphan (touches y=0 and x=0 -> border_faces == 2 > 1) is rejected.
        shaft = _tube(SHAFT_SHAPE, (24, 70, -20), (24, 70, 500), 300)
        head = _tube(SHAFT_SHAPE, (24, 15, 10), (24, 22, 10), 130) & ~shaft
        seg_border = shaft.astype(np.uint32) * 4
        seg_border[head] = 11
        rec = classify_segments(seg_border, RES)[11]
        assert rec.border_faces >= 2
        out, report = correct_by_cell_type(seg_border, resolution=RES)
        assert report.merges_applied == 0
        np.testing.assert_array_equal(out, seg_border)
        allow_border = CellTypeECConfig(orphan_max_border_faces=rec.border_faces)
        assert (
            correct_by_cell_type(seg_border, resolution=RES, config=allow_border)[1].merges_applied
            == 1
        )

    @pytest.mark.parametrize(
        ("radius_nm", "x_end", "expected_reason"),
        [
            (130, 415, "intermediate_caliber"),
            (160, 320, "intermediate_caliber"),
            (60, 310, "too_small"),
        ],
        ids=["130nm_2.4um", "160nm_1.9um", "60nm_1.8um"],
    )
    def test_elongated_abstain_shafts_are_not_merged_into_dendrite(
        self, radius_nm, x_end, expected_reason
    ):
        shaft = _tube(SHAFT_SHAPE, (24, 70, -20), (24, 70, 500), 300)
        cy = 70 + int(round((300 + radius_nm - 12) / RES[1]))
        cand = _tube(SHAFT_SHAPE, (24, cy, 15), (24, cy, x_end), radius_nm) & ~shaft
        seg = shaft.astype(np.uint32) * 4 + cand.astype(np.uint32) * 11
        records = classify_segments(seg, RES)
        assert records[4].cell_type == "dendrite"
        assert (records[11].cell_type, records[11].reason) == ("abstain", expected_reason)
        for affinity in (None, _affinity((seg > 0).astype(np.uint8))):
            out, report = correct_by_cell_type(seg, affinity, resolution=RES)
            assert report.merges_applied == 0
            np.testing.assert_array_equal(out, seg)

    def test_extensive_contact_and_flat_sheet_orphan_rejected_while_stubby_spine_merges(self):
        shaft = _tube(SHAFT_SHAPE, (24, 70, -20), (24, 70, 500), 300)
        # Compact-ish short parallel stub (~0.75 um long) grazing shaft along >0.6 um contact.
        stub = _tube(SHAFT_SHAPE, (24, 145, 160), (24, 145, 285), 160) & ~shaft
        seg_stub = shaft.astype(np.uint32) * 4 + stub.astype(np.uint32) * 11
        out, report = correct_by_cell_type(seg_stub, resolution=RES)
        assert report.merges_applied == 0
        np.testing.assert_array_equal(out, seg_stub)

        # Thin flat sheet shard (2 XY voxels thick, flatness >> 3) touching shaft is rejected.
        seg_shard = shaft.astype(np.uint32) * 4
        shard = np.zeros(SHAFT_SHAPE, dtype=bool)
        shard[20:32, 118:175, 220:222] = True
        seg_shard[shard & (seg_shard == 0)] = 11
        out_s, rep_s = correct_by_cell_type(seg_shard, resolution=RES)
        assert rep_s.merges_applied == 0
        np.testing.assert_array_equal(out_s, seg_shard)

        # Genuine compact stubby spine head directly attached to shaft still reconnects.
        stubby = _tube(SHAFT_SHAPE, (24, 125, 220), (24, 130, 220), 120) & ~shaft
        seg_ok = shaft.astype(np.uint32) * 4 + stubby.astype(np.uint32) * 11
        out_ok, rep_ok = correct_by_cell_type(seg_ok, resolution=RES)
        assert rep_ok.dendrite_merges_applied == 1
        assert np.unique(out_ok).tolist() == [0, 4]

        # Folded 2-voxel-thick sheet shard (core_voxels == 0, low fill) is rejected
        # and records an explicit morphology abstention reason.
        z, y, x = np.ogrid[:48, :200, :440]
        folded = (
            (np.abs(z - 24) <= 5)
            & (y >= 119)
            & (y < 169)
            & (x >= 220)
            & (x < 270)
            & ((x < 222) | (y >= 167))
        )
        seg_folded = np.where(shaft, 1, np.where(folded, 2, 0)).astype(np.uint8)
        out_f, rep_f = correct_by_cell_type(seg_folded, resolution=RES)
        assert rep_f.merges_applied == 0
        assert rep_f.abstentions == {"orphan_no_core": 1}
        np.testing.assert_array_equal(out_f, seg_folded)

        # Semicircular 60 nm curved axon fragment and short parallel 90 nm cable are rejected
        # with explicit morphology abstention reasons.
        u, v = x - 220, y - 128
        curved = ((z - 24) * 30) ** 2 + 36 * np.where(
            v >= 0,
            (np.hypot(v, u) - 20) ** 2,
            v**2 + (np.abs(u) - 20) ** 2,
        ) <= 60**2
        parallel = ((z - 24) * 30) ** 2 + ((y - 133) * 6) ** 2 + 36 * np.maximum(
            np.abs(u) - 25, 0
        ) ** 2 <= 90**2
        for bad_mask in (curved, parallel):
            seg_bad = np.where(shaft, 1, np.where(bad_mask, 2, 0)).astype(np.uint8)
            out_b, rep_b = correct_by_cell_type(seg_bad, resolution=RES)
            assert rep_b.merges_applied == 0
            assert rep_b.abstentions == {"orphan_not_compact": 1}
            np.testing.assert_array_equal(out_b, seg_bad)

        # Connected jittered stubby spine head still reconnects cleanly.
        stub_j = _jitter(stubby, seed=2) & ~shaft
        lbl_j, _ = ndimage.label(stub_j)
        counts_j = np.bincount(lbl_j.ravel())
        counts_j[0] = 0
        stub_j = lbl_j == counts_j.argmax()
        seg_sj = shaft.astype(np.uint32) * 4
        seg_sj[stub_j] = 11
        out_sj, rep_sj = correct_by_cell_type(seg_sj, resolution=RES)
        assert rep_sj.dendrite_merges_applied == 1
        assert np.unique(out_sj).tolist() == [0, 4]

    def test_disconnected_orphan_neck_and_head_abstains(self, monkeypatch):
        shaft, _ = _shaft_with_spine()
        y = np.arange(SHAFT_SHAPE[1])[None, :, None]
        neck = _tube(SHAFT_SHAPE, (24, 115, 220), (24, 155, 220), 40)
        head = _tube(SHAFT_SHAPE, (24, 155, 220), (24, 155.1, 220), 110)
        truth = (shaft | neck | head).astype(np.uint32) * 4
        seg = truth.copy()
        seg[(head | (neck & (y >= 122))) & ~shaft] = 11
        # Sever the neck so label 11 splits into a touching neck stub + detached head.
        seg[:, 126:132, :] = np.where(seg[:, 126:132, :] == 11, 0, seg[:, 126:132, :])
        aff = _affinity(truth, 6)
        aff[:, :, 126:132, :] = 0.0
        out, rep = correct_by_cell_type(seg, aff, resolution=RES)
        assert rep.merges_applied == 0
        assert rep.abstentions == {"orphan_disconnected": 1}
        np.testing.assert_array_equal(out, seg)

        # Same rejection with a classification override under the SciPy fallback.
        recs = classify_segments(seg, RES)
        monkeypatch.setitem(sys.modules, "edt", None)
        out_s, rep_s = correct_by_cell_type(seg, aff, resolution=RES, classification=recs)
        assert rep_s.merges_applied == 0
        assert rep_s.abstentions == {"orphan_disconnected": 1}
        np.testing.assert_array_equal(out_s, seg)

    def test_detached_spine_heads_with_varied_necks_reconnect(self):
        shaft, _ = _shaft_with_spine()
        y = np.arange(SHAFT_SHAPE[1])[None, :, None]
        # 110 nm head with 40 nm or 60 nm radius neck split at multiple positions,
        # and 90 nm head with 35 nm neck (where neck core voxels dominate r_p90).
        cases = [
            (110, 40, 155, 122),
            (110, 60, 155, 122),
            (110, 40, 155, 130),
            (110, 60, 155, 130),
            (90, 35, 148, 125),
        ]
        for head_r, neck_r, head_y, split_y in cases:
            neck = _tube(SHAFT_SHAPE, (24, 115, 220), (24, head_y, 220), neck_r)
            head = _tube(SHAFT_SHAPE, (24, head_y, 220), (24, head_y + 0.1, 220), head_r)
            truth = (shaft | neck | head).astype(np.uint32) * 4
            seg = truth.copy()
            seg[(head | (neck & (y >= split_y))) & ~shaft] = 11
            out, rep = correct_by_cell_type(seg, _affinity(truth, 6), resolution=RES)
            assert rep.dendrite_merges_applied == 1, (head_r, neck_r, split_y, rep)
            np.testing.assert_array_equal(out, truth)

    def test_nearby_disconnected_contact_patches_are_rejected(self):
        # Compact globular orphan touching a dendrite at two 3x5 contact patches
        # separated by 9 empty XY voxels (54 nm < 60 nm, previously merged into 1 patch).
        shaft, _ = _shaft_with_spine()
        seg = shaft.astype(np.uint32) * 4
        # Place compact box at z=22..27, y=126..146, x=210..234 (separated from shaft y<=120).
        seg[22:27, 126:146, 210:234] = 11
        # Two narrow dendrite teeth touching the box at x=212..217 (5 vox) and x=226..231 (5 vox):
        # 9 empty XY voxels (x=217..225) separate the two patches.
        seg[23:26, 120:126, 212:217] = 4
        seg[23:26, 120:126, 226:231] = 4
        out, report = correct_by_cell_type(seg, resolution=RES)
        assert report.merges_applied == 0
        assert report.abstentions == {"orphan_multiple_contacts": 1}
        np.testing.assert_array_equal(out, seg)

    def test_orphan_dominance_weights_affinity_by_face_area(self):
        # Compact orphan box touching dendrite (4) on 400 Z-faces (36 nm^2, aff=1.0) and
        # 100 Y-faces (180 nm^2, aff=0.0), and touching glia (8) on 100 Y-faces (180 nm^2, aff=0.9).
        # True area-weighted weights: dendrite = 14,400 nm^2 < glia = 16,200 nm^2 -> abstain (glia).
        # Unweighted mean*area would wrongly give dendrite (400/500)*32,400 = 25,920 > 16,200!
        shape = SHAFT_SHAPE
        shaft = _tube(shape, (24, 70, -20), (24, 70, 500), 300)
        seg2 = np.zeros(shape, dtype=np.uint32)
        seg2[shaft] = 4
        seg2[40:42, 10:190, 20:420] = 8  # glia
        # Orphan at z=20..25 (5 Z-slices = 150nm), y=130..150 (20 Y = 120nm), x=200..220 (20 X = 120nm)
        seg2[20:25, 130:150, 200:220] = 11
        # Extend dendrite (4) to touch orphan on top Z-face (20*20=400 Z-faces = 14,400 nm^2)
        # and on low-Y face (5*20=100 Y-faces = 18,000 nm^2).
        seg2[19:20, 130:150, 200:220] = 4
        seg2[20:25, 129:130, 200:220] = 4
        # Extend glia (8) to touch orphan on high-Y face (5*20=100 Y-faces = 18,000 nm^2).
        seg2[20:25, 150:151, 200:220] = 8
        records = classify_segments(seg2, RES)
        assert (records[4].cell_type, records[8].cell_type, records[11].cell_type) == (
            "dendrite",
            "glia",
            "abstain",
        )
        aff = np.zeros((3, *shape), dtype=np.float32)
        aff[0, 20, 130:150, 200:220] = 1.0  # Z-faces (4|11): 400 * 36 * 1.0 = 14,400 nm^2
        aff[1, 20:25, 130, 200:220] = 0.0  # Y-faces (4|11): 100 * 180 * 0.0 = 0 nm^2
        aff[1, 20:25, 150, 200:220] = 0.9  # Y-faces (11|8): 100 * 180 * 0.9 = 16,200 nm^2 > 14,400!
        # Note: unweighted mean*area gave dendrite (400/500)*32,400 = 25,920 > glia 16,200!
        out, report = correct_by_cell_type(seg2, aff, resolution=RES, classification=records)
        assert report.merges_applied == 0
        assert report.abstentions == {"orphan_dominant_neighbour_glia": 1}
        np.testing.assert_array_equal(out, seg2)

    def test_orphan_contradictory_dist3_affinity_abstains(self):
        seg, truth = _detached_spine_head()
        aff = _affinity(truth, channels=6)
        aff[3:] = 0.0  # unit=1.0 across the neck, centered dist-3=0.0
        out, report = correct_by_cell_type(seg, aff, resolution=RES)
        assert report.merges_applied == 0
        assert report.abstentions == {"orphan_low_affinity": 1}
        np.testing.assert_array_equal(out, seg)


# -------------------------------------------------------------- glia protection


class TestGliaProtection:
    def test_orphan_touching_only_glia_is_left_alone(self):
        seg = _flat_sheet().astype(np.uint32) * 8
        seg[32:36, 90:110, 200:230] = 2
        for affinity in (None, _affinity((seg > 0).astype(np.uint8))):
            out, report = correct_by_cell_type(seg, affinity, resolution=RES)
            assert report.counts_by_class["glia"] == 1
            assert report.cuts_applied == 0 and report.merges_applied == 0
            np.testing.assert_array_equal(out, seg)

    def test_orphan_dominated_by_glia_is_not_merged_into_the_dendrite(self):
        shaft = _tube(SHAFT_SHAPE, (20, 70, -20), (20, 70, 500), 300)
        seg = shaft.astype(np.uint32) * 4
        seg[36:38, 10:190, 20:420] = 8  # glial sheet above the shaft
        orphan = np.zeros(SHAFT_SHAPE, dtype=bool)
        orphan[31:36, 60:120, 200:260] = True  # under the sheet, grazing the shaft
        seg[orphan & (seg == 0)] = 2
        for affinity in (None, _affinity((seg > 0).astype(np.uint8))):
            out, report = correct_by_cell_type(seg, affinity, resolution=RES)
            assert report.counts_by_class == {"axon": 0, "dendrite": 1, "glia": 1, "abstain": 1}
            assert report.merges_applied == 0
            assert report.abstentions == {"orphan_dominant_neighbour_glia": 1}
            np.testing.assert_array_equal(out, seg)

    def test_glia_with_a_pinch_is_never_cut(self):
        sheet = np.zeros(SHAFT_SHAPE, dtype=bool)
        sheet[20:22, 10:95, 20:420] = True
        sheet[20:22, 105:190, 20:420] = True
        sheet[20:22, 95:105, 215:225] = True  # narrow bridge between two lamellae
        seg = sheet.astype(np.uint32) * 8
        halves = np.where(sheet & (np.arange(200)[None, :, None] < 100), 1, sheet * 2)
        out, report = correct_by_cell_type(seg, _affinity(halves), resolution=RES)
        assert report.counts_by_class["glia"] == 1 and report.edits == []
        np.testing.assert_array_equal(out, seg)

    def test_axon_halves_are_not_bridged_across_glia(self):
        shape = (40, 400, 760)
        full = _tube(shape, (20, 200, 10), (20, 200, 750), 60)
        seg = (full & (_x(shape) < 375)).astype(np.uint32) * 3
        seg[full & (_x(shape) >= 385)] = 9
        without_sheet = seg.copy()
        seg[:, :, 377:383] = 20  # thin glial sheet filling the gap
        records = classify_segments(seg, RES)
        assert [records[k].cell_type for k in (3, 9, 20)] == ["axon", "axon", "glia"]
        everything = _affinity((seg > 0).astype(np.uint8))
        out, report = correct_by_cell_type(seg, everything, resolution=RES, classification=records)
        assert report.merges_applied == 0
        assert report.abstentions == {"axon_merge_glia_obstruction": 1}
        np.testing.assert_array_equal(out, seg)
        # The same gap without the sheet is bridged, so the sheet is what blocked it.
        assert correct_by_cell_type(without_sheet, resolution=RES)[1].axon_merges_applied == 1

    def test_single_voxel_anisotropic_glia_plane_blocks_bridge(self):
        seg = np.zeros((40, 400, 1024), dtype=np.uint16)
        seg[19, 195:205, :507] = 1
        seg[20, 195:205, 518:] = 2
        seg[:, :, 509:516] = 3
        seg[15:26, 185:215, 509:516] = 0
        without_plane = seg.copy()
        seg[:, :, 512] = 3
        assert np.all(seg[:, :, 512] == 3)
        out, report = correct_by_cell_type(seg, resolution=RES)
        assert report.counts_by_class == {"axon": 2, "dendrite": 0, "glia": 1, "abstain": 0}
        assert report.merges_applied == 0
        assert report.abstentions == {"axon_merge_glia_obstruction": 1}
        np.testing.assert_array_equal(out, seg)
        # Positive control: removing the 1-voxel plane allows the bridge to merge.
        assert correct_by_cell_type(without_plane, resolution=RES)[1].axon_merges_applied == 1


# ------------------------------------------------------------------- edge cases


class TestEdgeCases:
    def test_input_is_never_modified(self):
        for seg, gt in (_bridged_axons(), _split_axon(), _detached_spine_head()):
            affinity = _affinity(gt)
            before, affinity_before = seg.copy(), affinity.copy()
            seg.setflags(write=False)
            affinity.setflags(write=False)
            out, report = correct_by_cell_type(seg, affinity, resolution=RES)
            assert report.cuts_applied + report.merges_applied == 1
            assert not np.shares_memory(out, seg)
            np.testing.assert_array_equal(seg, before)
            np.testing.assert_array_equal(affinity, affinity_before)

    def test_large_sparse_uint64_labels(self):
        seg, gt = _bridged_axons()
        big = np.uint64(2**62 + 12345)
        seg64 = (seg > 0).astype(np.uint64) * big
        out, report = correct_by_cell_type(seg64, _affinity(gt), resolution=RES)
        assert out.dtype == np.uint64
        assert np.unique(out).tolist() == [0, int(big), int(big) + 1]
        assert report.edits[0]["label"] == int(big)

        seg, truth = _detached_spine_head()
        table = np.zeros(12, dtype=np.uint64)
        table[4], table[11] = 2**61 + 7, 2**40 + 3
        out, report = correct_by_cell_type(table[seg], resolution=RES)
        np.testing.assert_array_equal(out, table[truth])
        assert report.edits[0]["kept_label"] == 2**61 + 7

    def test_new_labels_widen_a_full_dtype(self):
        seg, gt = _bridged_axons()
        for dtype, top, expected_dtype in (
            (np.uint8, 255, np.uint16),
            (np.uint16, 65535, np.uint32),
            (np.int64, np.iinfo(np.int64).max, np.uint64),
        ):
            full_seg = (seg > 0).astype(dtype) * dtype(top)
            out, report = correct_by_cell_type(full_seg, resolution=RES)
            assert report.cuts_applied == 1
            assert out.dtype == expected_dtype
            assert np.unique(out).tolist() == [0, int(top), int(top) + 1]
            assert _purity(out, gt) > 0.95

        # uint64 max raises OverflowError when a cut requires a fresh label above max.
        u64_max = np.uint64(np.iinfo(np.uint64).max)
        seg_u64 = np.where(seg > 0, u64_max, np.uint64(0))
        with pytest.raises(OverflowError):
            correct_by_cell_type(seg_u64, resolution=RES)

        # uint64 max succeeds cleanly when no fresh label is needed (e.g. merge).
        seg_sp, truth_sp = _detached_spine_head()
        seg_sp64 = np.where(seg_sp == 4, u64_max, seg_sp.astype(np.uint64))
        out_sp, rep_sp = correct_by_cell_type(seg_sp64, resolution=RES)
        assert rep_sp.dendrite_merges_applied == 1
        assert out_sp.dtype == np.uint64
        np.testing.assert_array_equal(out_sp, np.where(truth_sp == 4, u64_max, np.uint64(0)))

    def test_fortran_ordered_and_transposed_inputs_apply_edits(self):
        seg, gt = _bridged_axons()
        aff = _affinity(gt)
        f_seg = np.asfortranarray(seg)
        assert f_seg.flags.f_contiguous and not f_seg.flags.c_contiguous
        out_f, rep_f = correct_by_cell_type(f_seg, np.asfortranarray(aff), resolution=RES)
        assert rep_f.cuts_applied == 1
        assert not np.array_equal(out_f, seg)
        assert np.unique(out_f).tolist() == [0, 5, 6]
        assert _purity(out_f, gt) > 0.95

        # Transposed non-contiguous view of the same logical ZYX volume.
        t_seg = np.transpose(seg, (2, 1, 0)).copy().transpose(2, 1, 0)
        assert not t_seg.flags.c_contiguous
        out_t, rep_t = correct_by_cell_type(t_seg, resolution=RES)
        assert rep_t.cuts_applied == 1
        assert np.unique(out_t).tolist() == [0, 5, 6]
        assert _purity(out_t, gt) > 0.95

        # Fortran-ordered inputs also work for split merges and orphan merges.
        sp_seg, sp_full = _split_axon()
        out_sp, rep_sp = correct_by_cell_type(
            np.asfortranarray(sp_seg), np.asfortranarray(_affinity(sp_full)), resolution=RES
        )
        assert rep_sp.axon_merges_applied == 1 and np.unique(out_sp).tolist() == [0, 9]

        or_seg, or_truth = _detached_spine_head()
        out_or, rep_or = correct_by_cell_type(np.asfortranarray(or_seg), resolution=RES)
        assert rep_or.dendrite_merges_applied == 1
        np.testing.assert_array_equal(out_or, or_truth)

    def test_partial_classification_override_fails_closed(self):
        seg, _ = _detached_spine_head()
        records = classify_segments(seg, RES)
        # Omit orphan label 11 from override -> must fail closed (no merge).
        partial = {4: records[4]}
        out, report = correct_by_cell_type(seg, resolution=RES, classification=partial)
        assert report.merges_applied == 0
        np.testing.assert_array_equal(out, seg)

        # Unclassified dominant neighbor blocks orphan merge with unclassified reason.
        shaft = _tube(SHAFT_SHAPE, (20, 70, -20), (20, 70, 500), 300)
        seg2 = shaft.astype(np.uint32) * 4
        seg2[36:38, 10:190, 20:420] = 8
        orphan = np.zeros(SHAFT_SHAPE, dtype=bool)
        orphan[31:36, 60:120, 200:260] = True
        seg2[orphan & (seg2 == 0)] = 2
        recs2 = classify_segments(seg2, RES)
        partial2 = {4: recs2[4], 2: recs2[2]}  # omit label 8
        out2, rep2 = correct_by_cell_type(seg2, resolution=RES, classification=partial2)
        assert rep2.merges_applied == 0
        assert rep2.abstentions == {"orphan_dominant_neighbour_unclassified": 1}
        np.testing.assert_array_equal(out2, seg2)

    @pytest.mark.parametrize(
        "build", [_kissing_axons, _split_axon, _detached_spine_head], ids=lambda f: f.__name__
    )
    def test_affinity_conventions_give_identical_results(self, build):
        seg, gt = build()
        results = []
        for axes in ("zyx", "xyz"):
            for storage in ("destination", "source"):
                out, report = correct_by_cell_type(
                    seg,
                    _affinity(gt, 6, axes, storage),
                    resolution=RES,
                    affinity_axes=axes,
                    edge_storage=storage,
                )
                assert report.cuts_applied + report.merges_applied == 1
                results.append((out, _report_dict(report)))
        for out, report in results[1:]:
            np.testing.assert_array_equal(out, results[0][0])
            assert report == results[0][1]

    def test_affinity_axes_selects_the_channel_along_the_bridge(self):
        seg, full = _split_axon()
        affinity = _affinity(full, axes="xyz")
        affinity[1:] = 0  # keep only the x edges, stored first
        merged = correct_by_cell_type(seg, affinity, resolution=RES, affinity_axes="xyz")[1]
        assert merged.axon_merges_applied == 1
        misread = correct_by_cell_type(seg, affinity, resolution=RES, affinity_axes="zyx")[1]
        assert misread.merges_applied == 0
        assert misread.abstentions == {"axon_merge_low_affinity": 1}

    def test_edge_storage_selects_which_voxel_holds_the_edge(self):
        seg, _ = _split_axon(gap=0)  # the halves touch on one plane, x = 379 | 380
        affinity = np.zeros((3, *seg.shape), dtype=np.float32)
        affinity[2, :, :, 380] = 1  # destination storage: the edge 379-380 sits at 380
        kwargs = {"resolution": RES, "affinity_axes": "zyx"}
        merged = correct_by_cell_type(seg, affinity, edge_storage="destination", **kwargs)[1]
        assert merged.axon_merges_applied == 1
        misread = correct_by_cell_type(seg, affinity, edge_storage="source", **kwargs)[1]
        assert misread.merges_applied == 0
        shifted = np.roll(affinity, -1, axis=3)  # the same edge under source storage
        assert (
            correct_by_cell_type(seg, shifted, edge_storage="source", **kwargs)[
                1
            ].axon_merges_applied
            == 1
        )

    def test_uint8_affinity_is_scaled(self):
        seg, full = _split_axon()
        affinity = (_affinity(full) * 255).astype(np.uint8)
        report = correct_by_cell_type(seg, affinity, resolution=RES)[1]
        assert report.axon_merges_applied == 1
        assert report.edits[0]["affinity_unit"] == pytest.approx(1.0)

    def test_report_is_json_serializable(self):
        seg, gt = _bridged_axons()
        report = correct_by_cell_type(seg, _affinity(gt, 6), resolution=RES)[1]
        data = json.loads(json.dumps(report.to_dict()))
        assert set(data) == {
            "counts_by_class",
            "cuts_applied",
            "axon_merges_applied",
            "dendrite_merges_applied",
            "merges_applied",
            "abstentions",
            "edits",
            "timings_s",
        }
        assert set(data["counts_by_class"]) == set(CELL_TYPES)
        assert data["timings_s"]["total"] >= 0

    def test_rejects_bad_affinity_arguments(self):
        seg = np.ones((4, 8, 8), dtype=np.uint8)
        with pytest.raises(ValueError, match="affinity must be"):
            correct_by_cell_type(seg, np.zeros((2, 4, 8, 8), dtype=np.float32))
        with pytest.raises(ValueError, match="spatial shape"):
            correct_by_cell_type(seg, np.zeros((3, 4, 8, 9), dtype=np.float32))
        with pytest.raises(ValueError, match="affinity_axes"):
            correct_by_cell_type(seg, np.zeros((3, 4, 8, 8), np.float32), affinity_axes="yxz")
        with pytest.raises(ValueError, match="edge_storage"):
            correct_by_cell_type(seg, np.zeros((3, 4, 8, 8), np.float32), edge_storage="middle")
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_aff = np.full((3, 4, 8, 8), bad_val, dtype=np.float32)
            with pytest.raises(ValueError, match="finite"):
                correct_by_cell_type(seg, bad_aff)
        for out_of_range in (-0.1, 1.1):
            with pytest.raises(ValueError, match=r"\[0, 1\]"):
                correct_by_cell_type(seg, np.full((3, 4, 8, 8), out_of_range, dtype=np.float32))
        bad_dtypes: list[object] = [
            np.complex64,
            np.complex128,
            "timedelta64[ns]",
            np.bool_,
            np.int32,
        ]
        if np.dtype(np.longdouble) != np.dtype(np.float64):
            bad_dtypes.append(np.longdouble)
        for bad_dtype in bad_dtypes:
            bad_arr = np.zeros((3, 4, 8, 8), dtype=bad_dtype)
            with pytest.raises(TypeError, match="float16, float32, float64, or uint8"):
                correct_by_cell_type(seg, bad_arr)

        # Big-endian IEEE-754 float affinities are accepted without losing precision.
        be_aff = np.full((3, 4, 8, 8), 0.5, dtype=">f4")
        out_be, rep_be = correct_by_cell_type(seg, be_aff, resolution=RES)
        np.testing.assert_array_equal(out_be, seg)
        assert rep_be.edits == []

    def test_exact_uint8_rational_comparison_matches_all_byte_thresholds(self):
        from connectomics.decoding.morph_celltype_ec import _exact_mean_cmp

        for k in (1, 16, 51, 85, 102, 153, 170, 204, 254):
            arr = np.array([k, k, k], dtype=np.float64) / 255.0
            t = k / 255.0
            assert _exact_mean_cmp(arr, t) == 0
            assert _exact_mean_cmp(arr, float(np.nextafter(t, 0.0))) == 1
            assert _exact_mean_cmp(arr, float(np.nextafter(t, 1.0))) == -1
        assert _exact_mean_cmp(np.array([0, 0, 0, 204, 51], dtype=np.float64) / 255.0, 0.2) == 0
        assert _exact_mean_cmp(np.array([85, 85], dtype=np.float64) / 255.0, 1.0 / 3.0) == 0

    def test_orphan_affinity_fast_filter_has_no_gap_below_threshold(self):
        """Values right at threshold - 1e-9 must never slip between fast reject and exact check."""
        seg = np.zeros((20, 20, 36), dtype=np.int32)
        seg[4:12, 4:12, 4:12] = 2  # 8x8x8 compact orphan (64 contact faces at z/y/x boundary)
        seg[4:12, 4:12, 12:32] = 1  # touching dendrite
        res = (8.0, 8.0, 8.0)
        cls = classify_segments(seg, resolution=res)
        cls[1] = dataclasses.replace(cls[1], cell_type="dendrite")
        cls[2] = dataclasses.replace(cls[2], cell_type="abstain")
        cfg = CellTypeECConfig(
            orphan_min_affinity=0.5,
            orphan_min_contact_area_um2=0.0,
            orphan_max_contact_extent_um=1.0,
            orphan_max_extent_um=1.0,
        )
        for val in (0.4999999989999999, 0.499999999, 0.49999999900000003):
            # Test both unit-channel and distance-3-channel failures.
            aff_u = np.full((3, *seg.shape), val, dtype=np.float64)
            _, rep_u = correct_by_cell_type(
                seg, aff_u, resolution=res, classification=cls, config=cfg
            )
            assert rep_u.dendrite_merges_applied == 0
            assert rep_u.abstentions == {"orphan_low_affinity": 1}

            aff_l = np.full((6, *seg.shape), 1.0, dtype=np.float64)
            aff_l[3:] = val
            _, rep_l = correct_by_cell_type(
                seg, aff_l, resolution=res, classification=cls, config=cfg
            )
            assert rep_l.dendrite_merges_applied == 0
            assert rep_l.abstentions == {"orphan_low_affinity": 1}

        aff_ok = np.full((6, *seg.shape), 0.5, dtype=np.float64)
        _, rep_ok = correct_by_cell_type(
            seg, aff_ok, resolution=res, classification=cls, config=cfg
        )
        assert rep_ok.dendrite_merges_applied == 1

    def test_anisotropic_uint8_orphan_threshold_rejects_strictly_below_mean(self):
        """Mixed-axis uint8 orphan contacts strictly below threshold must abstain (no float rounding)."""
        seg = np.zeros((30, 24, 30), dtype=np.int32)
        # 12x12x12 orphan touching dendrite on 144 Z faces and 144 X faces.
        seg[4:16, 6:18, 4:16] = 2
        seg[16:26, 6:18, 4:16] = 1
        seg[4:16, 6:18, 16:26] = 1
        res = (4.4, 4.0, 4.1)
        cls = classify_segments(seg, resolution=res)
        cls[1] = dataclasses.replace(cls[1], cell_type="dendrite")
        cls[2] = dataclasses.replace(cls[2], cell_type="abstain")
        cfg = CellTypeECConfig(
            orphan_min_affinity=0.6,
            orphan_min_contact_area_um2=0.0,
            orphan_max_contact_extent_um=1.0,
            orphan_max_extent_um=1.0,
        )
        aff_u8 = np.zeros((3, *seg.shape), dtype=np.uint8)
        aff_u8[0] = 241  # Z faces (area 4.0 * 4.1)
        aff_u8[2] = 71  # X faces (area 4.4 * 4.0)
        out_u8, rep_u8 = correct_by_cell_type(
            seg, aff_u8, resolution=res, classification=cls, config=cfg
        )
        out_f64, rep_f64 = correct_by_cell_type(
            seg, aff_u8.astype(np.float64) / 255.0, resolution=res, classification=cls, config=cfg
        )
        assert rep_u8.dendrite_merges_applied == 0
        assert rep_u8.abstentions == {"orphan_low_affinity": 1}
        np.testing.assert_array_equal(out_u8, out_f64)
        assert rep_u8.abstentions == rep_f64.abstentions

        # Threshold one ULP above 0.5 must also reject exact 0.5 (never rounded to equality).
        aff_half = np.zeros((3, *seg.shape), dtype=np.uint8)
        aff_half[0, 16, 6:18, 4:10] = 0
        aff_half[0, 16, 6:18, 10:16] = 255
        aff_half[2, 4:10, 6:18, 16] = 0
        aff_half[2, 10:16, 6:18, 16] = 255
        cfg_hi = dataclasses.replace(cfg, orphan_min_affinity=float(np.nextafter(0.5, 1.0)))
        _, rep_hi = correct_by_cell_type(
            seg, aff_half, resolution=res, classification=cls, config=cfg_hi
        )
        assert rep_hi.dendrite_merges_applied == 0
        assert rep_hi.abstentions == {"orphan_low_affinity": 1}

    def test_core_voxel_depth_floor_is_invariant_to_float32_spacing_rounding(self):
        """A 4-voxel-thick orphan (max depth == 2 voxels) must get 0 core voxels at every spacing."""
        seg = np.zeros((24, 24, 30), dtype=np.uint8)
        seg[2:18, 2:22, 2:28] = 1
        seg[18:22, 8:16, 11:19] = 2  # thickness 4 along Z -> max depth exactly 2 voxels
        for sp in (6.25, 6.3, 6.3000003, 6.31, 6.4):
            rec = classify_segments(seg, resolution=(sp, sp, sp))
            assert rec[2].core_voxels == 0

        # Thickness 5 along Z (max depth 3 voxels > 2 voxels) consistently yields core voxels.
        seg5 = np.zeros((25, 24, 30), dtype=np.uint8)
        seg5[2:18, 2:22, 2:28] = 1
        seg5[18:23, 8:16, 11:19] = 2
        for sp in (6.25, 6.3, 6.3000003, 6.31, 6.4):
            rec5 = classify_segments(seg5, resolution=(sp, sp, sp))
            assert rec5[2].core_voxels > 0

    def test_box_moments_are_invariant_to_translation_and_empty_plane_padding(self):
        """Adding an empty Z plane past 32*1024*1024 voxels must not change orphan geometry or merges."""
        seg32 = np.zeros((32, 1024, 1024), dtype=np.uint8)
        # Two identical cylindrical dendrite-orphan pairs at even and odd in-plane origins.
        zz, yy = np.ogrid[:32, :1024]
        tube1 = (zz - 16) ** 2 + (yy - 115) ** 2 <= 12**2  # reaches y = 127
        seg32[:, :, 100:220] = np.where(tube1[:, :, None], 1, seg32[:, :, 100:220])
        seg32[13:20, 128:135, 156:163] = 3  # even Y/X origin (128, 156), touches y = 127
        tube2 = (zz - 16) ** 2 + (yy - 516) ** 2 <= 12**2  # reaches y = 528
        seg32[:, :, 501:621] = np.where(tube2[:, :, None], 2, seg32[:, :, 501:621])
        seg32[13:20, 529:536, 557:564] = 4  # odd Y/X origin (529, 557), touches y = 528

        seg33 = np.zeros((33, 1024, 1024), dtype=np.uint8)
        seg33[1:] = seg32

        res = (20.0, 20.0, 20.0)
        rec32 = classify_segments(seg32, resolution=res)
        rec33 = classify_segments(seg33, resolution=res)
        assert rec32[1].cell_type == "dendrite"
        assert rec32[2].cell_type == "dendrite"
        assert rec32[3].cell_type == "abstain"
        assert rec32[4].cell_type == "abstain"
        for label in (1, 2, 3, 4):
            assert rec32[label].fill == pytest.approx(rec33[label].fill, rel=0, abs=1e-12)
            assert rec32[label].elongation == pytest.approx(
                rec33[label].elongation, rel=0, abs=1e-12
            )
            assert rec32[label].flatness == pytest.approx(rec33[label].flatness, rel=0, abs=1e-12)
            assert rec32[label].extent_um == pytest.approx(rec33[label].extent_um, rel=0, abs=1e-12)
        assert rec33[3].fill == pytest.approx(rec33[4].fill, rel=0, abs=1e-12)
        _, rep32 = correct_by_cell_type(seg32, resolution=res, classification=rec32)
        _, rep33 = correct_by_cell_type(seg33, resolution=res, classification=rec33)
        assert rep32.dendrite_merges_applied == 2
        assert rep33.dendrite_merges_applied == 2

    def test_orphan_dominance_is_invariant_to_label_relabeling(self):
        """Relabeling an orphan's neighbours must never flip dominance merge decisions."""
        import itertools

        res = (8.0, 8.0, 8.0)
        # 8x8x8 orphan with three equal 64-face contacts on -Z, +Z, and +X.
        # Dendrite gets affinity 243/255; two other neighbours get 12/255 and 150/255
        # (243 / (243 + 12 + 150) == 243 / 405 == 0.6 exactly).
        base = np.zeros((28, 20, 28), dtype=np.int32)
        base[10:18, 6:14, 6:14] = 4  # orphan (512 voxels)
        base[0:10, 6:14, 6:14] = 1  # dendrite (640 voxels, 64 faces at z=9|10)
        base[18:26, 6:14, 6:14] = 2  # other neighbour A (64 faces at z=17|18)
        base[10:18, 6:14, 14:22] = 3  # other neighbour B (64 faces at x=13|14)

        aff_u8 = np.zeros((3, *base.shape), dtype=np.uint8)
        aff_u8[0, 10, 6:14, 6:14] = 243
        aff_u8[0, 18, 6:14, 6:14] = 12
        aff_u8[2, 10:18, 6:14, 14] = 150
        aff_f64 = aff_u8.astype(np.float64) / 255.0

        cfg = CellTypeECConfig(
            orphan_min_contact_dominance=0.6,
            orphan_min_contact_area_um2=0.0,
            orphan_max_contact_extent_um=1.0,
            orphan_max_extent_um=1.0,
        )
        for perm in itertools.permutations((1, 2, 3)):
            remap = {0: 0, 1: perm[0], 2: perm[1], 3: perm[2], 4: 4}
            seg = np.vectorize(remap.get, otypes=[np.int32])(base)
            cls = classify_segments(seg, resolution=res)
            cls[perm[0]] = dataclasses.replace(cls[perm[0]], cell_type="dendrite")
            cls[perm[1]] = dataclasses.replace(cls[perm[1]], cell_type="abstain")
            cls[perm[2]] = dataclasses.replace(cls[perm[2]], cell_type="abstain")
            cls[4] = dataclasses.replace(cls[4], cell_type="abstain")
            for aff in (aff_u8, aff_f64):
                _, rep = correct_by_cell_type(
                    seg, aff, resolution=res, classification=cls, config=cfg
                )
                assert rep.dendrite_merges_applied == 1
                assert rep.edits[0]["kept_label"] == perm[0]

            # One ULP above 0.6 must abstain identically for every permutation.
            cfg_hi = dataclasses.replace(
                cfg, orphan_min_contact_dominance=float(np.nextafter(0.6, 1.0))
            )
            _, rep_hi = correct_by_cell_type(
                seg, aff_u8, resolution=res, classification=cls, config=cfg_hi
            )
            assert rep_hi.dendrite_merges_applied == 0
            assert rep_hi.abstentions == {"orphan_low_dominance": 1}

    def test_orphan_contact_extent_is_invariant_to_translation(self):
        """Translating a dendrite + orphan along non-dyadic spacing must not flip contact extent."""
        res = (12.0, 6.4, 8.0)
        # 21x51x31 orphan touching dendrite across a 51x31 face (Y span = 50*6.4 = 320 nm,
        # X span = 30*8.0 = 240 nm -> exact diagonal contact extent = 400.0 nm).
        cfg = CellTypeECConfig(
            orphan_max_contact_extent_um=0.4,
            orphan_max_extent_um=1.0,
            orphan_max_elongation=3.0,
            orphan_max_flatness=3.0,
            orphan_max_aspect=5.0,
        )
        for dy in (0, 1, 2, 3, 5):
            seg = np.zeros((44, 70, 44), dtype=np.int32)
            seg[2:20, 4 + dy : 55 + dy, 4:35] = 1
            seg[20:41, 4 + dy : 55 + dy, 4:35] = 2
            cls = classify_segments(seg, resolution=res)
            cls[1] = dataclasses.replace(cls[1], cell_type="dendrite")
            cls[2] = dataclasses.replace(cls[2], cell_type="abstain")
            _, rep = correct_by_cell_type(seg, resolution=res, classification=cls, config=cfg)
            assert rep.dendrite_merges_applied == 1
            assert rep.edits[0]["contact_extent_um"] == 0.4

        # One voxel wider in Y (51*6.4 = 326.4 nm -> extent > 400 nm) must abstain at all shifts.
        for dy in (0, 1):
            seg_wide = np.zeros((44, 70, 44), dtype=np.int32)
            seg_wide[2:20, 4 + dy : 56 + dy, 4:35] = 1
            seg_wide[20:41, 4 + dy : 56 + dy, 4:35] = 2
            cls_w = classify_segments(seg_wide, resolution=res)
            cls_w[1] = dataclasses.replace(cls_w[1], cell_type="dendrite")
            cls_w[2] = dataclasses.replace(cls_w[2], cell_type="abstain")
            _, rep_w = correct_by_cell_type(
                seg_wide, resolution=res, classification=cls_w, config=cfg
            )
            assert rep_w.dendrite_merges_applied == 0
            assert rep_w.abstentions == {"orphan_extensive_contact": 1}

    def test_axon_cut_seed_extent_is_invariant_to_translation(self):
        """Translating a bridged axon at non-dyadic spacing must not flip seed extent."""
        res = (12.0, 6.4, 8.0)
        cfg = CellTypeECConfig(cut_core_radius_fraction=0.9)
        for dy in (0, 1, 2, 3, 5):
            seg = np.zeros((24, 110, 74), dtype=np.int32)
            # Two 18x96x31 blocks linked by a 3-voxel bridge; core Y/X spans give
            # exact 500.0 nm diagonal extent (50*6.4=320 nm? core spans 500 nm).
            seg[3:21, 4 + dy : 100 + dy, 3:34] = 1
            seg[3:21, 4 + dy : 100 + dy, 37:68] = 1
            seg[11:13, 51 + dy : 53 + dy, 34:37] = 1
            cls = classify_segments(seg, resolution=res)
            cls[1] = dataclasses.replace(cls[1], cell_type="axon")
            _, rep = correct_by_cell_type(seg, resolution=res, classification=cls, config=cfg)
            assert rep.cuts_applied == 1

    def test_classification_decisions_use_unrounded_measurements(self):
        """Eligibility and class thresholds compare full-precision values, not rounded strings."""
        seg = np.zeros((15, 16, 268), dtype=np.int32)
        z, y, x = np.indices(seg.shape)
        for i in range(2):
            seg[((z - 7) ** 2 + (y - 8) ** 2 <= 16) & (x >= 10 + 128 * i) & (x < 130 + 128 * i)] = (
                1 + i
            )
        res = (8.0, 8.0, 8.0)
        # 5,880 voxels * 512 nm^3 = 0.00301056 um^3 < 0.003011 (must NOT round up to qualify).
        mc = MorphCellTypeConfig(min_volume_um3=0.003011)
        recs = classify_segments(seg, resolution=res, config=mc)
        assert recs[1].volume_um3 == pytest.approx(5880 * 512 / 1e9, rel=0, abs=1e-12)
        assert recs[1].to_dict()["volume_um3"] == 0.003011
        assert recs[1].cell_type == "abstain" and recs[1].reason == "too_small"
        assert recs[2].cell_type == "abstain" and recs[2].reason == "too_small"
        _, rep = correct_by_cell_type(seg, resolution=res, config=CellTypeECConfig(morphology=mc))
        assert rep.merges_applied == 0

        mc_exact = MorphCellTypeConfig(min_volume_um3=5880 * 512 / 1e9)
        recs_ok = classify_segments(seg, resolution=res, config=mc_exact)
        assert recs_ok[1].cell_type == "axon" and recs_ok[2].cell_type == "axon"

        # NumPy scalar thresholds must normalize to Python float so float32/float16
        # values match float(val) identically and never overflow float16 arithmetic.
        th32 = np.float32(0.00301056)
        m_np = MorphCellTypeConfig(min_volume_um3=th32)
        m_py = MorphCellTypeConfig(min_volume_um3=float(th32))
        assert type(m_np.min_volume_um3) is float and m_np == m_py
        assert classify_segments(seg, resolution=res, config=m_np)[1].cell_type == "abstain"
        assert (
            correct_by_cell_type(seg, resolution=res, config=CellTypeECConfig(morphology=m_np))[
                1
            ].merges_applied
            == 0
        )

    def test_inclusive_orphan_volume_boundary_and_float16_threshold_normalization(self):
        """Orphan volume gating shares classification's volume formula and normalizes float16."""
        seg = np.zeros((24, 24, 34), dtype=np.int32)
        seg[4:14, 4:14, 4:14] = 2  # 1,000 voxels at 8 nm -> exact volume 0.000512 um^3
        seg[4:14, 4:14, 14:30] = 1  # dendrite (100 contact faces = 0.0064 um^2)
        res = (8.0, 8.0, 8.0)
        cls = classify_segments(seg, resolution=res)
        assert cls[2].volume_um3 == 0.000512
        cls[1] = dataclasses.replace(cls[1], cell_type="dendrite")
        cls[2] = dataclasses.replace(cls[2], cell_type="abstain")
        cfg = CellTypeECConfig(
            orphan_volume_range_um3=(0.0, cls[2].volume_um3),
            orphan_min_contact_area_um2=np.float16(0.002),
            orphan_max_contact_extent_um=1.0,
            orphan_max_extent_um=1.0,
        )
        assert type(cfg.orphan_min_contact_area_um2) is float
        assert cfg.orphan_volume_range_um3 == (0.0, 0.000512)
        _, rep = correct_by_cell_type(seg, resolution=res, classification=cls, config=cfg)
        assert rep.dendrite_merges_applied == 1

    def test_edt_and_scipy_backends_agree_on_distance_plateaus(self, monkeypatch):
        """edt and the SciPy fallback must agree on core voxels and calls across distance plateaus."""
        s = np.zeros((43, 43, 151), dtype=np.int32)
        zz, yy = np.ogrid[:43, :43]
        cyl = ((zz - 21) ** 2 + (yy - 21) ** 2) <= 19**2
        s[:, :, 10:140] = np.where(cyl[:, :, None], 1, 0)
        s[16:26, 16:26, 0:10] = 2

        for res in (
            (12.6, 12.6, 12.6),
            (12.8, 12.8, 12.8),
            (12.6, 8.4, 6.3),
            (30.0, 4.1, 4.1),
            (13.7, 9.3, 6.1),
        ):
            fast_cls = classify_segments(s, resolution=res)
            fast_out, fast_rep = correct_by_cell_type(s, resolution=res)
            monkeypatch.setitem(sys.modules, "edt", None)
            slow_cls = classify_segments(s, resolution=res)
            slow_out, slow_rep = correct_by_cell_type(s, resolution=res)
            monkeypatch.undo()
            assert slow_cls == fast_cls
            np.testing.assert_array_equal(slow_out, fast_out)
            assert slow_rep.merges_applied == fast_rep.merges_applied

        # Exact 200.0 nm radius dendrite at non-dyadic anisotropic (20, 5.2, 5.2) nm
        # and at 200/9 nm isotropic must stay >= 200.0 nm under both edt and SciPy.
        s200 = np.zeros((32, 82, 210), dtype=np.uint16)
        z2, y2 = np.ogrid[:32, :82]
        s200[((z2 - 12) * 20) ** 2 + ((y2 - 41) * 5.2) ** 2 < 200**2, :] = 1
        s200[22:26, 32:50, 96:114] = 2
        res200 = (20.0, 5.2, 5.2)
        fast_c = classify_segments(s200, resolution=res200)
        fast_o, fast_r = correct_by_cell_type(s200, resolution=res200)
        monkeypatch.setitem(sys.modules, "edt", None)
        slow_c = classify_segments(s200, resolution=res200)
        slow_o, slow_r = correct_by_cell_type(s200, resolution=res200)
        monkeypatch.undo()
        assert fast_c == slow_c
        assert fast_c[1].r_med_nm == 200.0 and fast_c[1].cell_type == "dendrite"
        assert fast_r.dendrite_merges_applied == 1 and slow_r.dendrite_merges_applied == 1
        np.testing.assert_array_equal(fast_o, slow_o)

        # Crossing the 2^24 scaled squared-distance bound by adding one empty Z plane
        # (including float32 halfway-point spacings like (u, u, 0.9*u)) must remain
        # bit-exact across both edt and SciPy backends.
        u = float(np.float32(200.0 / 9.0))
        seg32 = np.zeros((32, 23, 453), dtype=np.uint16)
        zb, yb = np.ogrid[:32, :23]
        seg32[(zb - 11) ** 2 + (yb - 11) ** 2 < 81, :] = 1
        seg32[20:25, 8:15, 223:230] = 2
        seg31 = seg32[:31]
        for res_bound in ((200.0 / 9.0, 200.0 / 9.0, 20.0), (u, u, 0.9 * u)):
            c31_fast = classify_segments(seg31, resolution=res_bound)
            o31_fast, r31_fast = correct_by_cell_type(seg31, resolution=res_bound)
            c32_fast = classify_segments(seg32, resolution=res_bound)
            o32_fast, r32_fast = correct_by_cell_type(seg32, resolution=res_bound)
            monkeypatch.setitem(sys.modules, "edt", None)
            c31_slow = classify_segments(seg31, resolution=res_bound)
            o31_slow, r31_slow = correct_by_cell_type(seg31, resolution=res_bound)
            c32_slow = classify_segments(seg32, resolution=res_bound)
            o32_slow, r32_slow = correct_by_cell_type(seg32, resolution=res_bound)
            monkeypatch.undo()
            assert c31_fast == c31_slow == c32_fast == c32_slow
            assert c32_fast[1].r_med_nm == 200.0 and c32_fast[1].cell_type == "dendrite"
            assert r31_fast.dendrite_merges_applied == 1 and r31_slow.dendrite_merges_applied == 1
            assert r32_fast.dendrite_merges_applied == 1 and r32_slow.dendrite_merges_applied == 1
            np.testing.assert_array_equal(o31_fast, o31_slow)
            np.testing.assert_array_equal(o32_fast, o32_slow)
            np.testing.assert_array_equal(o32_fast[:31], o31_fast)

        # Standard dyadic EM spacings still use the fast exact integer edtsq path.
        assert morph_celltype_mod._exact_edt_scale(
            np.array([30.0, 6.0, 6.0]), (100, 1024, 1024)
        ) == ((5.0, 1.0, 1.0), 36.0)
        assert morph_celltype_mod._exact_edt_scale(np.array([8.0, 8.0, 8.0]), (512, 512, 512)) == (
            (1.0, 1.0, 1.0),
            64.0,
        )

        s9 = np.zeros((23, 23, 20), dtype=np.int32)
        z9, y9 = np.ogrid[:23, :23]
        s9[(z9 - 11) ** 2 + (y9 - 11) ** 2 < 9**2, :] = 1
        sp9 = (200.0 / 9.0,) * 3
        fast_9 = classify_segments(s9, resolution=sp9)
        monkeypatch.setitem(sys.modules, "edt", None)
        slow_9 = classify_segments(s9, resolution=sp9)
        monkeypatch.undo()
        assert fast_9 == slow_9 and fast_9[1].r_med_nm == 200.0

    def test_neighboring_label_does_not_alter_core_voxels_or_classification(self):
        """Replacing background around a segment with another label must not change its cores or call."""
        z, y, x = np.indices((11, 11, 814))
        res = (120.0, 120.0, 72.0)
        tube = ((z - 5 - np.sin(2 * np.pi * x / 15)) ** 2 + (y - 5.25) ** 2 <= 1.7**2) & (x < 800)

        results = []
        for neighbor in (0, 2):
            seg = np.where(tube, 1, np.where(x < 730, neighbor, 0)).astype(np.uint16)
            seg[3:8, 3:8, 800:808] = 3
            rec = classify_segments(seg, res)[1]
            out, rep = correct_by_cell_type(seg, resolution=res)
            results.append((rec, out, rep))

        assert results[0][0] == results[1][0]
        assert results[0][0].cell_type == "abstain"
        assert results[0][2].merges_applied == 0 and results[1][2].merges_applied == 0
        np.testing.assert_array_equal(results[0][1] == 1, results[1][1] == 1)

    def test_axon_split_merge_is_invariant_to_axis_reflections(self):
        """Reversing X, Y, or Z must not shift tip centroids or flip axon split-merge calls."""
        z, y, x = np.ogrid[:15, :15, :912]
        tube = (z - 7) ** 2 + (y - 7) ** 2 <= 9
        res = (5.2, 5.2, 5.2)

        # Gap = 29 * 5.2 = 150.8 nm > 150.0 nm -> must abstain identically under all reflections.
        seg_far = np.where(tube, np.where(x < 443, 1, np.where(x >= 470, 2, 0)), 0).astype(np.uint8)
        for arr in (
            seg_far,
            seg_far[:, :, ::-1].copy(),
            seg_far[:, ::-1, :].copy(),
            seg_far[::-1, :, :].copy(),
        ):
            _, rep = correct_by_cell_type(arr, resolution=res)
            assert rep.counts_by_class["axon"] == 2
            assert rep.merges_applied == 0

        # One voxel closer (28 * 5.2 = 145.6 nm <= 150.0 nm) -> must merge under all reflections.
        seg_near = np.where(tube, np.where(x < 443, 1, np.where(x >= 469, 2, 0)), 0).astype(
            np.uint8
        )
        for arr in (
            seg_near,
            seg_near[:, :, ::-1].copy(),
            seg_near[:, ::-1, :].copy(),
            seg_near[::-1, :, :].copy(),
        ):
            _, rep = correct_by_cell_type(arr, resolution=res)
            assert rep.axon_merges_applied == 1
            assert rep.edits[0]["gap_nm"] == pytest.approx(145.6, abs=0.1)

    def test_thick_axon_tips_are_reflection_invariant(self):
        """Thick offset cylinders must yield reflection-invariant tip centroids and merge calls."""
        shape = (39, 49, 537)
        res = (8.0, 8.0, 8.0)
        z, y = np.ogrid[: shape[0], : shape[1]]
        m1 = (z - 19) ** 2 + (y - 19) ** 2 <= 15**2
        m2 = (z - 19) ** 2 + (y - 23) ** 2 <= 12**2

        for x2_start, expected_merges in ((277, 0), (276, 1)):
            seg = np.zeros(shape, dtype=np.uint16)
            seg[:, :, :260][m1] = 1
            seg[:, :, x2_start:][m2] = 2
            for arr in (
                seg,
                seg[:, :, ::-1].copy(),
                seg[:, ::-1, :].copy(),
                seg[::-1, :, :].copy(),
            ):
                _, rep = correct_by_cell_type(arr, resolution=res)
                assert rep.counts_by_class["axon"] == 2
                assert rep.axon_merges_applied == expected_merges
                if expected_merges:
                    assert rep.edits[0]["gap_nm"] == pytest.approx(147.5, abs=0.1)

    def test_axon_cut_affinity_interface_is_reflection_invariant(self):
        """Equidistant axon necks must snap symmetrically onto low-affinity membranes under reflection."""
        shape = (15, 31, 240)
        res = (10.0, 10.0, 10.0)
        seg = np.zeros(shape, dtype=np.uint16)
        z, y = np.ogrid[: shape[0], : shape[1]]
        seg[((z - 7) ** 2 + (y - 8) ** 2) <= 4**2] = 1
        seg[((z - 7) ** 2 + (y - 22) ** 2) <= 4**2] = 1
        seg[7, 12:19, 120] = 1

        aff = np.ones((3, *shape), dtype=np.float32)
        aff[1, 7, 15, 120] = 0.0
        aff_ry = np.ones((3, *shape), dtype=np.float32)
        aff_ry[1, 7, 16, 120] = 0.0

        for arr, a in (
            (seg, aff),
            (seg[:, ::-1, :].copy(), aff_ry),
            (seg[:, :, ::-1].copy(), aff[:, :, :, ::-1].copy()),
            (seg[::-1, :, :].copy(), aff[:, ::-1, :, :].copy()),
        ):
            _, rep = correct_by_cell_type(arr, affinity=a, resolution=res)
            assert rep.cuts_applied == 1
            assert rep.edits[0]["piece_voxels"] == [11763, 11762]
            assert rep.edits[0]["interfaces"][0]["affinity_unit"] == 0.0

        # 6-ch distance-3 affinity breaks ties when unit affinity is symmetric across the bridge.
        aff6 = np.ones((6, *shape), dtype=np.float32)
        aff6[1, 7, 15, 120] = 0.1
        aff6[1, 7, 16, 120] = 0.1
        aff6[4, 7, 16, 120] = 0.1
        aff6_ry = np.ones((6, *shape), dtype=np.float32)
        aff6_ry[1, 7, 15, 120] = 0.1
        aff6_ry[1, 7, 16, 120] = 0.1
        aff6_ry[4, 7, 17, 120] = 0.1
        for arr, a in ((seg, aff6), (seg[:, ::-1, :].copy(), aff6_ry)):
            _, rep = correct_by_cell_type(arr, affinity=a, resolution=res)
            assert rep.cuts_applied == 1
            assert rep.edits[0]["interfaces"][0]["affinity_long"] == pytest.approx(0.1)

    def test_bridge_tangency_obstruction_is_reflection_and_translation_invariant(self):
        """Obstacles tangent to the closed bridge capsule must obstruct identically under reflection/shift."""
        res = (8.1, 8.1, 8.1)

        def make_bridge(cy: int, obs_y: int) -> np.ndarray:
            arr: np.ndarray = np.zeros((15, 15, 830), dtype=np.uint16)
            z, y = np.ogrid[:15, :15]
            cyl = (z - 7) ** 2 + (y - cy) ** 2 <= 2**2
            arr[:, :, :410][cyl] = 1
            arr[:, :, 420:][cyl] = 2
            arr[7, obs_y, 414] = 3
            return arr

        base = make_bridge(7, 9)
        variants = (
            base,
            base[:, ::-1, :].copy(),
            base[:, :, ::-1].copy(),
            base[::-1, :, :].copy(),
            make_bridge(4, 2),
            make_bridge(3, 1),
        )
        for arr in variants:
            _, rep = correct_by_cell_type(arr, resolution=res)
            assert rep.merges_applied == 0
            assert rep.abstentions == {"axon_merge_obstructed": 1}

            cls = classify_segments(arr, resolution=res)
            cls[3] = dataclasses.replace(cls[3], cell_type="glia")
            _, rep_g = correct_by_cell_type(arr, resolution=res, classification=cls)
            assert rep_g.merges_applied == 0
            assert rep_g.abstentions == {"axon_merge_glia_obstruction": 1}

    def test_branched_hairpin_stub_tips_are_reflection_invariant(self):
        """Tied geodesic extrema on a hairpin with a short stub must not flip tips under reflection."""
        seg = np.zeros((15, 29, 460), dtype=np.uint8)
        z, y, x = np.ogrid[:15, :29, :460]
        seg[((z - 7) ** 2 + (y - 9) ** 2 <= 9) & (x <= 210)] = 1
        seg[((z - 7) ** 2 + (y - 18) ** 2 <= 9) & (x <= 200)] = 1
        seg[((z - 7) ** 2 + (x - 200) ** 2 <= 9) & (y >= 9) & (y <= 18)] = 1
        seg[((z - 7) ** 2 + (y - 9) ** 2 <= 9) & (x >= 216)] = 2

        for axis in (None, 2, 1, 0):
            arr = seg if axis is None else np.flip(seg, axis).copy()
            _, rep = correct_by_cell_type(arr, resolution=(10.0, 10.0, 10.0))
            assert rep.counts_by_class["axon"] == 2
            assert rep.axon_merges_applied == 0

    def test_axon_cut_exact_affinity_tie_is_reflection_invariant(self):
        """Competing neck interfaces with equal mean affinity must resolve by complete veto evidence."""
        shape = (15, 31, 240)
        res = (10.0, 10.0, 10.0)
        seg = np.zeros(shape, dtype=np.uint16)
        z, y = np.ogrid[: shape[0], : shape[1]]
        for cy in (8, 22):
            seg[(z - 7) ** 2 + (y - cy) ** 2 <= 16] = 1
        seg[7, 12:19, 120] = 1

        for reflected in (False, True):
            arr = seg[:, ::-1, :].copy() if reflected else seg
            aff = np.ones((6, *shape), dtype=np.float32)
            aff[1, 7, 16 if reflected else 15, 120] = 0.5
            aff[4, 7, 16:18, 120] = 0.5
            aff[4, 7, 16 if reflected else 17, 120] = 0.0
            _, rep = correct_by_cell_type(arr, affinity=aff, resolution=res)
            assert rep.cuts_applied == 1
            assert rep.edits[0]["interfaces"][0]["affinity_unit"] == pytest.approx(0.5)
            assert rep.edits[0]["interfaces"][0]["affinity_long"] == pytest.approx(0.5)

            aff_src = np.ones((6, *shape), dtype=np.float32)
            aff_src[1, 7, 15 if reflected else 14, 120] = 0.5
            aff_src[4, 7, 13:15, 120] = 0.5
            aff_src[4, 7, 13 if reflected else 14, 120] = 0.0
            _, rep_s = correct_by_cell_type(
                arr, affinity=aff_src, resolution=res, edge_storage="source"
            )
            assert rep_s.cuts_applied == 1

    def test_diagonal_bridge_affinity_is_reflection_invariant(self):
        """45-degree diagonal bridges must evaluate all tied dominant axes under reflection."""
        z, y, x = np.ogrid[:15, :360, :360]
        tube = 2 * (z - 7) ** 2 + (y - x) ** 2 <= 32
        seg = np.where(tube, np.where(x + y <= 351, 1, np.where(x + y >= 369, 2, 0)), 0).astype(
            np.uint8
        )
        res = (8.0, 8.0, 8.0)

        for axis in (None, 2, 1, 0):
            arr = seg if axis is None else np.flip(seg, axis).copy()
            aff = np.full((3, *seg.shape), 255, dtype=np.uint8)
            aff[1, :, 1:, :][arr[:, 1:, :] != arr[:, :-1, :]] = 0
            _, rep = correct_by_cell_type(arr, affinity=aff, resolution=res)
            assert rep.axon_merges_applied == 0
            assert rep.abstentions == {"axon_merge_low_affinity": 1}

            aff_ok = np.full((3, *seg.shape), 255, dtype=np.uint8)
            _, rep_ok = correct_by_cell_type(arr, affinity=aff_ok, resolution=res)
            assert rep_ok.axon_merges_applied == 1

    def test_box_sides_covariance_is_bit_invariant_under_reflections(self):
        """Centered canonical covariance must yield bit-identical elongation across axis flips."""
        seg = np.zeros((15, 21, 460), dtype=np.uint8)
        z, y, x = np.ogrid[:15, :21, :460]
        cyl = (z - 7) ** 2 + (y - 9) ** 2 <= 16
        seg[cyl & (x < 210)] = 1
        seg[cyl & (x >= 218)] = 2
        seg[7, 5, 100] = 0
        res = (10.0, 10.0, 10.0)

        base_elong = classify_segments(seg, resolution=res)[1].elongation
        mcfg = MorphCellTypeConfig(glia_min_flatness=1.0, glia_max_slab_elongation=base_elong)
        ecfg = CellTypeECConfig(morphology=mcfg)
        for axis in (None, 2, 1, 0):
            arr = seg if axis is None else np.flip(seg, axis).copy()
            cls = classify_segments(arr, resolution=res, config=mcfg)
            _, rep = correct_by_cell_type(arr, resolution=res, config=ecfg)
            assert cls[1].elongation == base_elong
            assert cls[1].cell_type == "glia"
            assert rep.merges_applied == 0

    def test_three_core_t_junction_cut_is_reflection_invariant_and_respects_veto(self):
        """Three-core tie zones must separate all 3 tubes symmetrically and never bypass affinity vetoes."""
        seg = np.zeros((31, 31, 240), dtype=np.uint8)
        z, y = np.ogrid[:31, :31]
        for cz, cy in ((15, 8), (15, 22), (8, 15)):
            seg[(z - cz) ** 2 + (y - cy) ** 2 <= 16] = 1
        seg[15, 12:19, 120] = 1
        seg[12:16, 15, 120] = 1
        res = (10.0, 10.0, 10.0)

        ref_part = None
        for axes in ((), (0,), (1,), (2,), (0, 1), (0, 1, 2)):
            arr = np.flip(seg, axes).copy() if axes else seg
            out, rep = correct_by_cell_type(arr, resolution=res)
            back = np.flip(out, axes) if axes else out
            assert rep.cuts_applied == 2
            l1, l2, l3 = int(back[15, 8, 120]), int(back[15, 22, 120]), int(back[8, 15, 120])
            assert len({l1, l2, l3}) == 3
            canon = np.where(back == l1, 1, np.where(back == l2, 2, np.where(back == l3, 3, 0)))
            if ref_part is None:
                ref_part = canon
            else:
                np.testing.assert_array_equal(canon, ref_part)

        # Affinity veto case: final cut must match actual crossing faces with zero veto bypass.
        aff = np.ones((3, *seg.shape), dtype=np.float32)
        aff[1, 15, 14, 120] = 0.0
        aff[1, 15, 17, 120] = 0.0
        aff[0, 15, 15, 120] = 0.0
        cfg_v = CellTypeECConfig(cut_veto_affinity=0.5)
        out_v, rep_v = correct_by_cell_type(seg, affinity=aff, resolution=res, config=cfg_v)
        assert rep_v.cuts_applied == 1
        iface = rep_v.edits[0]["interfaces"][0]
        assert iface["interface_area_um2"] == pytest.approx(0.0001)
        assert iface["affinity_unit"] == 0.0
        actual_faces = int(
            ((out_v[:-1] != out_v[1:]) & (out_v[:-1] > 0) & (out_v[1:] > 0)).sum()
            + ((out_v[:, :-1] != out_v[:, 1:]) & (out_v[:, :-1] > 0) & (out_v[:, 1:] > 0)).sum()
            + (
                (out_v[:, :, :-1] != out_v[:, :, 1:])
                & (out_v[:, :, :-1] > 0)
                & (out_v[:, :, 1:] > 0)
            ).sum()
        )
        assert actual_faces == 1

    def test_curved_tip_gap_threshold_is_bit_invariant_under_reflections(self):
        """Curved sinusoidal axon tips must produce bit-identical gaps across all axis reflections."""
        z, y, x = np.ogrid[:15, :35, :440]
        tube = (z - 7) ** 2 + (y - 17 - np.rint(2 * np.sin((x - 220) / 27))) ** 2 <= 9
        seg = np.where(tube, np.where(x < 216, 1, np.where(x >= 224, 2, 0)), 0).astype(np.uint8)

        for res, cfg in (
            ((16.0173086647501,) * 3, CellTypeECConfig()),
            ((10.0,) * 3, CellTypeECConfig(split_max_gap_um=0.09551444018118165)),
        ):
            merges = {
                correct_by_cell_type(
                    np.flip(seg, axes).copy() if axes else seg, resolution=res, config=cfg
                )[1].axon_merges_applied
                for axes in ((), (2,), (1,), (1, 2))
            }
            assert len(merges) == 1

    def test_border_surface_fraction_is_bit_invariant_under_reflections(self):
        """Opposing clipped boundary faces must sum in integer arithmetic for exact reflection parity."""
        z, y, x = np.ogrid[:12, :31, :240]
        seg = (
            ((z - 4) ** 2 + np.minimum((y - 8) ** 2, (y - 22) ** 2) <= 16) & ((x > 0) | (y <= 8))
        ).astype(np.uint8)
        seg[4, 12:19, 120] = 1
        res = (12.3, 9.7, 9.2)
        base_bsf = classify_segments(seg, res)[1].border_surface_fraction
        mc = MorphCellTypeConfig(border_stub_min_fraction=base_bsf)
        ec = CellTypeECConfig(morphology=mc)

        for axes in ((), (2,), (1,), (0,)):
            arr = np.flip(seg, axes).copy() if axes else seg
            rec = classify_segments(arr, res, mc)[1]
            _, rep = correct_by_cell_type(arr, resolution=res, config=ec)
            assert rec.border_surface_fraction == base_bsf
            assert rec.cell_type == "abstain"
            assert rep.cuts_applied == 0

    def test_interacting_tie_zones_cut_identically_across_reflections(self):
        """Interacting tie zones on an asymmetric 3-tube junction must cut identically across all flips."""
        seg = np.zeros((31, 31, 240), dtype=np.uint8)
        z, y = np.ogrid[:31, :31]
        for cz, cy in ((8, 15), (22, 15), (15, 8)):
            seg[(z - cz) ** 2 + (y - cy) ** 2 <= 16] = 1
        seg[12:19, 15, 120] = 1
        seg[15, 12:16, 120] = 1
        seg[8, 8:16, 10] = 1
        seg[8:16, 8, 10] = 1
        res = (10.0, 10.0, 10.0)

        ref_part = None
        for axes in ((), (0,), (1,), (2,), (0, 1), (0, 1, 2)):
            arr = np.flip(seg, axes).copy() if axes else seg
            out, rep = correct_by_cell_type(arr, resolution=res)
            back = np.flip(out, axes) if axes else out
            l1, l2, l3 = int(back[8, 15, 120]), int(back[22, 15, 120]), int(back[15, 8, 120])
            assert rep.cuts_applied == 2 and len({l1, l2, l3}) == 3
            canon = np.where(back == l1, 1, np.where(back == l2, 2, np.where(back == l3, 3, 0)))
            if ref_part is None:
                ref_part = canon
            else:
                np.testing.assert_array_equal(canon, ref_part)

        aff = np.zeros((3, *seg.shape), dtype=np.float32)
        aff[:, :, :, 10] = 1.0
        for axes in ((), (0,)):
            arr = np.flip(seg, axes).copy() if axes else seg
            a_ref = aff.copy()
            for ax in axes:
                a_ref = np.flip(a_ref, axis=ax + 1).copy()
                ch = a_ref[ax].copy()
                a_ref[ax] = 0.0
                sl_d, sl_s = [slice(None)] * 3, [slice(None)] * 3
                sl_d[ax], sl_s[ax] = slice(1, None), slice(0, -1)
                a_ref[ax][tuple(sl_d)] = ch[tuple(sl_s)]
            out_a, rep_a = correct_by_cell_type(arr, affinity=a_ref, resolution=res)
            back_a = np.flip(out_a, axes) if axes else out_a
            assert rep_a.cuts_applied == 2
            assert (
                len({int(back_a[8, 15, 120]), int(back_a[22, 15, 120]), int(back_a[15, 8, 120])})
                == 3
            )

    def test_equal_size_cut_pieces_preserve_detached_component_ownership(self):
        """Equal-sized cut pieces must assign the original label consistently to the closer detached part."""
        z, y, x = np.ogrid[:17, :30, :360]
        a = (z - 8) ** 2 + (y - 8) ** 2 <= 16
        b = (z - 8) ** 2 + (y - 21) ** 2 <= 16
        seg = (((a | b) & (x < 240)) | (a & (x > 240))).astype(np.uint8)
        seg[8, 12:18, 120] = 1
        res = (10.0, 10.0, 10.0)

        ref_out = None
        for axes in ((), (0,), (1,), (2,), (0, 1), (0, 1, 2)):
            arr = np.flip(seg, axes).copy() if axes else seg
            out, rep = correct_by_cell_type(arr, resolution=res)
            back = np.flip(out, axes) if axes else out
            assert rep.cuts_applied == 1
            assert int(back[8, 8, 120]) == int(back[8, 8, 300]) == 1
            assert int(back[8, 21, 120]) == 2
            if ref_out is None:
                ref_out = back
            else:
                np.testing.assert_array_equal(back, ref_out)

    def test_large_combination_tie_zone_fallback_is_reflection_invariant(self):
        """Joint tie-zone fallback (>64 combos) must find the same optimal cut across reflections."""
        seg = np.zeros((31, 31, 240), dtype=np.uint8)
        z, y = np.ogrid[:31, :31]
        for cz, cy in ((15, 8), (15, 22), (8, 15)):
            seg[(z - cz) ** 2 + (y - cy) ** 2 <= 16] = 1
        for x in (30, 50, 70, 120):
            seg[15, 12:19, x] = 1
            seg[12:16, 15, x] = 1
        seg[8:16, 8, 10] = 1
        seg[8:16, 22, 10] = 1
        seg[8, 8:23, 10] = 1

        aff = np.full((3, *seg.shape), 0.87, dtype=np.float32)
        aff[:, :, :, 10] = 1.0
        res = (10.0, 10.0, 10.0)

        ref_part = None
        for axes in ((), (0,), (1,), (0, 1)):
            arr = np.flip(seg, axes).copy() if axes else seg
            out, rep = correct_by_cell_type(arr, affinity=aff, resolution=res)
            back = np.flip(out, axes) if axes else out
            labs = [int(back[cz, cy, 120]) for cz, cy in ((15, 8), (15, 22), (8, 15))]
            assert rep.cuts_applied == 2 and len(set(labs)) == 3
            canon = np.where(
                back == labs[0], 1, np.where(back == labs[1], 2, np.where(back == labs[2], 3, 0))
            )
            if ref_part is None:
                ref_part = canon
            else:
                np.testing.assert_array_equal(canon, ref_part)

    def test_equidistant_bridge_voxel_preserves_detached_component_ownership(self):
        """An equidistant bridge voxel must still pair the original label with its detached continuation."""
        z, y, x = np.ogrid[:17, :30, :360]
        a = (z - 8) ** 2 + (y - 8) ** 2 <= 16
        b = (z - 8) ** 2 + (y - 22) ** 2 <= 16
        seg = (((a | b) & (x < 240)) | (a & (x > 240))).astype(np.uint8)
        seg[8, 12:19, 120] = 1
        res = (10.0, 10.0, 10.0)

        for aff in (None, np.zeros((3, *seg.shape), dtype=np.float32)):
            ref_out = None
            for axes in ((), (1,), (0, 1)):
                arr = np.flip(seg, axes).copy() if axes else seg
                out, rep = correct_by_cell_type(arr, affinity=aff, resolution=res)
                back = np.flip(out, axes) if axes else out
                assert rep.cuts_applied == 1
                assert int(back[8, 8, 120]) == int(back[8, 8, 300]) == 1
                assert int(back[8, 22, 120]) == 2
                if ref_out is None:
                    ref_out = back
                else:
                    np.testing.assert_array_equal(back, ref_out)

    def test_symmetric_large_class_combination_tie_abstains_consistently(self):
        """Intrinsically symmetric >64-class-combo alternatives must abstain instead of flipping tubes."""
        seg = np.zeros((31, 31, 240), dtype=np.uint8)
        z, y = np.ogrid[:31, :31]
        for cz, cy in ((15, 8), (15, 22), (8, 15)):
            seg[(z - cz) ** 2 + (y - cy) ** 2 <= 16] = 1
        aff = np.full((3, *seg.shape), 0.87, dtype=np.float32)
        for x, value in zip((30, 50, 70, 120), (0.84, 0.85, 0.86, 0.98)):
            seg[15, 12:19, x] = 1
            seg[12:16, 15, x] = 1
            aff[:, :, :, x] = value
        seg[8:16, 8, 10] = 1
        seg[8:16, 22, 10] = 1
        seg[8, 8:23, 10] = 1
        aff[:, :, :, 10] = 1.0
        seg[15, 12:19, 150] = 1
        aff[:, :, :, 150] = 0.5
        res = (10.0, 10.0, 10.0)

        for axes in ((), (1,), (0,), (0, 1)):
            arr = np.flip(seg, axes).copy() if axes else seg
            out, rep = correct_by_cell_type(arr, affinity=aff, resolution=res)
            assert rep.cuts_applied == 0
            assert rep.abstentions.get("cut_ambiguous_junction") == 1
            np.testing.assert_array_equal(out, arr)

    def test_curved_detached_continuation_and_symmetric_detached_abstention(self):
        """Proximity distribution resolves curved continuations; truly symmetric detached blocks abstain."""
        z, y, x = np.ogrid[:17, :30, :360]
        a = (z - 8) ** 2 + (y - 8) ** 2 <= 16
        b = (z - 8) ** 2 + (y - 22) ** 2 <= 16
        seg = ((a | b) & (x < 240)).astype(np.uint8)
        seg[8, 12:19, 120] = 1
        cy = 15 + np.rint((x - 300) * 7 / 59)
        seg[:, :, 241:] = (z - 8) ** 2 + (y - cy[:, :, 241:]) ** 2 <= 16
        seg[8, 8:23, 241] = 1
        seg[8, 8:23, 359] = 1
        res = (10.0, 10.0, 10.0)

        for aff in (None, np.zeros((3, *seg.shape), dtype=np.float32)):
            ref_out = None
            for axes in ((), (1,), (0, 1)):
                arr = np.flip(seg, axes).copy() if axes else seg
                out, rep = correct_by_cell_type(arr, affinity=aff, resolution=res)
                back = np.flip(out, axes) if axes else out
                assert rep.cuts_applied == 1
                assert int(back[8, 8, 120]) == int(back[8, 8, 242]) == 1
                assert int(back[8, 22, 120]) == 2
                if ref_out is None:
                    ref_out = back
                else:
                    np.testing.assert_array_equal(back, ref_out)

        # Intrinsically Y-symmetric detached block cannot be attributed unambiguously -> abstain.
        seg_sym = ((a | b) & (x < 240)).astype(np.uint8)
        seg_sym[8, 12:19, 120] = 1
        seg_sym[4:13, 12:19, 250:310] = 1
        for axes in ((), (1,)):
            arr = np.flip(seg_sym, axes).copy() if axes else seg_sym
            out_s, rep_s = correct_by_cell_type(arr, resolution=res)
            assert rep_s.cuts_applied == 0
            assert rep_s.abstentions.get("cut_ambiguous_junction") == 1
            np.testing.assert_array_equal(out_s, arr)

    def test_five_core_symmetric_junction_abstains_consistently(self):
        """Five-core symmetric junctions (>64 class combos) must expand seeds symmetrically and abstain."""
        seg = np.zeros((31, 31, 255), dtype=np.uint8)
        z, y = np.ogrid[:31, :31]
        for cz, cy, x0 in (
            (15, 15, 55),
            (22, 8, 105),
            (22, 22, 105),
            (8, 8, 5),
            (8, 22, 5),
        ):
            seg[(z - cz) ** 2 + (y - cy) ** 2 <= 9, x0 : x0 + 145] = 1
        seg[8, 8:23, 100] = seg[8:16, 15, 100] = 1
        seg[15:23, 8, 130] = seg[15:23, 22, 130] = seg[15, 8:23, 130] = 1
        for x in (140, 150, 160, 170):
            seg[22, 8:23, x] = seg[15:23, 15, x] = 1
        seg[22, 8:23, 180] = 1

        aff = np.full((3, *seg.shape), 0.87, dtype=np.float32)
        aff[..., [100, 130, 140, 150, 160, 170, 180]] = [0.1, 1.0, 0.84, 0.85, 0.86, 0.98, 0.5]
        res = (10.0, 10.0, 10.0)

        for axes in ((), (1,), (0,), (0, 1)):
            arr = np.flip(seg, axes).copy() if axes else seg
            out, rep = correct_by_cell_type(arr, affinity=aff, resolution=res)
            assert rep.cuts_applied == 0
            assert rep.abstentions.get("cut_ambiguous_junction") == 1
            np.testing.assert_array_equal(out, arr)

    def test_six_core_attached_branch_ambiguity_abstains_consistently(self):
        """Non-pure-plane tie zones (e.g. an attached branch) with tied-best owners must abstain."""
        seg = np.zeros((70, 85, 280), dtype=np.uint8)
        z, y = np.ogrid[:70, :85]
        for i, x0 in enumerate((5, 85, 165, 165, 85, 5)):
            cz = 20 if i in (1, 4) else 6
            seg[(z - cz) ** 2 + (y - 7 - 14 * i) ** 2 <= 9, x0 : x0 + 110] = 1
        aff = np.zeros((3, *seg.shape), dtype=np.float32)
        for i, x in enumerate((95, 175, 215, 175, 95)):
            for t in (x, x + 10):
                seg[6, 7 + 14 * i : 22 + 14 * i, t] = 1
                if i != 2:
                    seg[6:21, 21 if i < 2 else 63, t] = 1
                aff[..., t] = 0.1 if t == x else 0.15
        seg[6:20, 42, 215] = 1
        y2, x2 = np.ogrid[:85, :280]
        seg[20:65, (y2 - 42) ** 2 + (x2 - 215) ** 2 <= 16] = 1
        res = (10.0, 10.0, 10.0)

        seg_asym = seg.copy()
        seg_asym[4:9, 5:10, 4] = 1
        for base in (seg, seg_asym):
            for axes in ((), (1,)):
                arr = np.flip(base, axes).copy() if axes else base
                out, rep = correct_by_cell_type(arr, affinity=aff, resolution=res)
                assert rep.cuts_applied == 0
                assert rep.abstentions.get("cut_ambiguous_junction") == 1
                np.testing.assert_array_equal(out, arr)

    def test_unequal_rank_cores_do_not_bypass_tie_resolution(self):
        """Compensated affinity between differently-ranked cores must stay reflection-invariant."""
        from connectomics.decoding.graph import run_decode_graph
        from connectomics.decoding.pipeline import apply_decode_pipeline

        z, y, x = np.ogrid[:70, :73, :235]
        res = (10.0, 10.0, 10.0)
        for kind in ("branch", "stub", "slab"):
            seg = np.zeros((70, 73, 235), dtype=np.uint8)
            for cy in (18, 54):
                seg[((z - 7) ** 2 + (y - cy) ** 2 <= 9) & (x >= 5)] = 1
            seg[5:10, 16:21, 4] = 1
            seg[7, 18:55, 115] = 1
            if kind == "branch":
                seg[7:20, 36, 115] = 1
                seg[20:65, (y[0] - 36) ** 2 + (x[0] - 115) ** 2 <= 16] = 1
            elif kind == "stub":
                seg[7:10, 36, 115] = 1
            else:
                seg[7:23, 36, 115] = 1
                seg[23:40, 34:39, 107:124] = 1

            for eps in (1e-7, 2e-7, 1.0 / 1_800_000.0, 1e-12):
                aff = np.zeros((3, *seg.shape), dtype=np.float32)
                aff[1, 7, 23, 115] = eps
                aff_flip = np.zeros_like(aff)
                aff_flip[1, 7, 50, 115] = aff[1, 7, 23, 115]

                p, r_p = correct_by_cell_type(seg, affinity=aff, resolution=res)
                q, r_q = correct_by_cell_type(
                    seg[:, ::-1].copy(), affinity=aff_flip, resolution=res
                )
                q = q[:, ::-1]
                assert r_p.cuts_applied == r_q.cuts_applied == 1
                assert np.count_nonzero((p == p[7, 18, 115]) != (q == q[7, 18, 115])) == 0
                if kind == "branch" and eps >= 1e-7:
                    # Strictly nearer first tube must own the branch (not swallowed by tie tol).
                    assert int(p[40, 36, 115]) == int(p[7, 18, 115])
                if kind == "branch" and eps == 1.0 / 1_800_000.0:
                    kw = {"resolution": res, "affinity": aff}
                    pipe = apply_decode_pipeline(
                        seg[None], [{"name": "correct_by_cell_type", "kwargs": kw}]
                    )
                    graph = run_decode_graph(
                        seg[None],
                        {
                            "nodes": [
                                {
                                    "name": "ec",
                                    "op": "correct_by_cell_type",
                                    "inputs": ["raw"],
                                    "kwargs": kw,
                                }
                            ],
                            "output": "ec",
                        },
                    )
                    np.testing.assert_array_equal(pipe, p[None])
                    np.testing.assert_array_equal(graph, p[None])

    def test_adjoining_mixed_candidate_tie_zones_preserve_admissibility_and_axis_invariance(self):
        """Adjoining tie zones with distinct candidate sets must keep per-voxel admissibility."""
        seg = np.zeros((75, 31, 240), dtype=np.uint8)
        z, y = np.ogrid[:75, :31]
        for cz, cy in ((15, 8), (15, 22), (8, 15)):
            seg[(z - cz) ** 2 + (y - cy) ** 2 <= 16] = 1
        seg[15, 8:23, 115] = 1
        seg[15, 8:16, 116] = 1
        seg[15, 15:23, 117] = 1
        seg[8:16, 15, 116:118] = 1
        seg[15:26, 15, 115] = 1
        y2, x2 = np.ogrid[:31, :240]
        seg[26:71, (y2 - 15) ** 2 + (x2 - 115) ** 2 <= 9] = 1
        res = (10.0, 10.0, 10.0)

        for fill in (None, 0.0, 0.5):
            aff = None if fill is None else np.full((3, *seg.shape), fill, dtype=np.float32)
            p, r_p = correct_by_cell_type(seg, affinity=aff, resolution=res)
            assert r_p.cuts_applied == 2
            # Branch at (42, 15, 115) is equidistant only to Left/Right, never Upper.
            assert int(p[42, 15, 115]) == int(p[15, 8, 115])
            assert int(p[42, 15, 115]) != int(p[8, 15, 115])

            seg_sw = seg.swapaxes(0, 1).copy()
            aff_sw = None if fill is None else np.full((3, *seg_sw.shape), fill, dtype=np.float32)
            q, r_q = correct_by_cell_type(seg_sw, affinity=aff_sw, resolution=res)
            q = q.swapaxes(0, 1)
            assert r_q.cuts_applied == 2
            for cz, cy in ((15, 8), (15, 22), (8, 15)):
                np.testing.assert_array_equal(p == p[cz, cy, 115], q == q[cz, cy, 115])

        # Symmetric bridges centered at x=117 (0..234) around the branch must abstain cleanly.
        seg_sym = np.zeros((75, 31, 235), dtype=np.uint8)
        for cz, cy in ((15, 8), (15, 22), (8, 15)):
            seg_sym[(z - cz) ** 2 + (y - cy) ** 2 <= 16] = 1
        seg_sym[15, 8:23, 117] = 1
        seg_sym[15, 8:16, 116] = 1
        seg_sym[15, 15:23, 118] = 1
        seg_sym[8:16, 15, 116] = 1
        seg_sym[8:16, 15, 118] = 1
        seg_sym[15:26, 15, 117] = 1
        y3, x3 = np.ogrid[:31, :235]
        seg_sym[26:71, (y3 - 15) ** 2 + (x3 - 117) ** 2 <= 9] = 1
        for arr in (seg_sym, seg_sym.swapaxes(0, 1).copy()):
            out_s, rep_s = correct_by_cell_type(arr, resolution=res)
            assert rep_s.cuts_applied == 0
            assert rep_s.abstentions.get("cut_ambiguous_junction") == 1
            np.testing.assert_array_equal(out_s, arr)

    def test_adjacent_mixed_tie_zones_never_produce_disconnected_pieces(self):
        """Joint tie-zone resolution must reject assignments that disconnect a piece from its core."""
        from scipy.ndimage import label as cc_label

        seg = np.zeros((40, 40, 240), dtype=np.uint8)
        z, y, x = np.ogrid[:40, :40, :240]
        for cz, cy, x0 in ((18, 6, 15), (6, 18, 0), (18, 32, 3), (30, 20, 7)):
            seg[((z - cz) ** 2 + (y - cy) ** 2 <= 9) & (x >= x0)] = 1
        seg[18, 6:33, 115] = 1
        seg[6:19, 18, 115] = 1
        seg[18:31, 20, 115] = 1
        seg[18, 19, 115:125] = 1
        seg[16:21, 19, 125:145] = 1
        seg[18:31, 6, 50] = 1
        seg[30, 6:21, 50] = 1
        res = (10.0, 10.0, 10.0)
        rec = classify_segments(seg, resolution=res)[1]

        aff = np.zeros((3, *seg.shape), dtype=np.float32)
        aff[1, 18, 12, 115] = 0.95
        aff[0, 18, 18, 115] = 0.95
        aff[1, 18, 27, 115] = 0.95
        aff[0, 21, 20, 115] = 0.95
        aff[1, 18, 19, 115] = 0.95
        aff[1, 18, 20, 115] = 0.95

        out, rep = correct_by_cell_type(
            seg,
            affinity=aff,
            resolution=res,
            classification={1: dataclasses.replace(rec, cell_type="axon")},
        )
        assert rep.cuts_applied == 2
        assert rep.abstentions.get("cut_affinity_veto") == 1
        for lab in np.unique(out[out > 0]):
            _, ncc = cc_label(out == lab)
            assert ncc == 1

    def test_hollow_terminal_cannot_bridge_across_separating_glia_without_affinity(self):
        """Geometry-only axon merge must validate anchored 6-connected bridge reachability."""
        from connectomics.decoding.graph import run_decode_graph
        from connectomics.decoding.pipeline import apply_decode_pipeline

        res = (10.0, 10.0, 10.0)
        z, y, x = np.ogrid[:25, :200, :490]
        d = np.maximum(np.abs(z - 12), np.abs(y - 100))
        r = np.hypot(z - 12, y - 100)
        seg = np.zeros((25, 200, 490), dtype=np.uint8)
        seg[(r <= 5) & (x < 240)] = 1
        seg[(r <= 5) & (x >= 246)] = 2
        seg[(d == 5) & (x >= 225) & (x < 240)] = 1
        seg[:, :, 240:245] = 3
        seg[(d < 5) & (x >= 225) & (x < 245)] = 3
        seg[(d < 4) & (x >= 226) & (x < 245)] = 0

        for aff in (None, np.full((3, *seg.shape), 255, dtype=np.uint8)):
            out, rep = correct_by_cell_type(seg, affinity=aff, resolution=res)
            assert rep.counts_by_class["axon"] == 2
            assert rep.counts_by_class["glia"] == 1
            assert rep.axon_merges_applied == 0
            assert rep.abstentions.get("axon_merge_no_bridge_edges") == 1
            np.testing.assert_array_equal(out, seg)
        kw = {"resolution": res, "affinity": None}
        pipe = apply_decode_pipeline(seg[None], [{"name": "correct_by_cell_type", "kwargs": kw}])
        graph = run_decode_graph(
            seg[None],
            {
                "nodes": [
                    {"name": "ec", "op": "correct_by_cell_type", "inputs": ["raw"], "kwargs": kw}
                ],
                "output": "ec",
            },
        )
        np.testing.assert_array_equal(pipe, seg[None])
        np.testing.assert_array_equal(graph, seg[None])

    def test_many_core_tie_detection_stays_sparse_without_dense_core_matrix(self, monkeypatch):
        """Tie detection must use sparse propagation instead of a dense K x N Dijkstra pass."""
        from scipy.sparse import csgraph as _csgraph

        orig_dijkstra = _csgraph.dijkstra

        def guarded_dijkstra(csgraph_mat, *args, **kwargs):
            indices = kwargs.get("indices")
            if not kwargs.get("min_only", False) and indices is not None:
                arr_i = np.asarray(indices)
                assert arr_i.size <= 1, f"Unexpected dense multi-source Dijkstra: {arr_i.size}"
            return orig_dijkstra(csgraph_mat, *args, **kwargs)

        monkeypatch.setattr(_csgraph, "dijkstra", guarded_dijkstra)

        z, y, x = np.ogrid[:11, :11, :3200]
        seg = (
            ((z - 5) ** 2 + (y - 5) ** 2 <= 16)
            & ((x % 160 < 75) | ((x % 160 >= 76) & (x % 160 < 159)))
        ).astype(np.uint8)
        seg[5, 5, :] = 1
        out, rep = correct_by_cell_type(seg, resolution=(10.0, 10.0, 10.0))
        assert rep.cuts_applied == 0
        assert rep.abstentions.get("cut_ambiguous_junction") == 1
        np.testing.assert_array_equal(out, seg)

    def test_curved_tip_gap_threshold_is_invariant_to_all_signed_axis_permutations(self):
        """Curved-tip PCA and gap comparison must stay bit-stable across all 48 cube symmetries."""
        import itertools

        z, y, x = np.ogrid[:15, :35, :440]
        tube = (z - 7) ** 2 + (y - 17 - np.rint(2 * np.sin((x - 220) / 27))) ** 2 <= 9
        seg = np.where(tube, np.where(x < 216, 1, np.where(x >= 224, 2, 0)), 0).astype(np.uint8)
        res = (16.0173086647501,) * 3
        for perm in itertools.permutations((0, 1, 2)):
            for flips in itertools.product((False, True), repeat=3):
                arr = np.transpose(seg, perm)
                for ax, fl in enumerate(flips):
                    if fl:
                        arr = np.flip(arr, axis=ax)
                _, rep = correct_by_cell_type(np.ascontiguousarray(arr), resolution=res)
                assert rep.axon_merges_applied == 1

    def test_asymmetric_pure_interface_tie_is_reflection_and_permutation_invariant(self):
        """Pure-plane ties between globally asymmetric tubes must keep invariant ownership."""
        from connectomics.decoding.graph import run_decode_graph
        from connectomics.decoding.pipeline import apply_decode_pipeline

        z, y, x = np.ogrid[:15, :31, :240]
        base = np.broadcast_to(
            (z - 7) ** 2 + (np.abs(y - 15) - 7) ** 2 <= 16, (15, 31, 240)
        ).astype(np.uint8)
        base[7, 12:19, 110:125] = 1
        res = (10.0, 10.0, 10.0)

        # Test both simple asymmetry and first+second moment-matched asymmetry.
        seg_simple = base.copy()
        seg_simple[7, 8, 10] = seg_simple[7, 22, 30] = 0
        seg_moment = base.copy()
        seg_moment[7, 8, [10, 50, 60]] = seg_moment[7, 22, [20, 30, 70]] = 0

        for seg in (seg_simple, seg_moment):
            for fill in (None, 0.0, 0.5):
                aff = None if fill is None else np.full((3, *seg.shape), fill, dtype=np.float32)
                p, r_p = correct_by_cell_type(seg, affinity=aff, resolution=res)
                assert r_p.cuts_applied == 1
                ref_mask = p == p[7, 8, 110]
                q, r_q = correct_by_cell_type(seg[:, ::-1].copy(), affinity=aff, resolution=res)
                q = q[:, ::-1]
                assert r_q.cuts_applied == 1
                assert np.count_nonzero((q == q[7, 8, 110]) != ref_mask) == 0
                seg_sw = seg.transpose(2, 0, 1).copy()
                aff_sw = (
                    None if fill is None else np.full((3, *seg_sw.shape), fill, dtype=np.float32)
                )
                r_out, r_rep = correct_by_cell_type(seg_sw, affinity=aff_sw, resolution=res)
                r_out = r_out.transpose(1, 2, 0)
                assert r_rep.cuts_applied == 1
                assert np.count_nonzero((r_out == r_out[7, 8, 110]) != ref_mask) == 0
        kw = {"resolution": res, "affinity": None}
        p_mm, _ = correct_by_cell_type(seg_moment, **kw)
        pipe_mm = apply_decode_pipeline(
            seg_moment[None], [{"name": "correct_by_cell_type", "kwargs": kw}]
        )
        graph_mm = run_decode_graph(
            seg_moment[None],
            {
                "nodes": [
                    {"name": "ec", "op": "correct_by_cell_type", "inputs": ["raw"], "kwargs": kw}
                ],
                "output": "ec",
            },
        )
        np.testing.assert_array_equal(pipe_mm, p_mm[None])
        np.testing.assert_array_equal(graph_mm, p_mm[None])

    def test_eligibility_extent_and_volume_are_invariant_to_axis_permutations(self):
        """Physical extent and volume at the 2 um eligibility boundary must be permutation-invariant."""
        import itertools

        z, y = np.ogrid[:15, :31]
        seg = np.zeros((15, 31, 200), dtype=np.uint8)
        seg[(z - 7) ** 2 + (np.abs(y - 15) - 7) ** 2 <= 16] = 1
        seg[7, 12:19, 90:105] = 1
        res = (8.3, 9.7, 9.93056682672243)

        ref_m = classify_segments(seg, resolution=res)[1]
        _, ref_rep = correct_by_cell_type(seg, resolution=res)
        assert ref_m.extent_um == 2.0 and ref_m.cell_type == "axon" and ref_rep.cuts_applied == 1

        for perm in itertools.permutations((0, 1, 2)):
            sp = tuple(res[k] for k in perm)
            for flips in ((False, False, False), (True, True, True)):
                arr = np.transpose(seg, perm)
                for ax, fl in enumerate(flips):
                    if fl:
                        arr = np.flip(arr, axis=ax)
                arr = np.ascontiguousarray(arr)
                m = classify_segments(arr, resolution=sp)[1]
                assert m.extent_um == ref_m.extent_um
                assert m.volume_um3 == ref_m.volume_um3
                assert m.cell_type == ref_m.cell_type
                _, rep = correct_by_cell_type(arr, resolution=sp)
                assert rep.cuts_applied == ref_rep.cuts_applied

    def test_many_tie_zones_refinement_respects_memory_budget(self):
        """Large tie-zone counts must abstain before quadratic refinement trial allocation."""
        z, y = np.ogrid[:7, :15]
        seg = np.zeros((7, 15, 24000), dtype=np.uint8)
        seg[(z - 3) ** 2 + (np.abs(y - 7) - 4) ** 2 <= 4] = 1
        seg[3, 3:12, ::2] = 1
        out, rep = correct_by_cell_type(seg, resolution=(10.0, 10.0, 10.0))
        assert rep.cuts_applied == 0
        assert rep.abstentions.get("cut_ambiguous_junction") == 1
        np.testing.assert_array_equal(out, seg)

    def test_mixed_axis_interface_area_is_invariant_to_all_signed_axis_permutations(self):
        """Mixed-axis interface area summation must not flip cut decisions under permutation."""
        import itertools

        z, y = np.ogrid[:16, :31]
        seg = np.zeros((16, 31, 240), dtype=np.uint8)
        seg[((z - 7) ** 2 + (y - 8) ** 2 <= 16) | ((z - 8) ** 2 + (y - 22) ** 2 <= 16)] = 1
        seg[7, 8:16, 100:103] = seg[8, 15:23, 100:103] = 1
        seg[7, 8:20, 115:140] = seg[8, 19:23, 115:140] = 1
        res = (8.3, 9.7, 15.884961267797902)

        for fill in (None, 0.0, 0.5):
            for perm in itertools.permutations((0, 1, 2)):
                rp = tuple(res[k] for k in perm)
                for flips in itertools.product((False, True), repeat=3):
                    arr = np.transpose(seg, perm)
                    for ax, fl in enumerate(flips):
                        if fl:
                            arr = np.flip(arr, axis=ax)
                    arr = np.ascontiguousarray(arr)
                    aff = None if fill is None else np.full((3, *arr.shape), fill, dtype=np.float32)
                    _, rep = correct_by_cell_type(arr, affinity=aff, resolution=rp)
                    assert rep.cuts_applied == 1

    def test_scipy_fallback_oblique_distance_is_invariant_to_axis_permutations(self):
        """Non-dyadic SciPy EDT distances must stay permutation-stable at classifier boundaries."""
        import itertools

        a = 14.992999999999999
        b = 17.934123334267873
        z, y, x = np.ogrid[:120, :120, -10:29]
        seg = (
            ((a * (z + y - 119)) ** 2 / 2 + (b * np.minimum(np.abs(x), np.abs(x - 18))) ** 2)
            < 125**2
        ).astype(np.uint8)
        seg[60, 59, 10:29] = 1
        res = (a, a, b)

        ref_m = classify_segments(seg, resolution=res)[1]
        _, ref_rep = correct_by_cell_type(seg, resolution=res)
        assert ref_m.r_med_nm == 125.0 and ref_m.cell_type == "axon" and ref_rep.cuts_applied == 1

        for perm in itertools.permutations((0, 1, 2)):
            rp = tuple(res[k] for k in perm)
            arr = np.ascontiguousarray(np.transpose(seg, perm))
            m = classify_segments(arr, resolution=rp)[1]
            assert m.r_med_nm == ref_m.r_med_nm
            assert m.cell_type == ref_m.cell_type
            _, rep = correct_by_cell_type(arr, resolution=rp)
            assert rep.cuts_applied == ref_rep.cuts_applied

    def test_detached_component_kdtree_cache_does_not_retain_all_components(self, monkeypatch):
        """Detached-component KD-trees must stay O(N) instead of retaining C trees at once."""
        import gc

        import connectomics.decoding.morph_celltype_ec as ec_mod

        orig_tree = ec_mod.cKDTree
        live = 0
        peak_live = 0

        class _TrackedTree:
            def __init__(self, *args, **kwargs):
                nonlocal live, peak_live
                gc.collect()
                self._tree = orig_tree(*args, **kwargs)
                live += 1
                peak_live = max(peak_live, live)

            def query(self, *args, **kwargs):
                return self._tree.query(*args, **kwargs)

            def query_pairs(self, *args, **kwargs):
                return self._tree.query_pairs(*args, **kwargs)

            def __del__(self):
                nonlocal live
                live -= 1

        monkeypatch.setattr(ec_mod, "cKDTree", _TrackedTree)

        z, y, x = np.ogrid[:9, :19, :900]
        seg = (
            ((z - 4) ** 2 + np.minimum(np.abs(y - 4), np.abs(y - 13)) ** 2 <= 9) & (x % 90 < 86)
        ).astype(np.uint8)
        seg[(z == 4) & (y >= 4) & (y <= 13) & (x % 90 >= 37) & (x % 90 < 49)] = 1
        out, rep = correct_by_cell_type(seg, resolution=(10.0, 10.0, 10.0))
        assert rep.cuts_applied == 0
        assert rep.abstentions.get("cut_ambiguous_junction") == 10
        assert peak_live == 1
        np.testing.assert_array_equal(out, seg)

    def test_tip_extraction_streams_distant_clusters_without_unbounded_distance_matrix(self):
        """Pathological combs with hundreds of equidistant tips must stay bounded in memory."""
        m = 500
        z, y, x = np.ogrid[-5:6, -m : m + 16, -m : m * 3]
        seg = (
            (
                (z == 0)
                & (np.abs(x) <= m)
                & ((y == 0) | ((x % 2 == 0) & (np.abs(x) + np.abs(y) <= m)))
            )
            | (z * z + (y - m - 8) ** 2 <= 16)
        ).astype(np.uint8)
        out, rep = correct_by_cell_type(seg, resolution=(10.0, 10.0, 10.0))
        assert rep.counts_by_class["axon"] == 1
        assert rep.cuts_applied == 0 and rep.merges_applied == 0
        np.testing.assert_array_equal(out, seg)

    def test_asymmetric_six_channel_affinity_tie_preserves_unit_and_long_evidence(self):
        """Exchanging unit vs dist-3 affinity must remain invariant under reflection."""
        from connectomics.decoding.graph import run_decode_graph
        from connectomics.decoding.pipeline import apply_decode_pipeline

        z, y = np.ogrid[:15, :31]
        seg = np.zeros((15, 31, 240), dtype=np.uint8)
        seg[(z - 7) ** 2 + (np.abs(y - 15) - 7) ** 2 <= 16] = 1
        seg[7, 12:19, 110:125] = 1
        res = (10.0, 10.0, 10.0)

        # Cut-face 6-channel asymmetry.
        aff_o = np.zeros((6, *seg.shape), dtype=np.float32)
        aff_o[1, 7, 15, 110:125] = 0.75
        aff_o[4, 7, 17, 110:125] = 0.75
        aff_f = np.zeros((6, *seg.shape), dtype=np.float32)
        aff_f[1, 7, 16, 110:125] = 0.75
        aff_f[4, 7, 16, 110:125] = 0.75

        p, r_p = correct_by_cell_type(seg, affinity=aff_o, resolution=res)
        q, r_q = correct_by_cell_type(seg[:, ::-1].copy(), affinity=aff_f, resolution=res)
        q = q[:, ::-1]
        assert r_p.cuts_applied == r_q.cuts_applied == 1
        assert np.count_nonzero((p == p[7, 8, 110]) != (q == q[7, 8, 110])) == 0
        assert r_p.edits[0]["interfaces"][0]["affinity_unit"] == 0.0
        assert r_q.edits[0]["interfaces"][0]["affinity_unit"] == 0.0
        assert r_p.edits[0]["interfaces"][0]["affinity_long"] == 0.75
        assert r_q.edits[0]["interfaces"][0]["affinity_long"] == 0.75

        kw = {"resolution": res, "affinity": aff_o}
        pipe = apply_decode_pipeline(seg[None], [{"name": "correct_by_cell_type", "kwargs": kw}])
        graph = run_decode_graph(
            seg[None],
            {
                "nodes": [
                    {"name": "ec", "op": "correct_by_cell_type", "inputs": ["raw"], "kwargs": kw}
                ],
                "output": "ec",
            },
        )
        np.testing.assert_array_equal(pipe, p[None])
        np.testing.assert_array_equal(graph, p[None])

        # Interior-edge 6-channel asymmetry (cut faces have identical 0.0 unit/long).
        aff_i = np.zeros((6, *seg.shape), dtype=np.float32)
        aff_i[1, 7, 8, 10] = 0.75
        aff_i[4, 7, 23, 10] = 0.75
        aff_if = np.zeros((6, *seg.shape), dtype=np.float32)
        aff_if[1, 7, 23, 10] = 0.75
        aff_if[4, 7, 10, 10] = 0.75
        pi, rpi = correct_by_cell_type(seg, affinity=aff_i, resolution=res)
        qi, rqi = correct_by_cell_type(seg[:, ::-1].copy(), affinity=aff_if, resolution=res)
        qi = qi[:, ::-1]
        assert rpi.cuts_applied == rqi.cuts_applied == 1
        assert np.count_nonzero((pi == pi[7, 8, 110]) != (qi == qi[7, 8, 110])) == 0

    def test_scipy_fallback_nearest_feature_tie_is_invariant_to_all_permutations(self):
        """Canonical axis ordering in SciPy EDT must resolve near-tied features consistently."""
        import itertools

        r = (22.864888742716445, 37.22551454064363, 32.59045887167124)
        z, y, x = np.ogrid[-7:8, -6:19, :192]
        d = (z * r[0]) ** 2 + (np.minimum(np.abs(y), np.abs(y - 12)) * r[1]) ** 2
        seg = (((d + ((x % 8 - 4) * r[2]) ** 2) < 125.001**2) | (d < 80**2)).astype(np.uint8)
        for k in (6, 18):
            seg[8, k + 2, 7::8] = seg[9, k + 3, 5::8] = 0
        seg[7, 6:19, 92] = 1

        ref_m = classify_segments(seg, resolution=r)[1]
        _, ref_rep = correct_by_cell_type(seg, resolution=r)
        assert ref_m.r_med_nm == 125.0 and ref_m.cell_type == "axon" and ref_rep.cuts_applied == 1

        for perm in itertools.permutations((0, 1, 2)):
            rp = tuple(r[k] for k in perm)
            arr = np.ascontiguousarray(np.transpose(seg, perm))
            m = classify_segments(arr, resolution=rp)[1]
            assert m.r_med_nm == ref_m.r_med_nm
            assert m.cell_type == ref_m.cell_type
            _, rep = correct_by_cell_type(arr, resolution=rp)
            assert rep.cuts_applied == ref_rep.cuts_applied

    def test_forked_tip_anchors_evaluate_conservatively_across_reflections(self):
        """Equidistant anchors on a forked terminal must abstain if prongs disagree on bridge checks."""
        from connectomics.decoding.graph import run_decode_graph
        from connectomics.decoding.pipeline import apply_decode_pipeline

        z, y, x = np.ogrid[:23, :37, :490]
        res = (10.0, 10.0, 10.0)
        for radius2, arm, offset, expected_reason in (
            (64, 4, 0, "axon_merge_low_affinity"),
            (73, 5, 6, "axon_merge_no_bridge_edges"),
        ):
            seg = np.zeros((23, 37, 490), dtype=np.uint8)
            tube = (z - 11) ** 2 + (y - 18) ** 2 <= radius2
            seg[tube & (x < 240) & ((x < 229) | ((np.abs(y - 18) == arm) & (z == 11)))] = 1
            seg[((z - 11) ** 2 + (y - 18 - offset) ** 2 <= radius2) & (x >= 246)] = 2
            aff_base = np.ones((3, *seg.shape), dtype=np.float32)
            aff_base[2, :, :18, 240] = 0.0

            for step in (1, -1):
                arr = seg[:, ::step].copy()
                aff = None if offset else aff_base[:, :, ::step].copy()
                out, rep = correct_by_cell_type(arr, affinity=aff, resolution=res)
                assert rep.axon_merges_applied == 0
                assert rep.abstentions == {expected_reason: 1}
                np.testing.assert_array_equal(out, arr)
                if step == -1 and offset == 0:
                    kw = {"resolution": res, "affinity": aff}
                    pipe = apply_decode_pipeline(
                        arr[None], [{"name": "correct_by_cell_type", "kwargs": kw}]
                    )
                    graph = run_decode_graph(
                        arr[None],
                        {
                            "nodes": [
                                {
                                    "name": "ec",
                                    "op": "correct_by_cell_type",
                                    "inputs": ["raw"],
                                    "kwargs": kw,
                                }
                            ],
                            "output": "ec",
                        },
                    )
                    np.testing.assert_array_equal(pipe, out[None])
                    np.testing.assert_array_equal(graph, out[None])

    def test_dense_tip_neighborhood_streams_without_quadratic_pair_allocation(self, monkeypatch):
        """Dense tip clouds must never materialize O(T^2) query_pairs sets."""
        import connectomics.decoding.morph_celltype_ec as ec_mod

        orig_tree = ec_mod.cKDTree

        class _NoQueryPairsTree:
            def __init__(self, *args, **kwargs):
                self._tree = orig_tree(*args, **kwargs)

            def query(self, *args, **kwargs):
                return self._tree.query(*args, **kwargs)

            def query_ball_point(self, *args, **kwargs):
                return self._tree.query_ball_point(*args, **kwargs)

            def query_pairs(self, *args, **kwargs):
                raise AssertionError("query_pairs must not be used in _find_split_merges")

        monkeypatch.setattr(ec_mod, "cKDTree", _NoQueryPairsTree)

        # Single-label dense tips (skips pair search completely).
        seg = np.zeros((132, 132, 340), dtype=np.uint8)
        seg[3:131:2, 3:131:2, 5:50] = 1
        z, y = np.ogrid[:132, :132]
        seg[(z - 66) ** 2 + (y - 66) ** 2 <= 18**2, 80:330] = 1
        out, rep = correct_by_cell_type(seg, resolution=(2.0, 2.0, 10.0))
        assert rep.counts_by_class["axon"] == 1
        assert rep.merges_applied == 0 and rep.cuts_applied == 0
        np.testing.assert_array_equal(out, seg)

        # Two-label interleaved dense tips (streams per-tip ball queries in O(T) memory).
        seg2 = np.zeros((68, 68, 340), dtype=np.uint8)
        seg2[3:67:4, 3:67:2, 5:50] = 1
        seg2[5:67:4, 3:67:2, 5:50] = 2
        z2, y2 = np.ogrid[:68, :68]
        seg2[(z2 - 20) ** 2 + (y2 - 34) ** 2 <= 14**2, 80:330] = 1
        seg2[(z2 - 48) ** 2 + (y2 - 34) ** 2 <= 14**2, 80:330] = 2
        out2, rep2 = correct_by_cell_type(seg2, resolution=(2.0, 2.0, 10.0))
        assert rep2.counts_by_class["axon"] == 2
        assert rep2.merges_applied == 0
        np.testing.assert_array_equal(out2, seg2)

    def test_isotropic_non_dyadic_scipy_edt_is_invariant_to_all_48_transforms(self):
        """Isotropic non-dyadic SciPy EDT must use exact integer squared offsets across all 48 transforms."""
        import itertools

        from connectomics.decoding.graph import run_decode_graph
        from connectomics.decoding.pipeline import apply_decode_pipeline

        res = (20.27767826017093,) * 3
        z, y, x = np.ogrid[-8:9, -8:27, :180]
        d = np.minimum(np.abs(y), np.abs(y - 18))
        h = np.abs(x % 3 - 1)
        seg = ((z * z + d * d + h * h <= 38) & ~((np.abs(z) == 1) & (d == 6) & (h == 1))).astype(
            np.uint8
        )
        seg[8, 8:27, 90] = 1

        ref_m = classify_segments(seg, resolution=res)[1]
        ref_out, ref_rep = correct_by_cell_type(seg, resolution=res)
        for perm in itertools.permutations((0, 1, 2)):
            for flips in itertools.product((False, True), repeat=3):
                arr = np.transpose(seg, perm)
                for ax, fl in enumerate(flips):
                    if fl:
                        arr = np.flip(arr, axis=ax)
                arr = np.ascontiguousarray(arr)
                m = classify_segments(arr, resolution=res)[1]
                assert m.r_med_nm == ref_m.r_med_nm
                assert m.cell_type == ref_m.cell_type
                out, rep = correct_by_cell_type(arr, resolution=res)
                assert rep.cuts_applied == ref_rep.cuts_applied
                if perm == (0, 2, 1) and flips == (False, False, False):
                    kw = {"resolution": res}
                    pipe = apply_decode_pipeline(
                        arr[None], [{"name": "correct_by_cell_type", "kwargs": kw}]
                    )
                    graph = run_decode_graph(
                        arr[None],
                        {
                            "nodes": [
                                {
                                    "name": "ec",
                                    "op": "correct_by_cell_type",
                                    "inputs": ["raw"],
                                    "kwargs": kw,
                                }
                            ],
                            "output": "ec",
                        },
                    )
                    np.testing.assert_array_equal(pipe, out[None])
                    np.testing.assert_array_equal(graph, out[None])
        np.testing.assert_array_equal(ref_out, seg)

    def test_detached_component_kdtree_abstention_is_invariant_to_all_48_transforms(self):
        """Detached-component proximity distances must stay permutation-exact at rounding boundaries."""
        import itertools

        from connectomics.decoding.graph import run_decode_graph
        from connectomics.decoding.pipeline import apply_decode_pipeline

        res = (10.000005964285714,) * 3
        z, y, x = np.ogrid[:30, :30, :250]
        seg = (
            (((z - 8) ** 2 + (y - 20) ** 2 <= 16) | ((z - 20) ** 2 + (y - 8) ** 2 <= 16))
            & (x < 240)
        ).astype(np.uint8)
        seg[8, 8:21, 120] = 1
        seg[8:21, 8, 120] = 1
        seg[4, 4, 245] = 1

        for perm in itertools.permutations((0, 1, 2)):
            for flips in itertools.product((False, True), repeat=3):
                arr = np.transpose(seg, perm)
                for ax, fl in enumerate(flips):
                    if fl:
                        arr = np.flip(arr, axis=ax)
                arr = np.ascontiguousarray(arr)
                out, rep = correct_by_cell_type(arr, resolution=res)
                assert rep.cuts_applied == 0
                assert rep.abstentions.get("cut_ambiguous_junction") == 1
                np.testing.assert_array_equal(out, arr)
                if perm == (0, 2, 1) and flips == (False, False, False):
                    aff6 = np.zeros((6, *arr.shape), dtype=np.float32)
                    out6, rep6 = correct_by_cell_type(arr, affinity=aff6, resolution=res)
                    assert rep6.cuts_applied == 0
                    np.testing.assert_array_equal(out6, arr)
                    kw = {"resolution": res, "affinity": aff6}
                    pipe = apply_decode_pipeline(
                        arr[None], [{"name": "correct_by_cell_type", "kwargs": kw}]
                    )
                    graph = run_decode_graph(
                        arr[None],
                        {
                            "nodes": [
                                {
                                    "name": "ec",
                                    "op": "correct_by_cell_type",
                                    "inputs": ["raw"],
                                    "kwargs": kw,
                                }
                            ],
                            "output": "ec",
                        },
                    )
                    np.testing.assert_array_equal(pipe, out6[None])
                    np.testing.assert_array_equal(graph, out6[None])

        # Also check anisotropic spacing with equal pair (a, a, b) across permutations.
        res_aniso = (10.000005964285714, 10.000005964285714, 13.7)
        for perm in itertools.permutations((0, 1, 2)):
            rp = tuple(res_aniso[k] for k in perm)
            arr = np.ascontiguousarray(np.transpose(seg, perm))
            out_a, rep_a = correct_by_cell_type(arr, resolution=rp)
            assert rep_a.cuts_applied == 0
            assert rep_a.abstentions.get("cut_ambiguous_junction") == 1
            np.testing.assert_array_equal(out_a, arr)

    def test_anisotropic_equidistant_detached_kdtree_ties_are_invariant_to_all_48_transforms(self):
        """Equidistant anisotropic detached neighbors must resolve identically across all 48 symmetries."""
        import itertools

        from connectomics.decoding.graph import run_decode_graph
        from connectomics.decoding.pipeline import apply_decode_pipeline

        cases = (
            ((5.1994725700696, 5.1994725700696, 12.7), 16, 32, 7, 25),
            ((10.061798556221767, 12.727280318181819, 11.5), 14, 17, 0, 9),
        )
        for res, h, w, dz, dy in cases:
            seg = np.zeros((2 * h + 1, 2 * w + 1, 220), dtype=np.uint8)
            for sign in (-1, 1):
                seg[h + 2 : h + 7, w + sign * np.arange(2, 7), :200] = 1
                seg[h + 6 + dz, w + sign * w, 100] = 1
                seg[2 * h, w + sign * (6 + dy), 100] = 1
            seg[h + 4, w - 2 : w + 3, 100] = 1
            seg[0, w, 219] = 1

            # Complete 48-transform matrix without affinity and with 6-channel zero affinity.
            for perm in itertools.permutations((0, 1, 2)):
                rp = tuple(res[k] for k in perm)
                base_p = np.transpose(seg, perm)
                for flips in itertools.product((1, -1), repeat=3):
                    arr = np.ascontiguousarray(base_p[tuple(slice(None, None, f) for f in flips)])
                    out, rep = correct_by_cell_type(arr, resolution=rp)
                    assert rep.cuts_applied == 0
                    assert rep.abstentions == {"cut_ambiguous_junction": 1}
                    np.testing.assert_array_equal(out, arr)
                    if flips == (1, 1, 1):
                        for ch, fill in ((3, 0.0), (6, 0.0), (3, 0.15), (6, 0.15)):
                            aff = np.full((ch, *arr.shape), fill, dtype=np.float32)
                            out_a, rep_a = correct_by_cell_type(arr, affinity=aff, resolution=rp)
                            assert rep_a.cuts_applied == 0
                            assert rep_a.abstentions == {"cut_ambiguous_junction": 1}
                            np.testing.assert_array_equal(out_a, arr)
                            if perm == (1, 0, 2) and ch == 6 and fill == 0.0:
                                kw = {"resolution": rp, "affinity": aff}
                                pipe = apply_decode_pipeline(
                                    arr[None], [{"name": "correct_by_cell_type", "kwargs": kw}]
                                )
                                graph = run_decode_graph(
                                    arr[None],
                                    {
                                        "nodes": [
                                            {
                                                "name": "ec",
                                                "op": "correct_by_cell_type",
                                                "inputs": ["raw"],
                                                "kwargs": kw,
                                            }
                                        ],
                                        "output": "ec",
                                    },
                                )
                                np.testing.assert_array_equal(pipe, out_a[None])
                                np.testing.assert_array_equal(graph, out_a[None])

    def test_closed_axon_loops_hollow_frames_and_open_ubends_are_not_merged(self):
        """Closed tubular loops, hollow frames, rings and facing U-bends have no free facing tips."""
        from scipy.ndimage import distance_transform_edt

        from connectomics.decoding.graph import run_decode_graph
        from connectomics.decoding.pipeline import apply_decode_pipeline

        # 1. Narrow closed rectangular loops (exact reproducer) + direct/pipeline/graph parity.
        seg_loop = np.zeros((17, 36, 455), dtype=np.uint8)
        for label, x0 in ((1, 12), (2, 237)):
            line = np.zeros_like(seg_loop)
            line[8, [8, 27], x0 : x0 + 206] = 1
            line[8, 8:28, [x0, x0 + 205]] = 1
            seg_loop[distance_transform_edt(line == 0) <= 4] = label
        out, rep = correct_by_cell_type(seg_loop, resolution=(10.0, 10.0, 10.0))
        assert rep.counts_by_class["axon"] == 2
        assert rep.axon_merges_applied == 0 and rep.edits == []
        np.testing.assert_array_equal(out, seg_loop)
        kw = {"resolution": (10.0, 10.0, 10.0)}
        pipe = apply_decode_pipeline(
            seg_loop[None], [{"name": "correct_by_cell_type", "kwargs": kw}]
        )
        graph = run_decode_graph(
            seg_loop[None],
            {
                "nodes": [
                    {
                        "name": "ec",
                        "op": "correct_by_cell_type",
                        "inputs": ["raw"],
                        "kwargs": kw,
                    }
                ],
                "output": "ec",
            },
        )
        np.testing.assert_array_equal(pipe, out[None])
        np.testing.assert_array_equal(graph, out[None])

        # 2. Wide hollow rectangular frame and 1-voxel-slit tight closed loop.
        for height, y_hi in ((70, 58), (27, 18)):
            s_frame = np.zeros((17, height, 455), dtype=np.uint8)
            for label, x0 in ((1, 12), (2, 237)):
                line = np.zeros_like(s_frame)
                line[8, [8, y_hi], x0 : x0 + 206] = 1
                line[8, 8 : y_hi + 1, [x0, x0 + 205]] = 1
                s_frame[distance_transform_edt(line == 0) <= 4] = label
            out_f, rep_f = correct_by_cell_type(s_frame, resolution=(10.0, 10.0, 10.0))
            assert rep_f.axon_merges_applied == 0
            np.testing.assert_array_equal(out_f, s_frame)

        # 3. Circular closed rings (forced axon class to stress tip detection directly).
        for diam in (26, 36):
            rr = diam // 2
            s_ring = np.zeros((17, diam + 20, 2 * diam + 50), dtype=np.uint8)
            z, y, x = np.ogrid[: s_ring.shape[0], : s_ring.shape[1], : s_ring.shape[2]]
            cy = s_ring.shape[1] // 2
            cx1 = 15 + rr
            cx2 = cx1 + 2 * rr + 14
            for label, cx in ((1, cx1), (2, cx2)):
                d_ring = np.sqrt((z - 8) ** 2 + (np.sqrt((y - cy) ** 2 + (x - cx) ** 2) - rr) ** 2)
                s_ring[d_ring <= 3.5] = label
            cls_r = {
                k: dataclasses.replace(v, cell_type="axon")
                for k, v in classify_segments(s_ring, (10.0, 10.0, 10.0)).items()
            }
            out_r, rep_r = correct_by_cell_type(
                s_ring, resolution=(10.0, 10.0, 10.0), classification=cls_r
            )
            assert rep_r.axon_merges_applied == 0
            np.testing.assert_array_equal(out_r, s_ring)

        # 4. Facing open tight U-bends (`]` facing `[`) have no free facing tips.
        s_ubend = np.zeros((17, 36, 455), dtype=np.uint8)
        line1 = np.zeros_like(s_ubend)
        line1[8, [8, 27], :218] = 1
        line1[8, 8:28, 217] = 1
        s_ubend[distance_transform_edt(line1 == 0) <= 4] = 1
        line2 = np.zeros_like(s_ubend)
        line2[8, [8, 27], 237:] = 1
        line2[8, 8:28, 237] = 1
        s_ubend[distance_transform_edt(line2 == 0) <= 4] = 2
        out_u, rep_u = correct_by_cell_type(s_ubend, resolution=(10.0, 10.0, 10.0))
        assert rep_u.axon_merges_applied == 0
        np.testing.assert_array_equal(out_u, s_ubend)

        # 5. Multiply connected wireframe ladders (including closely spaced crossbars
        # and ultra-dense 1-voxel-hole ladders) must never merge (0/3/6-ch + pipeline/graph).
        for crossbars in (
            [10, 160, 180, 200, 220],
            [10, 170, 180, 190, 200, 210, 220],
        ):
            line_w = np.zeros((17, 33, 228), dtype=bool)
            line_w[8, [10, 22], 10:221] = True
            line_w[8, 10:23, crossbars] = True
            half = distance_transform_edt(~line_w) <= 4
            s_wire = np.concatenate((half, half[:, :, ::-1] * 2), axis=2).astype(np.uint8)
            for ch in (0, 3, 6) if len(crossbars) == 5 else (0,):
                aff = np.ones((ch, *s_wire.shape), dtype=np.float32) if ch else None
                out_w, rep_w = correct_by_cell_type(
                    s_wire, affinity=aff, resolution=(10.0, 10.0, 10.0)
                )
                assert rep_w.counts_by_class["axon"] == 2
                assert rep_w.axon_merges_applied == 0 and rep_w.edits == []
                np.testing.assert_array_equal(out_w, s_wire)
                if ch == 6:
                    kw_w = {"resolution": (10.0, 10.0, 10.0), "affinity": aff}
                    pipe_w = apply_decode_pipeline(
                        s_wire[None], [{"name": "correct_by_cell_type", "kwargs": kw_w}]
                    )
                    graph_w = run_decode_graph(
                        s_wire[None],
                        {
                            "nodes": [
                                {
                                    "name": "ec",
                                    "op": "correct_by_cell_type",
                                    "inputs": ["raw"],
                                    "kwargs": kw_w,
                                }
                            ],
                            "output": "ec",
                        },
                    )
                    np.testing.assert_array_equal(pipe_w, out_w[None])
                    np.testing.assert_array_equal(graph_w, out_w[None])

        # 5b. Alternating diagonal trusses (both multi-hole pitches 10/11 and fused
        # flat-ribbon pitches 7/8) must never merge across 0/3/6-ch or wrappers.
        for pitch in (7, 8, 10, 11):
            line_t = np.zeros((17, 29, 228), dtype=bool)
            line_t[8, [8, 20], 10:221] = True
            line_t[8, 8:21, [10, 220]] = True
            y_bar = np.rint(np.linspace(8, 20, 25)).astype(int)
            for j in range(5):
                x_bar = 220 - j * pitch
                u_bar = np.rint(np.linspace(x_bar, x_bar - pitch, 25)).astype(int)
                line_t[8, y_bar if j % 2 == 0 else y_bar[::-1], u_bar] = True
            half_t = (distance_transform_edt(~line_t) <= 4).astype(np.uint8)
            s_truss = np.concatenate((half_t, 2 * half_t[:, :, ::-1]), axis=2)
            for ch in (0, 3, 6) if pitch in (10, 11) else (0,):
                aff_t = np.ones((ch, *s_truss.shape), dtype=np.float32) if ch else None
                out_t, rep_t = correct_by_cell_type(
                    s_truss, affinity=aff_t, resolution=(10.0, 10.0, 10.0)
                )
                assert rep_t.counts_by_class["axon"] == 2
                assert rep_t.axon_merges_applied == 0 and rep_t.edits == []
                np.testing.assert_array_equal(out_t, s_truss)
                if pitch == 10 and ch == 6:
                    kw_t = {"resolution": (10.0, 10.0, 10.0), "affinity": aff_t}
                    pipe_t = apply_decode_pipeline(
                        s_truss[None], [{"name": "correct_by_cell_type", "kwargs": kw_t}]
                    )
                    graph_t = run_decode_graph(
                        s_truss[None],
                        {
                            "nodes": [
                                {
                                    "name": "ec",
                                    "op": "correct_by_cell_type",
                                    "inputs": ["raw"],
                                    "kwargs": kw_t,
                                }
                            ],
                            "output": "ec",
                        },
                    )
                    np.testing.assert_array_equal(pipe_t, out_t[None])
                    np.testing.assert_array_equal(graph_t, out_t[None])

        # 5c. Wider radius-6 trusses (including 1/3/5-hole pitches 10/14/17) and
        # radius-4 trusses at 14 nm spacing must never merge across 0/3/6-ch or wrappers.
        for h_sep, pitch in ((16, 10), (17, 14), (16, 17)):
            line_r6 = np.zeros((19, 19 + h_sep, 212), dtype=bool)
            line_r6[10, [10, 10 + h_sep], 10:205] = True
            line_r6[10, 10 : 11 + h_sep, [10, 204]] = True
            for i in range(5):
                x_bar = 204 - i * pitch
                y_bar = np.rint(np.linspace(10, 10 + h_sep, 2 * h_sep + 1)).astype(int)
                x_seq = np.rint(np.linspace(x_bar, x_bar - pitch, 2 * h_sep + 1)).astype(int)
                line_r6[10, y_bar[:: (-1) ** i], x_seq] = True
            half_r6 = (distance_transform_edt(~line_r6) <= 6).astype(np.uint8)
            s_r6 = np.concatenate((half_r6, 2 * half_r6[:, :, ::-1]), axis=2)
            for ch in (0, 3, 6) if pitch in (10, 14) else (0,):
                aff_r6 = np.ones((ch, *s_r6.shape), dtype=np.float32) if ch else None
                kw_r6 = {"resolution": (10.0, 10.0, 10.0), "affinity": aff_r6}
                out_r6, rep_r6 = correct_by_cell_type(s_r6, **kw_r6)
                assert rep_r6.counts_by_class["axon"] == 2
                assert rep_r6.axon_merges_applied == 0 and rep_r6.edits == []
                np.testing.assert_array_equal(out_r6, s_r6)
                if pitch == 14 and ch == 6:
                    pipe_r6 = apply_decode_pipeline(
                        s_r6[None], [{"name": "correct_by_cell_type", "kwargs": kw_r6}]
                    )
                    graph_r6 = run_decode_graph(
                        s_r6[None],
                        {
                            "nodes": [
                                {
                                    "name": "ec",
                                    "op": "correct_by_cell_type",
                                    "inputs": ["raw"],
                                    "kwargs": kw_r6,
                                }
                            ],
                            "output": "ec",
                        },
                    )
                    np.testing.assert_array_equal(pipe_r6, out_r6[None])
                    np.testing.assert_array_equal(graph_r6, out_r6[None])

        for radius_vox in (4.0, 40.0 / 14.0):
            for pitch in (5, 7, 8):
                line_14 = np.zeros((17, 29, 228), dtype=bool)
                line_14[8, [8, 20], 10:221] = True
                line_14[8, 8:21, [10, 220]] = True
                y_bar = np.rint(np.linspace(8, 20, 25)).astype(int)
                for j in range(5):
                    x_bar = 220 - j * pitch
                    u_bar = np.rint(np.linspace(x_bar, x_bar - pitch, 25)).astype(int)
                    line_14[8, y_bar if j % 2 == 0 else y_bar[::-1], u_bar] = True
                half_14 = (distance_transform_edt(~line_14) <= radius_vox).astype(np.uint8)
                s_14 = np.concatenate((half_14, 2 * half_14[:, :, ::-1]), axis=2)
                out_14, rep_14 = correct_by_cell_type(s_14, resolution=(14.0, 14.0, 14.0))
                assert rep_14.counts_by_class["axon"] == 2
                assert rep_14.axon_merges_applied == 0
                np.testing.assert_array_equal(out_14, s_14)

        # 5c-bis. Closed 3-rail 3D diagonal trusses (open-V and 3-sided closed, varying
        # rail separation, pitch, and bay count — including 5- and 7-bay 3-sided caps)
        # must never merge across 0/3/6-ch affinities, r_med_nm=None overrides, or wrappers.
        truss_specs = [
            (False, 5, 7, [(7, 7), (16, 12), (7, 18)], 211, True, False),
            (True, 5, 7, [(7, 7), (16, 12), (7, 18)], 211, False, False),
            (False, 7, 7, [(7, 7), (16, 12), (7, 18)], 225, False, False),
            (True, 7, 7, [(7, 7), (16, 12), (7, 18)], 225, False, True),
            (True, 5, 7, [(7, 7), (15, 12), (7, 17)], 211, True, False),
            (True, 7, 7, [(7, 7), (15, 12), (7, 17)], 211, False, False),
            (True, 7, 5, [(7, 7), (16, 12), (7, 18)], 225, True, False),
        ]
        for close_tri, n_bays, pitch_3r, rails_3r, x_end, full_matrix, force_axon in truss_specs:
            z_lim = max(z_r for z_r, _ in rails_3r) + 8
            y_lim = max(y_r for _, y_r in rails_3r) + 8
            a_3r = np.zeros((z_lim, y_lim, x_end + 7), dtype=bool)
            for rz, ry in rails_3r:
                a_3r[rz, ry, 10 : x_end + 1] = True
            pairs_3r = list(zip(rails_3r, rails_3r[1:])) + (
                [(rails_3r[2], rails_3r[0])] if close_tri else []
            )
            for u_r, v_r in pairs_3r:
                for x_c in (10, x_end):
                    ez, ey, ex = np.rint(np.linspace((*u_r, x_c), (*v_r, x_c), 23)).astype(int).T
                    a_3r[ez, ey, ex] = True
                for i_b in range(n_bays):
                    x_b = x_end - pitch_3r * i_b
                    p0, p1 = (
                        ((*u_r, x_b), (*v_r, x_b - pitch_3r))
                        if i_b % 2 == 0
                        else ((*v_r, x_b), (*u_r, x_b - pitch_3r))
                    )
                    ez, ey, ex = np.rint(np.linspace(p0, p1, 23)).astype(int).T
                    a_3r[ez, ey, ex] = True
            half_3r = (distance_transform_edt(~a_3r) <= 4).astype(np.uint8)
            s_3r = np.concatenate((half_3r, 2 * half_3r[:, :, ::-1]), axis=2)
            cls_override = None
            if force_axon:
                cls_override = {
                    k: dataclasses.replace(v, cell_type="axon", r_med_nm=None)
                    for k, v in classify_segments(s_3r, resolution=(10.0, 10.0, 10.0)).items()
                }
            for ch in (0, 3, 6) if full_matrix else (0,):
                aff_3r = np.ones((ch, *s_3r.shape), dtype=np.float32) if ch else None
                kw_3r: dict[str, object] = {"resolution": (10.0, 10.0, 10.0), "affinity": aff_3r}
                if cls_override is not None:
                    kw_3r["classification"] = cls_override
                out_3r, rep_3r = correct_by_cell_type(s_3r, **kw_3r)
                assert rep_3r.counts_by_class["axon"] == 2
                assert rep_3r.axon_merges_applied == 0 and rep_3r.edits == []
                np.testing.assert_array_equal(out_3r, s_3r)
                if full_matrix and ch == 6:
                    pipe_3r = apply_decode_pipeline(
                        s_3r[None], [{"name": "correct_by_cell_type", "kwargs": kw_3r}]
                    )
                    graph_3r = run_decode_graph(
                        s_3r[None],
                        {
                            "nodes": [
                                {
                                    "name": "ec",
                                    "op": "correct_by_cell_type",
                                    "inputs": ["raw"],
                                    "kwargs": kw_3r,
                                }
                            ],
                            "output": "ec",
                        },
                    )
                    np.testing.assert_array_equal(pipe_3r, out_3r[None])
                    np.testing.assert_array_equal(graph_3r, out_3r[None])
            if close_tri and pitch_3r == 7 and n_bays == 5 and rails_3r[1] == (15, 12):
                recs_3r = classify_segments(s_3r, resolution=(10.0, 10.0, 10.0))
                recs_no_r = {
                    k: dataclasses.replace(v, cell_type="axon", r_med_nm=None)
                    for k, v in recs_3r.items()
                }
                out_nr, rep_nr = correct_by_cell_type(
                    s_3r, resolution=(10.0, 10.0, 10.0), classification=recs_no_r
                )
                assert rep_nr.axon_merges_applied == 0
                np.testing.assert_array_equal(out_nr, s_3r)
                # Even a sub-threshold 240 nm stub protruding from the braced end must not merge.
                a_stub = np.pad(a_3r, ((0, 0), (0, 0), (0, 22)))
                a_stub[10, 12, x_end : x_end + 24] = True
                half_st = (distance_transform_edt(~a_stub) <= 4).astype(np.uint8)
                s_st = np.concatenate((half_st, 2 * half_st[:, :, ::-1]), axis=2)
                out_st, rep_st = correct_by_cell_type(s_st, resolution=(10.0, 10.0, 10.0))
                assert rep_st.counts_by_class["axon"] == 2
                assert rep_st.axon_merges_applied == 0
                np.testing.assert_array_equal(out_st, s_st)

        # 5d. _betti1_cubical fails closed (returns None) when box exceeds memory budget.
        from connectomics.decoding.morph_celltype_ec import _betti1_cubical

        p_loop = np.array(
            [(0, yy, xx) for yy in range(5) for xx in range(9) if yy in (0, 4) or xx in (0, 4, 8)]
        )
        t_tail = np.arange(1, 200)
        q_loop = np.vstack((p_loop, np.column_stack((t_tail, t_tail + 4, t_tail + 8))))
        assert _betti1_cubical(p_loop) == 2
        assert _betti1_cubical(q_loop) is None
        assert _betti1_cubical(q_loop, 10_000_000) == 2

        # 6. Positive controls: loops with qualifying free tails (>= split_tip_length_um = 400 nm)
        # AND a split axon with a tiny 2-voxel shaft pinhole still reconnect cleanly.
        for tail in (40, 45, 50, 55, 60):
            line_l = np.zeros((17, 37, 540), dtype=bool)
            line_l[8, [10, 26], 10:221] = True
            line_l[8, 10:27, [10, 220]] = True
            line_l[8, 18, 220 : 221 + tail] = True
            s_lolli = (distance_transform_edt(~line_l) <= 4).astype(np.uint8)
            line_l[:] = False
            line_l[8, 18, 235 + tail : 530] = True
            s_lolli[distance_transform_edt(~line_l) <= 4] = 2
            _, rep_l = correct_by_cell_type(s_lolli, resolution=(10.0, 10.0, 10.0))
            assert rep_l.counts_by_class["axon"] == 2
            assert rep_l.axon_merges_applied == 1

        # Swollen terminal boutons on both straight axons and lollipop free tails still merge.
        a_btn = np.zeros((25, 25, 226), dtype=bool)
        a_btn[12, 12, 10:220] = True
        half_btn = (distance_transform_edt(~a_btn) <= 4).astype(np.uint8)
        zb, yb, xb = np.ogrid[:25, :25, :226]
        half_btn[(zb - 12) ** 2 + (yb - 12) ** 2 + (xb - 216) ** 2 <= 36] = 1
        s_btn = np.concatenate((half_btn, 2 * half_btn[:, :, ::-1]), axis=2)
        _, rep_btn = correct_by_cell_type(s_btn, resolution=(10.0, 10.0, 10.0))
        assert rep_btn.counts_by_class["axon"] == 2 and rep_btn.axon_merges_applied == 1

        a_lb = np.zeros((25, 35, 230), dtype=bool)
        a_lb[12, [10, 24], 10:115] = True
        a_lb[12, 10:25, [10, 114]] = True
        a_lb[12, 17, 114:224] = True
        half_lb = (distance_transform_edt(~a_lb) <= 4).astype(np.uint8)
        zlb, ylb, xlb = np.ogrid[:25, :35, :230]
        half_lb[(zlb - 12) ** 2 + (ylb - 17) ** 2 + (xlb - 220) ** 2 <= 36] = 1
        s_lb = np.concatenate((half_lb, 2 * half_lb[:, :, ::-1]), axis=2)
        _, rep_lb = correct_by_cell_type(s_lb, resolution=(10.0, 10.0, 10.0))
        assert rep_lb.counts_by_class["axon"] == 2 and rep_lb.axon_merges_applied == 1

        z, y, x = np.ogrid[:17, :25, :460]
        cyl = (z - 8) ** 2 + (y - 12) ** 2 <= 16
        s_pin = np.zeros((17, 25, 460), dtype=np.uint8)
        s_pin[cyl & (x < 220)] = 1
        s_pin[cyl & (x >= 230)] = 2
        s_pin[:, 12, 200:202] = 0
        _, rep_pin = correct_by_cell_type(s_pin, resolution=(10.0, 10.0, 10.0))
        assert rep_pin.axon_merges_applied == 1

        # Upstream loop combined with a 500 nm free tail and an isolated 1- or 2-voxel
        # shaft pinhole must still reconnect across 0/3/6-ch affinities.
        a_lp = np.zeros((17, 37, 550), dtype=bool)
        a_lp[8, 18, 10:191] = True
        a_lp[8, [10, 26], 190:221] = True
        a_lp[8, 10:27, [190, 220]] = True
        a_lp[8, 18, 220:271] = True
        b_lp = np.zeros_like(a_lp)
        b_lp[8, 18, 285:] = True
        base_lp = (distance_transform_edt(~a_lp) <= 4).astype(np.uint8) + 2 * (
            distance_transform_edt(~b_lp) <= 4
        ).astype(np.uint8)
        for p_width in (0, 1, 2):
            s_lp = base_lp.copy()
            s_lp[:, 18, 250 : 250 + p_width] = 0
            for ch in (0, 3, 6):
                aff_lp = np.ones((ch, *s_lp.shape), dtype=np.float32) if ch else None
                _, rep_lp = correct_by_cell_type(
                    s_lp, affinity=aff_lp, resolution=(10.0, 10.0, 10.0)
                )
                assert rep_lp.counts_by_class["axon"] == 2
                assert rep_lp.axon_merges_applied == 1

    def test_sparse_interleaved_labels_avoid_quadratic_edt_and_match_reference(self, monkeypatch):
        """Sparse disconnected labels must stay O(V) on isotropic edt and SciPy fallback."""
        import connectomics.decoding.morph_celltype as mc

        # 256 interleaved 2-voxel labels at non-dyadic isotropic & anisotropic spacings.
        seg_sparse = np.zeros((32, 32, 32), dtype=np.int32)
        for i in range(256):
            seg_sparse[0, i // 16, i % 16] = i + 1
            seg_sparse[-1, 31 - i // 16, 31 - i % 16] = i + 1
        orig_edt = mc.ndimage.distance_transform_edt
        sizes: list[int] = []

        def counted(a, **kwargs):
            sizes.append(a.size)
            return orig_edt(a, **kwargs)

        monkeypatch.setattr(mc.ndimage, "distance_transform_edt", counted)
        for sp in ((10.1, 10.1, 10.1), (10.1, 10.2, 10.3)):
            sizes.clear()
            mc.classify_segments(seg_sparse, sp)
            assert sizes == []

        # Sparse disconnected 3x3x3 cubes at opposite corners: tight per-component EDT
        # matches full-box SciPy EDT bit-for-bit with bounded voxel work.
        seg_cubes = np.zeros((32, 32, 32), dtype=np.int32)
        for i in range(16):
            y0, x0 = (i // 4) * 4, (i % 4) * 4
            seg_cubes[0:3, y0 : y0 + 3, x0 : x0 + 3] = i + 1
            seg_cubes[29:32, 29 - y0 : 32 - y0, 29 - x0 : 32 - x0] = i + 1
        sizes.clear()
        vol = mc._load_volume(seg_cubes, (10.1, 10.2, 10.3))
        d_opt = mc._label_distance(vol, np.ones(vol.counts.size, dtype=bool))
        monkeypatch.setattr(mc.ndimage, "distance_transform_edt", orig_edt)
        assert sum(sizes) < 12_000  # vs 16 * 32**3 = 524,288 unoptimized
        d_ref = np.zeros_like(d_opt)
        for lab in range(1, 17):
            m = seg_cubes == lab
            pad = np.pad(m, 1, mode="edge")
            d_ref[m] = orig_edt(pad, sampling=(10.1, 10.2, 10.3))[1:-1, 1:-1, 1:-1][m].astype(
                np.float32
            )
        np.testing.assert_array_equal(d_opt, d_ref)

        # Fast O(V) isotropic edt matches SciPy fallback bit-for-bit on non-dyadic spacing.
        rng = np.random.default_rng(7)
        s_iso = rng.integers(0, 6, size=(20, 20, 20), dtype=np.int32)
        for sp in ((10.1, 10.1, 10.1), (20.27767826017093,) * 3):
            v_iso = mc._load_volume(s_iso, sp)
            needed = np.ones(v_iso.counts.size, dtype=bool)
            d_fast = mc._label_distance(v_iso, needed)
            cap = np.float32(mc._norm3_vec(np.asarray(v_iso.compact.shape) * v_iso.spacing))
            d_sc = mc._label_distance_scipy(v_iso, needed, cap, exact=None)
            np.testing.assert_array_equal(d_fast, d_sc)

        # Full classification path (including _box_sides moment accumulation) stays
        # strictly O(V) in histogram bins even when Z and L both scale linearly with V.
        orig_bc = np.bincount
        bin_total = [0]

        def counted_bc(*args, **kwargs):
            bin_total[0] += int(kwargs.get("minlength", 0))
            return orig_bc(*args, **kwargs)

        for n_lab in (128, 512, 1024):
            seg_tall = np.tile(np.arange(1, n_lab + 1, dtype=np.int32), 2).reshape(-1, 1, 1)
            bin_total[0] = 0
            monkeypatch.setattr(np, "bincount", counted_bc)
            mc.classify_segments(seg_tall, (10.0, 10.0, 10.0))
            monkeypatch.setattr(np, "bincount", orig_bc)
            assert bin_total[0] < 25 * seg_tall.size

        # Sparse disconnected orphans avoid dense bounding-box ndimage.label scans
        # both when distant from any dendrite and when contacting a dendrite.
        from scipy import ndimage as ndi_mod

        orig_label = ndi_mod.label
        label_sizes: list[int] = []

        def counted_label(mask, *args, **kwargs):
            label_sizes.append(mask.size)
            return orig_label(mask, *args, **kwargs)

        for y0, expected_disc in ((47, 0), (43, 32)):
            n_orph = 32
            zz, yy, xx = np.ogrid[:49, :55, : 12 * n_orph + 10]
            seg_o = np.broadcast_to(
                (zz - 24) ** 2 + (yy - 22) ** 2 <= 21**2,
                (49, 55, 12 * n_orph + 10),
            ).astype(np.int32)
            for j in range(2 * n_orph):
                seg_o[21:26, y0 : y0 + 5, 5 + 6 * j : 10 + 6 * j] = 2 + j % n_orph
            label_sizes.clear()
            monkeypatch.setattr(ndi_mod, "label", counted_label)
            out_o, rep_o = correct_by_cell_type(seg_o, resolution=(10.0, 10.0, 10.0))
            monkeypatch.setattr(ndi_mod, "label", orig_label)
            assert label_sizes == []
            assert rep_o.dendrite_merges_applied == 0
            assert rep_o.abstentions.get("orphan_disconnected", 0) == expected_disc
            np.testing.assert_array_equal(out_o, seg_o)

        # Tied contacts across two dendrites on disconnected orphans must resolve
        # exact rational weights via sparse `flats` (zero dense grown-box scans)
        # and match the dense grown-box reference bit-for-bit.
        import connectomics.decoding.morph_celltype_ec as ec_mod

        n_tied = 32
        zz, yy, xx = np.ogrid[:49, :150, : 12 * n_tied + 10]
        seg_tied = np.broadcast_to(
            (zz - 24) ** 2 + (yy - 22) ** 2 <= 21**2,
            (49, 150, 12 * n_tied + 10),
        ).astype(np.int32)
        seg_tied += 2 * seg_tied[:, ::-1, :]
        for j in range(2 * n_tied):
            y_pos = 44 if j < n_tied else 101
            seg_tied[22:27, y_pos : y_pos + 5, 4 + 6 * j : 9 + 6 * j] = 3 + j % n_tied

        vol_t = mc._load_volume(seg_tied, (30.0, 6.0, 6.0))
        aff_t_arr = np.random.default_rng(13).random((3, *seg_tied.shape), dtype=np.float32)
        for storage in ("destination", "source"):
            aff_t_obj = ec_mod._Affinity(aff_t_arr, seg_tied.shape, "zyx", storage)
            flats_3 = np.flatnonzero(vol_t.compact.reshape(-1) == 3)
            for af in (None, aff_t_obj):
                assert ec_mod._exact_orphan_neighbor_weights(
                    vol_t, 3, af, flats_3
                ) == ec_mod._exact_orphan_neighbor_weights(vol_t, 3, af, None)

        orig_exact = ec_mod._exact_orphan_neighbor_weights
        used_sparse: list[bool] = []

        def checked_exact(vol, orphan, aff, flats=None):
            used_sparse.append(flats is not None)
            return orig_exact(vol, orphan, aff, flats)

        label_sizes.clear()
        monkeypatch.setattr(ndi_mod, "label", counted_label)
        monkeypatch.setattr(ec_mod, "_exact_orphan_neighbor_weights", checked_exact)
        out_t, rep_t = correct_by_cell_type(seg_tied, resolution=(10.0, 10.0, 10.0))
        monkeypatch.setattr(ndi_mod, "label", orig_label)
        monkeypatch.setattr(ec_mod, "_exact_orphan_neighbor_weights", orig_exact)
        assert label_sizes == []
        assert len(used_sparse) == n_tied and all(used_sparse)
        assert rep_t.abstentions == {"orphan_low_dominance": n_tied}
        np.testing.assert_array_equal(out_t, seg_tied)

        # Many-neighbor orphan exact affinity weights group contacts in O(N log N)
        # without per-neighbor scalar masking across `other`.
        comparisons = [0]

        class _CountArray(np.ndarray):
            def __eq__(self, other):
                if np.isscalar(other) and other > 1:
                    comparisons[0] += self.size
                return super().__eq__(other)

        def counted_exact(vol, orphan, aff, flats=None):
            assert flats is not None
            vol.compact = vol.compact.view(_CountArray)
            return orig_exact(vol, orphan, aff, flats)

        for n_nbrs in (256, 512, 1024):
            seg_mn = np.zeros((3, 4, 2 * n_nbrs + 1), dtype=np.int32)
            seg_mn[1, 1, 1::2] = 1
            seg_mn[1, 2, 1::2] = np.arange(2, n_nbrs + 2)
            cls_mn = classify_segments(seg_mn)
            for k_d in (2, 3):
                cls_mn[k_d] = dataclasses.replace(cls_mn[k_d], cell_type="dendrite")
            aff_mn = np.ones((3, *seg_mn.shape), dtype=np.float32)
            comparisons[0] = 0
            monkeypatch.setattr(ec_mod, "_exact_orphan_neighbor_weights", counted_exact)
            _, rep_mn = correct_by_cell_type(seg_mn, aff_mn, classification=cls_mn)
            monkeypatch.setattr(ec_mod, "_exact_orphan_neighbor_weights", orig_exact)
            assert comparisons[0] == 0
            assert rep_mn.abstentions == {"orphan_low_dominance": 1}

        vol_mn = mc._load_volume(seg_mn[:, :, :130], (30.0, 6.0, 6.0))
        aff_mn_rand = np.random.default_rng(19).random((3, 3, 4, 130), dtype=np.float32)
        flats_mn = np.flatnonzero(vol_mn.compact.reshape(-1) == 1)
        for storage in ("destination", "source"):
            af_obj = ec_mod._Affinity(aff_mn_rand, vol_mn.compact.shape, "zyx", storage)
            assert ec_mod._exact_orphan_neighbor_weights(
                vol_mn, 1, af_obj, flats_mn
            ) == ec_mod._exact_orphan_neighbor_weights(vol_mn, 1, af_obj, None)

    def test_extreme_finite_resolutions_rejected_without_runtime_warnings(self):
        """Numerically unrepresentable spacings or extreme anisotropies raise ValueError cleanly."""
        seg = np.ones((3, 3, 3), dtype=np.uint8)
        for bad in (1e-170, 1e-7, 1e10, 1e39):
            with pytest.raises(ValueError, match="resolution values must lie"):
                classify_segments(seg, resolution=(bad, bad, bad))
        for bad_aniso in (
            (1e9, 1e-6, 1e-6),
            (1e-6, 1e9, 1e-6),
            (1e-6, 1e-6, 1e9),
            (1e-6, 1e9, 1e9),
            (100.00000000005, 1.0, 1.0),
            (101.0, 1.0, 1.0),
        ):
            with pytest.raises(ValueError, match="anisotropy"):
                classify_segments(seg, resolution=bad_aniso)
            with pytest.raises(ValueError, match="anisotropy"):
                correct_by_cell_type(seg, resolution=bad_aniso)

        # Two-voxel diagonal configuration under max supported anisotropy (100:1)
        # must stay finite, strictly positive on l3_um, and never ZeroDivisionError or hang.
        seg_diag = np.zeros((2, 2, 2), dtype=np.uint8)
        seg_diag[0, 0, 0] = 1
        seg_diag[1, 0, 1] = 1
        for ok in (
            (1e-6, 1e-6, 1e-6),
            (1e9, 1e9, 1e9),
            (100.0, 1.0, 1.0),
            (1.0, 100.0, 100.0),
            (100.0 * 1e-6, 1e-6, 1e-6),
            (1e9, 1e7, 1e7),
        ):
            for arr in (seg, seg_diag):
                recs = classify_segments(arr, resolution=ok)
                assert recs[1].l3_um > 0.0
                assert np.isfinite(recs[1].elongation) and np.isfinite(recs[1].flatness)
                out, _ = correct_by_cell_type(arr, resolution=ok, classification=recs)
                np.testing.assert_array_equal(out, arr)

    def test_sheetness_physical_ball_is_invariant_to_all_48_transforms(self):
        """Exact binary-rational physical-ball membership keeps sheetness bit-invariant under O_h."""
        import itertools

        seg = (np.random.default_rng(20).random((1, 200, 200)) < 0.2).astype(np.uint8)
        res = (185.12820512820514, 925.6410256410257, 689.9320853653198)
        ref = classify_segments(seg, res)[1]
        for perm in itertools.permutations((0, 1, 2)):
            rp = tuple(res[k] for k in perm)
            base_p = np.transpose(seg, perm)
            for flips in itertools.product((1, -1), repeat=3):
                arr = np.ascontiguousarray(base_p[tuple(slice(None, None, f) for f in flips)])
                rec = classify_segments(arr, rp)[1]
                assert rec.core_voxels == ref.core_voxels
                assert rec.r_med_nm == ref.r_med_nm
                assert rec.sheet_fraction == ref.sheet_fraction
                assert rec.cell_type == ref.cell_type

    def test_inclusive_contact_area_um2_boundary_matches_exact_area(self):
        """Contact-area threshold must compare in um^2 so inclusive bounds match exact areas."""
        res = (8.0, 8.0, 8.0)
        # 255 faces (15 x 17) -> 16,320 nm^2 == 0.01632 um^2;
        # 150 faces (10 x 15) -> 9,600 nm^2 == 0.0096 um^2.
        for height, width, exact_um2 in ((15, 17, 0.01632), (10, 15, 0.0096)):
            seg = np.zeros((height + 8, width + 8, 36), dtype=np.int32)
            seg[4 : 4 + height, 4 : 4 + width, 4:14] = 2
            seg[4 : 4 + height, 4 : 4 + width, 14:32] = 1
            cls = classify_segments(seg, resolution=res)
            cls[1] = dataclasses.replace(cls[1], cell_type="dendrite")
            cls[2] = dataclasses.replace(cls[2], cell_type="abstain")
            base_cfg = CellTypeECConfig(
                orphan_min_contact_area_um2=exact_um2,
                orphan_max_contact_extent_um=1.0,
                orphan_max_extent_um=1.0,
            )
            _, rep_eq = correct_by_cell_type(
                seg, resolution=res, classification=cls, config=base_cfg
            )
            assert rep_eq.dendrite_merges_applied == 1

            hi_cfg = dataclasses.replace(
                base_cfg, orphan_min_contact_area_um2=float(np.nextafter(exact_um2, 1.0))
            )
            _, rep_hi = correct_by_cell_type(seg, resolution=res, classification=cls, config=hi_cfg)
            assert rep_hi.dendrite_merges_applied == 0
            assert rep_hi.abstentions == {"orphan_small_contact": 1}

    def test_omegaconf_listconfig_works_in_decode_pipeline_and_graph(self):
        """OmegaConf ListConfig sequences must work for resolution and orphan_volume_range_um3."""
        from omegaconf import OmegaConf

        from connectomics.decoding.graph import run_decode_graph

        seg = np.zeros((24, 24, 34), dtype=np.int32)
        seg[4:14, 4:14, 4:14] = 2
        seg[4:14, 4:14, 14:30] = 1
        step_cfg = OmegaConf.create(
            [
                {
                    "name": "correct_by_cell_type",
                    "kwargs": {
                        "resolution": [8, 8, 8],
                        "config": {
                            "orphan_volume_range_um3": [0, 0.000512],
                            "morphology": {"min_voxels": 100},
                        },
                    },
                }
            ]
        )
        out_pipe = apply_decode_pipeline(seg[None], step_cfg)
        assert out_pipe.shape == (1, *seg.shape)

        graph_cfg = OmegaConf.create(
            {
                "nodes": [
                    {
                        "name": "ec",
                        "op": "correct_by_cell_type",
                        "inputs": ["raw"],
                        "kwargs": {
                            "resolution": [8, 8, 8],
                            "config": {
                                "orphan_volume_range_um3": [0, 0.000512],
                                "morphology": {"min_voxels": 100},
                            },
                        },
                    }
                ],
                "output": "ec",
            }
        )
        out_graph = run_decode_graph(seg[None], graph_cfg)
        np.testing.assert_array_equal(out_graph, out_pipe)

    def test_config_rejects_nan_and_out_of_range_thresholds(self):
        from connectomics.decoding.morph_celltype_ec import decode_cell_type_correction

        for field_name in (
            "cut_low_affinity",
            "cut_veto_affinity",
            "split_min_affinity",
            "orphan_min_affinity",
            "orphan_min_contact_dominance",
        ):
            for bad in (
                float("nan"),
                float("inf"),
                float("-inf"),
                -0.01,
                1.01,
                True,
                np.bool_(True),
            ):
                with pytest.raises(ValueError):
                    CellTypeECConfig(**{field_name: bad})
        for int_field in (
            "cut_min_core_voxels",
            "cut_min_side_voxels",
            "cut_max_voxels",
            "orphan_min_voxels",
            "orphan_max_voxels",
            "orphan_max_contact_patches",
        ):
            for bad in (
                float("nan"),
                float("inf"),
                float("-inf"),
                1.5,
                True,
                np.bool_(True),
                0,
                -1,
            ):
                with pytest.raises(ValueError):
                    CellTypeECConfig(**{int_field: bad})
        for bad in (float("nan"), float("inf"), float("-inf"), 1.5, True, np.bool_(True), -1):
            with pytest.raises(ValueError):
                CellTypeECConfig(orphan_max_border_faces=bad)
        with pytest.raises(ValueError, match="cut_low_affinity"):
            CellTypeECConfig(cut_low_affinity=0.8, cut_veto_affinity=0.7)
        with pytest.raises(ValueError):
            CellTypeECConfig(orphan_max_contact_extent_um=float("nan"))
        with pytest.raises(ValueError):
            CellTypeECConfig(orphan_volume_range_um3=(float("nan"), 1.0))
        with pytest.raises(TypeError):
            CellTypeECConfig(orphan_volume_range_um3={0: 0.0, 1: float("nan")})
        if np.dtype(np.longdouble) != np.dtype(np.float64):
            with pytest.raises(TypeError):
                CellTypeECConfig(orphan_min_affinity=np.longdouble(0.5))
        for int_field in ("min_voxels", "min_extent_voxels", "min_core_voxels"):
            for bad in (
                float("nan"),
                float("inf"),
                float("-inf"),
                1.5,
                True,
                np.bool_(True),
                0,
                -1,
            ):
                with pytest.raises(ValueError):
                    MorphCellTypeConfig(**{int_field: bad})
        with pytest.raises(ValueError):
            MorphCellTypeConfig(min_extent_um=float("nan"))
        with pytest.raises(ValueError):
            MorphCellTypeConfig(glia_min_sheet_fraction=1.5)

        seg = np.ones((4, 4, 4), dtype=np.uint8)
        for bad_res in ("888", {0: 8, 1: 8, 2: 8}, (True, 8, 8), (np.bool_(True), 8, 8)):
            with pytest.raises((TypeError, ValueError)):
                classify_segments(seg, resolution=bad_res)
            with pytest.raises((TypeError, ValueError)):
                decode_cell_type_correction(seg, resolution=bad_res)
        for bad_morph in (False, 0, "bad", [1, 2]):
            with pytest.raises(TypeError):
                decode_cell_type_correction(seg, config={"morphology": bad_morph})
        with pytest.raises(TypeError):
            classify_segments(seg, config=False)
        with pytest.raises(TypeError):
            correct_by_cell_type(seg, config=False)
        with pytest.raises(TypeError):
            decode_cell_type_correction(seg, config=False)

    def test_cut_max_voxels_scoped_to_axon_cutting_only(self):
        """`cut_max_voxels` caps false-merge cutting and never suppresses split merging."""
        z, y, x = np.ogrid[:17, :17, :460]
        seg = (((z - 8) ** 2 + (y - 8) ** 2 <= 16) * ((x < 225) + 2 * (x >= 235))).astype(np.uint8)
        for enable_cut, enable_merge, cap, exp_merges, exp_abstentions in (
            (False, True, 5_000_000, 1, {}),
            (False, True, 10_000, 1, {}),
            (False, False, 10_000, 0, {}),
            (True, True, 10_000, 1, {"axon_too_large": 2}),
            (True, False, 10_000, 0, {"axon_too_large": 2}),
        ):
            _, report = correct_by_cell_type(
                seg,
                resolution=(10.0, 10.0, 10.0),
                config=CellTypeECConfig(
                    enable_axon_cut=enable_cut,
                    enable_axon_split_merge=enable_merge,
                    cut_max_voxels=cap,
                ),
            )
            assert report.axon_merges_applied == exp_merges
            assert report.abstentions == exp_abstentions

    def test_empty_and_single_label_volumes(self):
        for seg in (np.zeros((6, 16, 16), np.uint32), np.ones((6, 16, 16), np.uint32)):
            out, report = correct_by_cell_type(seg, resolution=RES)
            np.testing.assert_array_equal(out, seg)
            assert report.edits == []

    def test_registered_as_a_decode_step(self):
        seg, gt = _bridged_axons()
        step = get_decoder("correct_by_cell_type")
        out = step([seg[None]], affinity=_affinity(gt), resolution=list(RES))
        assert out.shape == (1, *seg.shape)
        assert len(np.unique(out)) == 3
        untouched = step([seg], config={"enable_axon_cut": False, "morphology": {"min_voxels": 1}})
        np.testing.assert_array_equal(untouched, seg)

    def test_batched_decode_pipeline_preserves_int64_to_uint64_widening(self):
        from connectomics.decoding.graph import _stack_batch_outputs

        seg, gt = _bridged_axons()
        top = np.iinfo(np.int64).max
        sample0 = (seg > 0).astype(np.int64) * top
        sample1 = np.zeros_like(sample0)
        batch = np.stack([sample0, sample1])[:, None]
        out = apply_decode_pipeline(batch, [{"name": "correct_by_cell_type"}])
        assert out.dtype == np.uint64
        assert np.unique(out[0]).tolist() == [0, int(top), int(top) + 1]
        assert np.unique(out[1]).tolist() == [0]
        assert _purity(out[0, 0], gt) > 0.95

        # Mixed int64 + uint64 + bool also preserves lossless uint64 (never float64),
        # while mixing negative int64 + uint64 raises OverflowError.
        mixed = _stack_batch_outputs(
            [
                np.array([top], dtype=np.int64),
                np.array([top + 1], dtype=np.uint64),
                np.array([True], dtype=bool),
            ]
        )
        assert mixed.dtype == np.uint64
        assert [int(x) for x in mixed[:, 0]] == [top, top + 1, 1]
        with pytest.raises(OverflowError):
            _stack_batch_outputs(
                [
                    np.array([-1], dtype=np.int64),
                    np.array([top + 1], dtype=np.uint64),
                    np.array([True], dtype=bool),
                ]
            )
