import numpy as np
import pytest

from connectomics.error_correction.threshold_crossings import (
    ThresholdCrossingConfig,
    regroup_parent,
    regroup_volume,
)

SPACING = (50.0, 50.0, 50.0)  # nm; 1 um = 20 voxels
SHAPE = (9, 121, 121)
C = 60  # crossing centre (y, x)
R = 3  # tube half-width in voxels


def _line(points):
    verts = np.asarray(points, dtype=float)
    edges = np.stack([np.arange(len(verts) - 1), np.arange(1, len(verts))], 1)
    return verts, edges


def _cross():
    """Two straight tubes crossing at the centre, merged into base label 1; the fine level cuts them into four arms."""
    base = np.zeros(SHAPE, np.uint32)
    base[:, C - R : C + R + 1, 2:119] = 1  # tube A along x
    base[:, 2:119, C - R : C + R + 1] = 1  # tube B along y
    fine = np.zeros_like(base)
    yy, xx = np.meshgrid(np.arange(SHAPE[1]), np.arange(SHAPE[2]), indexing="ij")
    # four arms by quadrant of the larger offset from the centre
    arm = np.where(np.abs(xx - C) >= np.abs(yy - C), np.where(xx < C, 1, 2), np.where(yy < C, 3, 4))
    fine[base > 0] = np.broadcast_to(arm, SHAPE)[base > 0]
    # skeleton: the two centre lines, sharing the centre vertex (degree 4)
    a = [(4, C, x) for x in range(3, 119)]
    b = [(4, y, C) for y in range(3, 119) if y != C]
    verts = np.asarray(a + b, dtype=float)
    centre = a.index((4, C, C))
    edges = [(i, i + 1) for i in range(len(a) - 1)]
    nb = [len(a) + i for i in range(len(b))]
    split_at = next(i for i, p in enumerate(b) if p[1] > C)
    edges += [(nb[i], nb[i + 1]) for i in range(len(b) - 1) if i + 1 != split_at]
    edges += [(nb[split_at - 1], centre), (centre, nb[split_at])]
    return base, fine, verts, np.asarray(edges)


def test_crossing_regroups_four_arms_into_two_straight_neurites():
    base, fine, verts, edges = _cross()
    labels, rec = regroup_parent(base == 1, fine, verts, edges, SPACING)
    assert rec["decision"] == "split" and rec["groups"] == 2
    g = rec["group_of_piece"]
    assert g["1"] == g["2"] and g["3"] == g["4"] and g["1"] != g["3"]
    assert {(j["a"], j["b"]) for j in rec["joins"]} | {(j["b"], j["a"]) for j in rec["joins"]} >= {
        (1, 2),
        (3, 4),
    }
    assert all(j["angle_deg"] < 5 for j in rec["joins"])
    assert np.array_equal(labels > 0, base == 1)
    # arms 3 and 4 do not touch: arm 2 keeps the crossing voxels between them
    assert not any({3, 4} == {u, v} for u, v, _ in rec.get("contacts", []))


def test_no_split_when_fine_level_does_not_cut():
    base, _, verts, edges = _cross()
    labels, rec = regroup_parent(base == 1, base.copy(), verts, edges, SPACING)
    assert labels is None and rec["decision"] == "fewer than 2 fine pieces"


def test_straight_tube_cut_in_two_with_blob_regroups_into_one():
    base = np.zeros(SHAPE, np.uint32)
    base[:, C - R : C + R + 1, 2:119] = 1
    base[:, C + R + 1 : C + R + 12, C - 4 : C + 5] = 1  # short side bump (< 1 um backbone)
    fine = np.zeros_like(base)
    fine[:, :, :C][base[:, :, :C] > 0] = 1
    fine[:, :, C:][base[:, :, C:] > 0] = 2
    fine[:, C + R + 1 : C + R + 12, C - 4 : C + 5] = 3
    a = [(4, C, x) for x in range(3, 119)]
    bump = [(4, y, C) for y in range(C + 1, C + R + 11)]
    verts = np.asarray(a + bump, dtype=float)
    edges = [(i, i + 1) for i in range(len(a) - 1)]
    edges += [(a.index((4, C, C)), len(a))] + [
        (len(a) + i, len(a) + i + 1) for i in range(len(bump) - 1)
    ]
    labels, rec = regroup_parent(base == 1, fine, verts, np.asarray(edges), SPACING)
    assert labels is None and rec["decision"] == "regrouped into one"
    assert rec["backbones"]["3"]["blob"] is True


def test_volume_conserves_parent_and_leaves_other_labels():
    base, fine, verts, edges = _cross()
    base[:, 110:118, 100:118] = np.where(
        base[:, 110:118, 100:118] == 0, 7, base[:, 110:118, 100:118]
    )
    fine = np.where(base == 7, 99, fine)
    before = base.copy()
    out, rec = regroup_volume(base, fine, {1: (verts, edges)}, SPACING, ThresholdCrossingConfig())
    assert np.array_equal(base, before)
    assert np.array_equal(out == 7, base == 7)
    assert np.array_equal(out > 0, base > 0)
    ids = set(np.unique(out[base == 1]).tolist())
    assert len(ids) == 2 and 1 in ids
    assert rec["summary"]["split"] == 1 and rec["parents"]["1"]["groups_ge_floor"] == 2


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        regroup_volume(np.zeros((2, 2, 2), np.uint32), np.zeros((2, 2, 3), np.uint32), {}, SPACING)


def _t_branch():
    """A trunk along x with a branch along y from its middle; the fine level cuts the trunk mid-way and cuts the branch off."""
    base = np.zeros(SHAPE, np.uint32)
    base[:, C - R : C + R + 1, 2:119] = 1
    base[:, 2 : C - R, C - R : C + R + 1] = 1
    fine = np.zeros_like(base)
    trunk = np.zeros(SHAPE, bool)
    trunk[:, C - R : C + R + 1, 2:119] = True
    fine[trunk & (np.arange(SHAPE[2]) < 40)] = 1
    fine[trunk & (np.arange(SHAPE[2]) >= 40)] = 2
    fine[(base == 1) & ~trunk] = 3
    a = [(4, C, x) for x in range(3, 119)]
    b = [(4, y, C) for y in range(C - 1, 2, -1)]
    verts = np.asarray(a + b, dtype=float)
    edges = [(i, i + 1) for i in range(len(a) - 1)]
    edges += [(a.index((4, C, C)), len(a))] + [
        (len(a) + i, len(a) + i + 1) for i in range(len(b) - 1)
    ]
    return base, fine, verts, np.asarray(edges)


def test_branch_ending_on_a_trunk_joins_the_trunk_graph():
    """A T: the trunk is cut mid-way and the branch cut off; the branch ends on the trunk, so it is a branch of the same
    neuron and all three pieces form one main graph."""
    base, fine, verts, edges = _t_branch()
    no_joins = ThresholdCrossingConfig(
        gap_um=0.0
    )  # isolate rule 4 from the backbone joins of rule 5
    labels, rec = regroup_parent(base == 1, fine, verts, edges, SPACING, no_joins)
    t = rec["trajectory"]
    assert (
        rec["decision"] == "regrouped into one"
        and len(t["trajectories"]) == 1
        and t["side_branches"] == 1
    )
    assert len(t["pairs"]) == 1 and t["pairs"][0]["angle_deg"] < 5
    off = ThresholdCrossingConfig(gap_um=0.0, trajectory_check=False)
    _, rec_off = regroup_parent(base == 1, fine, verts, edges, SPACING, off)
    assert rec_off["groups"] == 3


def test_trajectory_check_keeps_parallel_neurites_apart():
    base = np.zeros(SHAPE, np.uint32)
    base[:, C - 8 : C - 1, 2:119] = 1  # tube 1 centred on y = C - 5
    base[:, C + 2 : C + 9, 2:119] = 1  # tube 2 centred on y = C + 5
    base[:, C - 2 : C + 3, C - 2 : C + 3] = 1  # contact bridge
    fine = np.zeros_like(base)
    rows = np.arange(SHAPE[1])[None, :, None]
    fine[(base == 1) & (rows < C)] = 1
    fine[(base == 1) & (rows >= C)] = 2
    l1 = [(4, C - 5, x) for x in range(3, 119)]
    l2 = [(4, C + 5, x) for x in range(3, 119)]
    rung = [(4, y, C) for y in range(C - 4, C + 5)]
    verts = np.asarray(l1 + l2 + rung, dtype=float)
    n1, n2 = len(l1), len(l2)
    edges = [(i, i + 1) for i in range(n1 - 1)] + [(n1 + i, n1 + i + 1) for i in range(n2 - 1)]
    r0 = n1 + n2
    edges += [(r0 + i, r0 + i + 1) for i in range(len(rung) - 1)]
    edges += [(l1.index((4, C - 5, C)), r0), (r0 + len(rung) - 1, n1 + l2.index((4, C + 5, C)))]
    labels, rec = regroup_parent(base == 1, fine, verts, np.asarray(edges), SPACING)
    assert rec["decision"] == "split" and rec["groups"] == 2
    t = rec["trajectory"]
    # the rung is a spur shorter than blob_um; each tube pairs with itself through the hub, never with the other tube
    assert len(t["trajectories"]) == 2 and all(p["offset_um"] < 0.1 for p in t["pairs"])
    assert t["piece_trajectory"]["1"][0] != t["piece_trajectory"]["2"][0]


def test_crossing_skeletonised_as_two_junctions_is_decomposed_into_two_trajectories():
    """TEASAR-style X: the vertical line meets the horizontal one at two degree-3 nodes 0.5 um apart."""
    base, fine, _, _ = _cross()
    a = [(4, C, x) for x in range(3, 119)]
    top = [(4, y, C) for y in range(3, C - R)]
    bottom = [(4, y, C) for y in range(C + R + 1, 119)]
    verts = np.asarray(a + top + bottom, dtype=float)
    edges = [(i, i + 1) for i in range(len(a) - 1)]
    t0, b0 = len(a), len(a) + len(top)
    edges += [(t0 + i, t0 + i + 1) for i in range(len(top) - 1)]
    edges += [(b0 + i, b0 + i + 1) for i in range(len(bottom) - 1)]
    edges += [(t0 + len(top) - 1, a.index((4, C, C - 5))), (a.index((4, C, C + 5)), b0)]
    labels, rec = regroup_parent(base == 1, fine, verts, np.asarray(edges), SPACING)
    t = rec["trajectory"]
    assert t["hubs"] == 1 and len(t["trajectories"]) == 2
    assert [p["angle_deg"] < 10 for p in t["pairs"]] == [True, True]
    assert rec["decision"] == "split" and rec["groups"] == 2
    g = rec["group_of_piece"]
    assert g["1"] == g["2"] and g["3"] == g["4"] and g["1"] != g["3"]
    assert np.array_equal(labels > 0, base == 1)


def test_pieces_of_different_trajectories_are_never_merged():
    """With the decomposition, no backbone join crosses trajectories, even with a huge join gap and angle."""
    base, fine, verts, edges = _cross()
    loose = ThresholdCrossingConfig(gap_um=50.0, continuation_deg=179.0, line_deg=180.0)
    _, rec = regroup_parent(base == 1, fine, verts, edges, SPACING, loose)
    pt = rec["trajectory"]["piece_trajectory"]
    assert rec["group_of_piece"]["1"] != rec["group_of_piece"]["3"] and rec["groups"] >= 2
    assert all(pt[str(j["a"])][0] == pt[str(j["b"])][0] for j in rec["joins"])


def _with_spurs(verts, edges, spurs):
    """Attach short straight side branches (vertex index, (dy, dx), n vertices) to a skeleton."""
    verts, edges = [tuple(v) for v in verts], [tuple(e) for e in edges]
    for at, (dy, dx), n in spurs:
        prev = at
        for k in range(1, n + 1):
            z, y, x = verts[at]
            verts.append((z, y + dy * k, x + dx * k))
            edges.append((prev, len(verts) - 1))
            prev = len(verts) - 1
    return np.asarray(verts, float), np.asarray(edges)


def test_spur_pruning_removes_side_hubs_and_keeps_the_crossing():
    """Spurs of 0.4 um along each arm add hubs and trajectories; pruning them leaves the two crossing neurites."""
    base, fine, verts, edges = _cross()

    def a_at(x):
        return int(x - 3)  # index of (4, C, x) on line a

    spurs = [(a_at(x), (1, 0), 8) for x in (20, 40, 80, 100)]
    v2, e2 = _with_spurs(verts, edges, spurs)
    _, rec0 = regroup_parent(base == 1, fine, v2, e2, SPACING, ThresholdCrossingConfig(spur_um=0.0))
    assert rec0["trajectory"]["hubs"] == 5 and rec0["trajectory"]["spurs_pruned"] == 0
    labels, rec = regroup_parent(
        base == 1, fine, v2, e2, SPACING, ThresholdCrossingConfig(spur_um=1.0)
    )
    t = rec["trajectory"]
    assert t["spurs_pruned"] == 4 and t["hubs"] == 1 and len(t["trajectories"]) == 2
    assert rec["decision"] == "split" and rec["groups"] == 2
    g = rec["group_of_piece"]
    assert g["1"] == g["2"] and g["3"] == g["4"] and g["1"] != g["3"]
    assert np.array_equal(labels > 0, base == 1)


def test_spur_pruning_never_removes_every_arm_of_a_junction():
    """A Y of three short arms: pruning stops at degree 2, so one path through the junction survives."""
    from connectomics.error_correction.threshold_crossings import _adjacency, _prune_spurs

    pts = (
        [(0, 0, 0)]
        + [(0, 0, k) for k in range(1, 6)]
        + [(0, k, 0) for k in range(1, 4)]
        + [(0, -k, 0) for k in range(1, 5)]
    )
    edges = (
        [(0, 1)]
        + [(k, k + 1) for k in range(1, 5)]
        + [(0, 6), (6, 7), (7, 8), (0, 9)]
        + [(k, k + 1) for k in range(9, 12)]
    )
    xyz = np.asarray(pts, float) * 0.05
    adj, n = _prune_spurs(_adjacency(len(xyz), np.asarray(edges), xyz), xyz, 1.0)
    assert n == 1 and len(adj[0]) == 2 and not adj[6]


def test_hub_skip_fits_past_a_kinked_crossing():
    """The vertical neurite's skeleton runs on x = C + 4 and kinks diagonally into the crossing over its last 0.28 um on both
    sides; a fit that starts 0.3 um from the hub sees the straight neurite, a fit from the hub sees the kink."""
    base, fine, _, _ = _cross()
    a = [(4, C, x) for x in range(3, 119)]
    top = [(4, y, C + 4) for y in range(3, C - 4)] + [(4, C - 4 + k, C + 4 - k) for k in range(4)]
    bottom = [(4, y, C + 4) for y in range(118, C + 4, -1)] + [
        (4, C + 4 - k, C + 4 - k) for k in range(4)
    ]
    verts = np.asarray(a + top + bottom, dtype=float)
    centre = a.index((4, C, C))
    t0, b0 = len(a), len(a) + len(top)
    edges = [(i, i + 1) for i in range(len(a) - 1)]
    edges += [(t0 + i, t0 + i + 1) for i in range(len(top) - 1)] + [(t0 + len(top) - 1, centre)]
    edges += [(b0 + i, b0 + i + 1) for i in range(len(bottom) - 1)] + [
        (b0 + len(bottom) - 1, centre)
    ]
    edges = np.asarray(edges)
    _, plain = regroup_parent(
        base == 1, fine, verts, edges, SPACING, ThresholdCrossingConfig(hub_skip_um=0.0)
    )
    _, skip = regroup_parent(
        base == 1, fine, verts, edges, SPACING, ThresholdCrossingConfig(hub_skip_um=0.3)
    )
    t = skip["trajectory"]
    assert (
        len(t["trajectories"]) == 2
        and len(t["pairs"]) == 2
        and all(p["angle_deg"] < 10 for p in t["pairs"])
    )
    assert len(plain["trajectory"]["pairs"]) < 2
    g = skip["group_of_piece"]
    assert skip["groups"] == 2 and g["1"] == g["2"] and g["3"] == g["4"] and g["1"] != g["3"]


def _polyline(points, step=1.0):
    pts = []
    for (y0, x0), (y1, x1) in zip(points, points[1:]):
        n = max(1, int(round(np.hypot(y1 - y0, x1 - x0) / step)))
        pts += [(y0 + (y1 - y0) * k / n, x0 + (x1 - x0) * k / n) for k in range(n)]
    return pts + [points[-1]]


def _spiny_dendrite_and_axon(axon_head_in_dendrite_piece=False):
    """A dendrite (piece 1) with two 2 um spines (2, 3), and an axon that passes it with two 40 deg bends (pieces 4, 5), joined to
    it by a 1.5 um contact bridge that belongs to piece 1. Optionally the fine level also leaves piece 4 inside piece 1."""
    shape = (9, 241, 241)
    h0 = np.arctan2(-60.0, 80.0)
    q0, q1 = (150.0, 20.0), (90.0, 100.0)
    q2 = (q1[0] + 80 * np.sin(h0 + np.radians(40)), q1[1] + 80 * np.cos(h0 + np.radians(40)))
    q3 = (q2[0] + 50 * np.sin(h0 + np.radians(80)), q2[1] + 50 * np.cos(h0 + np.radians(80)))
    lines = {
        1: [(60.0, 2.0), (60.0, 238.0)],
        2: [(60.0, 50.0), (20.0, 50.0)],
        3: [(60.0, 150.0), (20.0, 150.0)],
        4: [q0, q1, q2],
        5: [q2, q3],
        6: [(60.0, 100.0), q1],
    }
    yy, xx = np.mgrid[: shape[1], : shape[2]].astype(float)
    dist = np.full((len(lines),) + shape[1:], np.inf)
    for k, pl in enumerate(lines.values()):
        for (y0, x0), (y1, x1) in zip(pl, pl[1:]):
            d = np.array([y1 - y0, x1 - x0])
            L2 = float(d @ d)
            t = np.clip(((yy - y0) * d[0] + (xx - x0) * d[1]) / L2, 0, 1)
            dist[k] = np.minimum(dist[k], np.hypot(yy - y0 - t * d[0], xx - x0 - t * d[1]))
    inside = dist.min(0) <= 3
    lab2d = np.where(inside, np.array(list(lines))[dist.argmin(0)], 0)
    lab2d[lab2d == 6] = 1  # the contact bridge belongs to the dendrite piece
    if axon_head_in_dendrite_piece:
        lab2d[lab2d == 4] = 1
    base = np.broadcast_to(inside, shape).astype(np.uint32)
    fine = np.broadcast_to(lab2d, shape).astype(np.uint32).copy()
    verts, edges, part = [], [], []

    def add(pl, at=None):
        pts = _polyline(pl)
        first = len(verts)
        for k, (y, x) in enumerate(pts):
            if k == 0 and at is not None:
                continue
            verts.append((4, y, x))
            part.append(len(set(part)) if k == (1 if at is not None else 0) else part[-1])
            prev = at if (k == 1 and at is not None) else len(verts) - 2
            if k > 0:
                edges.append((prev, len(verts) - 1))
        return first

    d0 = add(lines[1])
    dend = [(y, x) for _, y, x in verts]
    add(lines[2], d0 + int(np.argmin([abs(x - 50) for _, x in dend])))
    add(lines[3], d0 + int(np.argmin([abs(x - 150) for _, x in dend])))
    a0 = add([q0, q1, q2, q3])
    axon = [(y, x) for _, y, x in verts[a0:]]
    a_q1 = a0 + int(np.argmin([np.hypot(y - q1[0], x - q1[1]) for y, x in axon]))
    add([(60.0, 100.0), q1], d0 + int(np.argmin([abs(x - 100) for _, x in dend])))
    edges.append((len(verts) - 1, a_q1))
    # skeleton radius (um): dendrite shaft 0.25, spines 0.06, axon 0.08, bridge 0.06 (parts in the order added)
    radii = np.asarray([0.25, 0.06, 0.06, 0.08, 0.06])[np.asarray(part)]
    _spiny_dendrite_and_axon.radii = radii
    return base, fine, np.asarray(verts, float), np.asarray(edges), q0


def test_axon_touching_a_spiny_dendrite_is_its_own_graph_through_moderate_bends():
    """DW's 4870 pattern. The fine level cuts the axon in two at a bend. Two main graphs result: the dendrite with its spines
    and the bridge, and the whole axon."""
    base, fine, verts, edges, _ = _spiny_dendrite_and_axon()
    labels, rec = regroup_parent(base == 1, fine, verts, edges, SPACING)
    t = rec["trajectory"]
    assert len(t["trajectories"]) == 2
    g = rec["group_of_piece"]
    assert rec["groups"] == 2 and g["1"] == g["2"] == g["3"] and g["4"] == g["5"] != g["1"]
    assert np.array_equal(labels > 0, base == 1)


def test_piece_spanning_both_main_graphs_is_split_by_nearest_graph():
    """DW's 2976 pattern: the fine level leaves the axon's first half inside the dendrite piece, so no regrouping of whole pieces
    can separate it. Rule 4b splits that piece between the two main graphs."""
    base, fine, verts, edges, q0 = _spiny_dendrite_and_axon(axon_head_in_dendrite_piece=True)
    labels, rec = regroup_parent(base == 1, fine, verts, edges, SPACING)
    m = rec["trajectory"]["mixed_split"]
    assert len(m) == 1 and m[0]["piece"] == 1 and min(m[0]["skeleton_um"].values()) > 5
    assert rec["groups"] == 2 and np.array_equal(labels > 0, base == 1)
    head = labels[4, int(q0[0]), int(q0[1]) + 3]  # inside the axon's first half
    tail = labels[4][fine[4] == 5]
    dend = labels[4, 60, 230]
    assert head == np.bincount(tail).argmax() != dend
    off_labels, off = regroup_parent(
        base == 1, fine, verts, edges, SPACING, ThresholdCrossingConfig(mixed_um=0.0)
    )
    assert "mixed_split" not in off["trajectory"]
    assert (
        off_labels[4, int(q0[0]), int(q0[1]) + 3] == off_labels[4, 60, 230]
    )  # without 4b the axon head stays with the dendrite


def test_spines_are_labelled_by_width_and_length_and_the_dendrite_backbone_is_found():
    """Rule 4a: the two thin 2 um perpendicular stubs are spines of the dendrite; the thin axon is too long to be one; the bridge
    is not terminal. Each main graph has a backbone and a caliber from its backbone radius."""
    base, fine, verts, edges, _ = _spiny_dendrite_and_axon()
    radii = _spiny_dendrite_and_axon.radii
    from connectomics.error_correction.threshold_crossings import (
        KIND_NAMES,
        _adjacency,
        _trajectories,
    )

    sp = np.asarray(SPACING) / 1000
    xyz = verts * sp
    cfg = ThresholdCrossingConfig(spine_width_check=True)
    vt, rec = _trajectories(_adjacency(len(xyz), edges, xyz), xyz, cfg, radii)
    rec["spines"] = [s for s in rec["spines"] if s["by"] == "width"]
    assert len(rec["spines"]) == 2 and all(
        1.5 < s["length_um"] <= 2.1 and s["radius_um"] == 0.06 for s in rec["spines"]
    )
    g = {t["caliber"]: t for t in rec["trajectories"]}
    assert set(g) == {"dendrite", "axon"}
    # two width spines, plus the 1.5 um contact bridge, which ends on the dendrite and reads as a structural spine (rule 4c)
    assert g["dendrite"]["spines"] == 3 and g["axon"]["spines"] == 0
    assert g["dendrite"]["backbone_um"] > 10 and g["dendrite"]["backbone_radius_um"] == 0.25
    kind = rec["vertex_kind"]
    assert {s["graph"] for s in rec["spines"]} == {g["dendrite"]["id"]}
    assert (
        (kind == KIND_NAMES.index("backbone")).sum()
        > (kind == KIND_NAMES.index("spine")).sum()
        > 50
    )
    # without radii nothing is called a spine, and the grouping of pieces is unchanged
    _, rec0 = _trajectories(_adjacency(len(xyz), edges, xyz), xyz, cfg)
    assert not [s for s in rec0["spines"] if s["by"] == "width"] and all(
        t["caliber"] is None for t in rec0["trajectories"]
    )
    labels, r1 = regroup_parent(base == 1, fine, verts, edges, SPACING, cfg, radii)
    assert (
        r1["groups"] == 2
        and r1["group_of_piece"]["1"] == r1["group_of_piece"]["2"] == r1["group_of_piece"]["3"]
    )
    assert r1["trajectory"]["vertex_kinds"]["spine"] > 50 and "vertex_kind" not in r1["trajectory"]
    # the bridge's far end, on the axon, is where the two main graphs meet
    gc = [c for c in rec["cross_areas"] if c["kind"] == "graph contact"]
    assert len(gc) == 1 and {gc[0]["graph"], gc[0]["onto_graph"]} == {0, 1}


def _graph(polylines):
    """Skeleton (um) from polylines sampled every 0.05 um; points that coincide (to 1e-6 um) are one vertex."""
    index, verts, edges = {}, [], set()
    for pl in polylines:
        prev = None
        for (y0, x0), (y1, x1) in zip(pl, pl[1:]):
            n = max(1, int(round(np.hypot(y1 - y0, x1 - x0) / 0.05)))
            for k in range(n + 1):
                key = (round(y0 + (y1 - y0) * k / n, 6), round(x0 + (x1 - x0) * k / n, 6))
                if key not in index:
                    index[key] = len(verts)
                    verts.append((0.0,) + key)
                v = index[key]
                if prev is not None and prev != v:
                    edges.add((min(prev, v), max(prev, v)))
                prev = v
    return np.asarray(verts), np.asarray(sorted(edges))


def test_backbone_spines_long_spine_and_crossing_are_identified():
    """Rule 4c: a 12 um dendrite with two 1.5 um spines, a 4 um side branch (too long for a spine) and a 4 um neurite crossing
    it straight. The backbone is the dendrite, the short branches are spines, and both cross areas are flagged."""
    from connectomics.error_correction.threshold_crossings import (
        KIND_NAMES,
        _adjacency,
        _trajectories,
    )

    a = np.radians(70)
    xyz, edges = _graph(
        [
            [(0.0, 0.0), (0.0, 12.0)],  # dendrite
            [(0.0, 3.0), (1.5, 3.0)],
            [(0.0, 6.0), (-1.5, 6.0)],  # spines
            [(0.0, 9.0), (4 * np.sin(a), 9 + 4 * np.cos(a))],  # long side branch
            [(-2.0, 4.5), (2.0, 4.5)],  # crossing neurite
        ]
    )
    vt, rec = _trajectories(_adjacency(len(xyz), edges, xyz), xyz, ThresholdCrossingConfig())
    kind = np.asarray(rec["vertex_kind"])
    bb = xyz[kind == KIND_NAMES.index("backbone")]
    assert len(rec["trajectories"]) == 1 and rec["trajectories"][0]["backbone_um"] > 11.5
    assert np.allclose(bb[:, 1], 0.0)  # the backbone is the dendrite line
    sp = [s for s in rec["spines"] if s["by"] == "structure"]
    assert sorted(round(s["length_um"], 1) for s in sp) == [1.5, 1.5]
    kinds = {c["kind"]: c for c in rec["cross_areas"]}
    assert set(kinds) == {"long spine", "crossing"} and len(rec["cross_areas"]) == 2
    assert abs(kinds["long spine"]["um"][2] - 9.0) < 0.1 and kinds["long spine"]["length_um"] > 3.9
    c = kinds["crossing"]
    assert (
        abs(c["um"][2] - 4.5) < 0.1
        and min(c["arms_um"]) > 1.9
        and c["bend_deg"] < 5
        and c["onto_passes"]
    )
