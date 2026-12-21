"""Split base-threshold segments at skeleton crossings with finer-threshold pieces, regrouped by backbone.

Two agglomeration levels of one decoder are nested: every piece of the finer level (for example ABISS merge 0.8) lies inside one
segment of the coarser level (merge 0.6). Where the coarser segment is a false merge of crossing neurites, the finer level often
already cuts it, but into more pieces than there are neurites. This module uses the coarser level as the base, keeps only the
cuts that meet at a skeleton junction, and regroups the finer pieces whose backbones continue each other through the junction.

Rules (all lengths in micrometres, physical spacing):

1. A parent is a base segment with a skeleton. Pieces are the finer labels inside it of at least ``piece_um3``. Each skeleton
   vertex takes the piece at its voxel, or the nearest piece inside the parent.
2. The parent is a candidate only if some skeleton junction (degree >= 3) has vertices of two or more pieces within
   ``junction_radius_um`` along the skeleton.
3. A piece's backbone is the longest path of its largest skeleton component. Each end carries an outward tangent, the principal
   direction of the last ``tangent_um`` of the path. A piece whose backbone is shorter than ``blob_um`` is a blob.
4. Trajectory decomposition (before any grouping). Terminal branches (leaf to junction) shorter than ``spur_um`` are pruned first,
   shortest first and repeatedly, never taking a junction below degree 2; pruned vertices vote for no trajectory. The pruned
   skeleton is cut into branches at its junctions; junctions joined by a branch shorter than ``hub_um`` form one hub (a crossing
   skeletonised as two nearby degree-3 nodes). At each hub, each branch's direction is the derivative at the hub of a
   degree-``poly_degree`` polynomial fit (coordinates against arc length) to its arc [``hub_skip_um``, ``hub_skip_um +
   tangent_um``], extrapolated back to the hub, because the skeleton is distorted inside a crossing (the trimmed fit of
   PytorchConnectomics/fiberpipeline ``fit_cylinder_spline_pca``). Trajectories come from a stiffness graph over branches: a path
   may pass through a hub from one branch into another when the bend (one direction against the reverse of the other) is at most
   ``max_bend_deg`` and each fitted line passes within ``pair_offset_um`` of the other's hub end. A path scores its length minus
   ``stiffness_um`` times the sum of squared bends (radians). The best path is taken as a trajectory and its branches removed,
   repeatedly, so long smooth neurites are extracted first and a crossing or a merged axon becomes its own trajectory even through
   several moderate bends. Trajectories shorter than ``neurite_um`` are side branches (spines, stubs) and vote for no trajectory.
   At most ``max_graphs`` main graphs are kept per parent, ranked by total length among graphs whose longest trajectory is at
   least ``neurite_um``; every other graph joins the main graph it shares the most hubs with, and the main graph id is what
   vertices vote. 4b. A piece with at least ``mixed_um`` of skeleton on each of two main graphs (the finer level did not cut
   where the neurites meet) is split between them, each voxel going to the graph of its nearest skeleton vertex.
   4c. Each main graph's longest trajectory is its backbone. A side trajectory attached by an end to a longer one, with nothing
   attached to it, is a spine when at most ``spine_um`` long; a longer one is flagged as a "long spine" cross area at its hub.
   A trajectory that passes straight through a hub on a longer trajectory, with both arms at least ``cross_arm_um``, is flagged
   as a "crossing" cross area: pieces that line up into one long neurite across the other. A hub touched by both main graphs
   is a "graph contact" cross area. Flags do not change the grouping.
   4a (opt-in, ``spine_width_check``). With per-vertex skeleton radii, spines are labelled before the spur pruning and kept out of the stiffness graph: a
   terminal branch of at most ``spine_um`` whose median radius is at most ``spine_radius_ratio`` of the parent shaft's, at a
   junction whose two other branches are collinear and balanced in radius, roughly perpendicular to them (PyTC
   ``morphology.spine_attachment_profile``, defaults unchanged). A spine takes the main graph at its junction, so a contact at
   a spine tip is never a continuation. Each main graph's longest trajectory is its backbone; the backbone's median radius
   labels its caliber (axon at most ``axon_max_radius_um``, dendrite at least ``dendrite_min_radius_um``).
   Each piece takes the trajectory of most of its skeleton vertices (hub vertices do not vote). Pieces of one trajectory form one
   group, and no later step may merge two groups of different trajectories.
5. Two non-blob pieces join when an end of each lies within ``gap_um``, the outward tangent of one is within
   ``continuation_deg`` of the reverse outward tangent of the other, and, for gaps above ``line_check_um``, the end-to-end vector
   is within ``line_deg`` of both tangents. Joins are accepted best first (smallest continuation angle), one partner per end.
   The pieces need not touch: at a crossing, the neurite that keeps the crossing voxels separates the other neurite's two halves,
   so a regrouped neurite can consist of two voxel components on either side of the other.
   A join between groups of different trajectories is refused and recorded.
6. A blob, or (with the decomposition) a piece with no trajectory vote (for example a spine), joins the touching compatible group with which it shares
   the most voxel faces. Parent voxels outside every kept piece go to the nearest group inside the parent.
7. A parent left with one group is unchanged. Otherwise its largest group keeps the parent ID and the others get new IDs.

The volume function never edits its inputs, conserves every parent voxel and leaves every other label unchanged; it checks both
before returning. No labels or model calls are used.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
from scipy import ndimage as ndi

__all__ = ["ThresholdCrossingConfig", "regroup_parent", "regroup_volume"]


@dataclass(frozen=True)
class ThresholdCrossingConfig:
    """Physical thresholds of the threshold-crossing regroup (micrometres, degrees)."""

    floor_um3: float = 0.25
    piece_um3: float = 0.05
    junction_radius_um: float = 1.0
    tangent_um: float = 1.0
    blob_um: float = 1.0
    gap_um: float = 1.5
    continuation_deg: float = 35.0
    line_deg: float = 45.0
    line_check_um: float = 0.2
    trajectory_check: bool = True  # rule 4 trajectory decomposition
    hub_um: float = 0.6
    pair_offset_um: float = 0.4
    poly_degree: int = 2
    spur_um: float = 1.0  # rule 4 spur pruning before the decomposition; 0 disables
    hub_skip_um: float = (
        0.3  # rule 4 direction fit starts this far from the hub and is extrapolated back
    )
    stiffness_um: float = 1.0  # rule 4 path cost per bend, um per rad^2
    max_bend_deg: float = 60.0  # rule 4 largest bend a trajectory takes through a hub
    neurite_um: float = 5.0  # rule 4 shorter trajectories are side branches (spines, stubs) and vote for no trajectory
    path_budget: int = 20000  # rule 4 search steps per extracted trajectory
    max_graphs: int = (
        2  # rule 4 main graphs per parent (DW: a false merge is two neurites, each with spines)
    )
    mixed_um: float = 1.0  # rule 4b a piece with at least this much skeleton on each of two main graphs is split between them; 0 disables
    # rule 4a spines (needs per-vertex radii): the PyTC morphology.spine_attachment_profile test with its defaults (twig 3 um, ratios 0.5)
    spine_um: float = 3.0  # rule 4c longest side trajectory that is a spine; longer ones are flagged as cross areas
    spine_width_check: bool = False  # rule 4a width test before the stiffness graph (needs radii; weak at 63 nm, see report v8)
    cross_arm_um: float = 1.0  # rule 4c a trajectory through a hub of a longer one is a crossing when both arms are at least this
    spine_radius_ratio: float = 0.5  # spine median radius / parent shaft radius, at most
    spine_parent_collinearity: float = (
        0.5  # the two shaft branches at the junction continue each other, at least
    )
    spine_parent_radius_balance: float = 0.5  # thinner / thicker shaft branch radius, at least
    spine_perpendicularity: float = 0.5  # 1 - |cos| between the spine and the shaft axis, at least
    # graph caliber label from the backbone median radius (msi autoproof gates, moe20um PROOF-003)
    axon_max_radius_um: float = 0.15
    dendrite_min_radius_um: float = 0.20


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def _adjacency(n: int, edges: np.ndarray, xyz: np.ndarray) -> list[list[tuple[int, float]]]:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for a, b in np.asarray(edges, dtype=np.int64).reshape(-1, 2):
        w = float(np.linalg.norm(xyz[a] - xyz[b]))
        adj[a].append((int(b), w))
        adj[b].append((int(a), w))
    return adj


def _dijkstra(adj, src: int, allowed: set[int] | None = None, limit: float = np.inf):
    dist = {src: 0.0}
    prev: dict[int, int | None] = {src: None}
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, np.inf):
            continue
        for v, w in adj[u]:
            if allowed is not None and v not in allowed:
                continue
            nd = d + w
            if nd <= limit and nd < dist.get(v, np.inf):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def _backbone(adj, verts: list[int]) -> list[int]:
    """Longest path (double sweep) of the largest connected component of ``verts``."""
    remaining, comps = set(verts), []
    while remaining:
        seed = next(iter(remaining))
        dist, _ = _dijkstra(adj, seed, set(verts))
        comps.append(set(dist))
        remaining -= set(dist)
    if not comps:
        return []
    comp = max(comps, key=len)
    dist, _ = _dijkstra(adj, next(iter(comp)), comp)
    a = max(dist, key=dist.get)
    dist, prev = _dijkstra(adj, a, comp)
    b = max(dist, key=dist.get)
    path = [b]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return path[::-1]


def _length(path: list[int], xyz: np.ndarray) -> float:
    return float(sum(np.linalg.norm(xyz[path[i + 1]] - xyz[path[i]]) for i in range(len(path) - 1)))


def _end_tangent(path: list[int], xyz: np.ndarray, tangent_um: float) -> np.ndarray:
    """Outward direction at ``path[0]``: principal axis of the path's first ``tangent_um``, oriented toward the end."""
    pts, run = [xyz[path[0]]], 0.0
    for i in range(1, len(path)):
        run += float(np.linalg.norm(xyz[path[i]] - xyz[path[i - 1]]))
        pts.append(xyz[path[i]])
        if run >= tangent_um:
            break
    pts = np.asarray(pts)
    if len(pts) < 2:
        return np.zeros(3)
    axis = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
    return axis if np.dot(axis, pts[0] - pts[-1]) >= 0 else -axis


def _branches(adj, deg: np.ndarray) -> list[list[int]]:
    """Vertex paths between skeleton nodes (degree != 2); a component without nodes (a cycle) is one branch."""
    nodes = set(np.flatnonzero(deg != 2).tolist())
    used: set[tuple[int, int]] = set()
    out: list[list[int]] = []
    covered: set[int] = set()
    for s0 in sorted(nodes):
        for v, _ in adj[s0]:
            if (s0, v) in used:
                continue
            path, prev, cur = [s0, v], s0, v
            while cur not in nodes:
                nxt = [u for u, _ in adj[cur] if u != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                path.append(cur)
            for a, b in zip(path, path[1:]):
                used |= {(a, b), (b, a)}
            covered |= set(path)
            out.append(path)
    for v in range(len(adj)):
        if v in covered or not adj[v]:
            continue
        path, prev, cur = [v], None, v
        while True:
            nxt = [u for u, _ in adj[cur] if u != prev and u not in path[1:]]
            if not nxt or nxt[0] == v:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
        covered |= set(path)
        out.append(path)
    return out


def _hub_direction(
    path: list[int], xyz: np.ndarray, tangent_um: float, degree: int, skip_um: float = 0.0
):
    """Point and unit direction (into the branch) at ``path[0]`` from a polynomial fit of the branch over arc length
    [``skip_um``, ``skip_um + tangent_um``], extrapolated back to the hub (the skeleton is distorted inside a crossing). Falls back
    to [0, ``tangent_um``] when the branch is too short to skip."""
    pts, arc = [xyz[path[0]]], [0.0]
    for i in range(1, len(path)):
        arc.append(arc[-1] + float(np.linalg.norm(xyz[path[i]] - xyz[path[i - 1]])))
        pts.append(xyz[path[i]])
        if arc[-1] >= skip_um + tangent_um:
            break
    pts, arc = np.asarray(pts), np.asarray(arc)
    far = arc >= skip_um
    if skip_um > 0 and far.sum() >= 3 and arc[-1] - skip_um >= tangent_um / 2:
        pts, arc = pts[far], arc[far]
    else:
        keep = arc <= tangent_um
        keep[: min(2, len(keep))] = True
        pts, arc = pts[keep], arc[keep]
    if len(pts) < 2 or arc[-1] <= 0:
        return None, None
    deg = int(min(degree, len(pts) - 1))
    coef = [np.polyfit(arc, pts[:, k], deg) for k in range(3)]
    p0 = np.array([c[-1] for c in coef])
    d = np.array([c[-2] for c in coef])
    n = float(np.linalg.norm(d))
    return (p0, d / n) if n > 0 else (None, None)


def _perp(q: np.ndarray, p: np.ndarray, d: np.ndarray) -> float:
    r = q - p
    return float(np.linalg.norm(r - np.dot(r, d) * d))


def _prune_spurs(adj, xyz: np.ndarray, spur_um: float) -> tuple[list, int]:
    """Repeatedly remove terminal branches (leaf to junction) shorter than ``spur_um``, shortest first, never taking a junction
    below degree 2. Returns a pruned copy of the adjacency (removed vertices have no neighbours) and the number of spurs removed."""
    adj = [list(a) for a in adj]
    removed = 0
    while spur_um > 0:
        deg = np.array([len(a) for a in adj])
        spurs = []
        for branch in _branches(adj, deg):
            if len(branch) < 2:
                continue
            for path in (branch, branch[::-1]):
                if deg[path[0]] == 1 and deg[path[-1]] >= 3:
                    L = _length(path, xyz)
                    if L < spur_um:
                        spurs.append((L, path))
        if not spurs:
            break
        left = {int(j): int(deg[j]) for _, p in spurs for j in [p[-1]]}
        cut = False
        for _, path in sorted(spurs, key=lambda s: s[0]):
            j = path[-1]
            if left[j] - 1 < 2:
                continue
            left[j] -= 1
            for a, b in zip(path, path[1:]):
                adj[a] = [(u, w) for u, w in adj[a] if u != b]
                adj[b] = [(u, w) for u, w in adj[b] if u != a]
            removed += 1
            cut = True
        if not cut:
            break
    return adj, removed


SPUR, HUB, OTHER, SPINE, BRANCH, BACKBONE = range(
    6
)  # vertex kinds of rule 4 (``rec["vertex_kind"]``)
KIND_NAMES = ("spur", "hub", "unattached", "spine", "branch", "backbone")


def _label_spines(adj, xyz: np.ndarray, radii: np.ndarray, cfg) -> tuple[list, list[dict]]:
    """Rule 4a: find terminal branches that are spines and remove them from the graph.

    A terminal branch (leaf to junction) is a spine when PyTC ``morphology.spine_attachment_profile`` accepts it: at most
    ``spine_um`` long, its median radius at most ``spine_radius_ratio`` of the parent shaft's, the two shaft branches nearly
    collinear and of balanced radius, and the spine roughly perpendicular to the shaft. One pass on the unpruned skeleton.
    Returns the graph without spine vertices and one record per spine (vertices, junction, length, radius).
    """
    from .morphology import spine_attachment_profile

    deg = np.array([len(a) for a in adj])
    fallback = float(np.median(radii[radii > 0])) if np.any(radii > 0) else 0.0
    xyz_nm, radii_nm = 1e3 * xyz, 1e3 * radii
    adj_nm = [[(v, 1e3 * w) for v, w in a] for a in adj]
    spines, drop = [], set()
    for leaf in np.flatnonzero(deg == 1):
        path, prev, cur, length = [int(leaf)], -1, int(leaf), 0.0
        while True:
            nxt = [(v, w) for v, w in adj[cur] if v != prev]
            if not nxt:
                break
            v, w = nxt[0]
            length += w
            prev, cur = cur, v
            if deg[cur] != 2:
                break
            path.append(cur)
        if deg[cur] < 3 or length > cfg.spine_um:
            continue
        r = radii[path]
        r_med = float(np.median(r[r > 0])) if np.any(r > 0) else fallback
        # morphology works in nanometres (it floors radii at 1 nm), so lengths and radii are passed x 1000
        prof = spine_attachment_profile(
            xyz_nm,
            radii_nm,
            adj_nm,
            cur,
            prev,
            1e3 * r_med,
            1e3 * length,
            1e3 * cfg.tangent_um,
            1e3 * fallback,
            1e3 * cfg.spine_um,
            cfg.spine_radius_ratio,
            cfg.spine_parent_collinearity,
            cfg.spine_parent_radius_balance,
            cfg.spine_perpendicularity,
        )
        if prof["attachment_is_spine"]:
            spines.append(
                {
                    "vertices": path,
                    "junction": int(cur),
                    "length_um": length,
                    "radius_um": r_med,
                    "shaft_radius_um": float(prof["attachment_parent_radius_nm"]) / 1e3,
                }
            )
            drop.update(path)
    if not drop:
        return adj, spines
    return [
        [] if u in drop else [(v, w) for v, w in a if v not in drop] for u, a in enumerate(adj)
    ], spines


def _trajectories(
    adj, xyz: np.ndarray, cfg, radii: np.ndarray | None = None
) -> tuple[np.ndarray, dict]:
    """Rule 4: per-vertex trajectory ids (-1 for hub, bridge and spur vertices) and a record of hubs, pairs and trajectories.

    With per-vertex ``radii`` (same unit as ``xyz``), spines are labelled first (rule 4a), kept out of the stiffness graph and
    given the graph of their junction. ``rec["vertex_kind"]`` labels every vertex (``KIND_NAMES``); each main graph records its
    backbone (its longest trajectory), caliber and spines.
    """
    n = len(xyz)
    spines: list[dict[str, Any]] = []
    if radii is not None and cfg.spine_um > 0 and cfg.spine_width_check:
        adj, spines = _label_spines(adj, xyz, np.asarray(radii, float), cfg)
    adj, pruned = _prune_spurs(adj, xyz, cfg.spur_um)
    deg = np.array([len(a) for a in adj])
    branches = _branches(adj, deg)
    blen = [_length(b, xyz) for b in branches]
    junction = deg >= 3
    hub = {int(j): int(j) for j in np.flatnonzero(junction)}

    def hfind(x):
        while hub[x] != x:
            hub[x] = hub[hub[x]]
            x = hub[x]
        return x

    internal = set()
    for i, branch in enumerate(branches):
        if junction[branch[0]] and junction[branch[-1]] and blen[i] <= cfg.hub_um:
            internal.add(i)
            hub[hfind(branch[0])] = hfind(branch[-1])
    ends: dict[int, list] = defaultdict(list)
    for i, branch in enumerate(branches):
        if i in internal:
            continue
        for side, path in ((0, branch), (1, branch[::-1])):
            if junction[path[0]]:
                p0, d = _hub_direction(path, xyz, cfg.tangent_um, cfg.poly_degree, cfg.hub_skip_um)
                if d is not None:
                    ends[hfind(path[0])].append((i, side, p0, d))
    # stiffness graph: a path enters a branch at one end and leaves at the other; at a hub it may continue into another branch
    # end when the bend is at most max_bend_deg and the fitted lines pass within pair_offset_um, at a cost of stiffness * bend^2
    trans: dict[tuple[int, int], list] = defaultdict(list)
    for h, es in ends.items():
        for a in range(len(es)):
            for b in range(len(es)):
                (i, si, pi, di), (j, sj, pj, dj) = es[a], es[b]
                if i == j:
                    continue
                ang = _angle(di, -dj)
                off = max(_perp(pj, pi, di), _perp(pi, pj, dj))
                if ang <= cfg.max_bend_deg and off <= cfg.pair_offset_um:
                    trans[(i, si)].append((j, sj, ang, off, int(h)))
    live = [i for i in range(len(branches)) if i not in internal]

    def best_path(free: set[int]):
        best: tuple[float, list[tuple[int, int]], list[tuple[int, int, int, float, float]]] = (
            -np.inf,
            [],
            [],
        )
        budget = [cfg.path_budget]

        def dfs(i, out_side, used, score, path, bends):
            nonlocal best
            if score > best[0]:
                best = (score, list(path), list(bends))
            budget[0] -= 1
            if budget[0] <= 0:
                return
            for j, sj, ang, off, h in trans.get((i, out_side), []):
                if j in used or j not in free:
                    continue
                cost = cfg.stiffness_um * np.radians(ang) ** 2
                used.add(j)
                path.append((j, sj))
                bends.append((h, i, j, ang, off))
                dfs(j, 1 - sj, used, score + blen[j] - cost, path, bends)
                used.discard(j)
                path.pop()
                bends.pop()

        for i in sorted(free, key=lambda k: -blen[k]):
            for start_side in (0, 1):  # enter at start_side, leave at the other end
                dfs(i, 1 - start_side, {i}, blen[i], [(i, start_side)], [])
        return best

    free = set(live)
    paths = []
    while free:
        _, path, bends = best_path(free)
        if not path:
            break
        free -= {i for i, _ in path}
        (i0, s0), (i1, s1) = path[0], path[-1]
        tips = [branches[i0][0 if s0 == 0 else -1], branches[i1][-1 if s1 == 0 else 0]]
        hubs_at = [hfind(v) if junction[v] else None for v in tips]
        paths.append(
            {
                "length": sum(blen[i] for i, _ in path),
                "branches": [i for i, _ in path],
                "bends": bends,
                "ends": hubs_at,
                "through": {h for h, *_ in bends},
            }
        )
    paths.sort(key=lambda p: -p["length"])
    # main graphs: a trajectory that ends at a hub on a longer trajectory is a spine or branch of it and joins its graph
    # (preferring one that passes through the hub); a trajectory with free ends, or one that only passes through, is a root
    touch: dict[int, set[int]] = defaultdict(set)
    for k, p in enumerate(paths):
        for i in p["branches"]:
            for v in (branches[i][0], branches[i][-1]):
                if junction[v]:
                    touch[hfind(v)].add(k)
    groot = list(range(len(paths)))

    def gfind(k):
        while groot[k] != k:
            groot[k] = groot[groot[k]]
            k = groot[k]
        return k

    parent: dict[int, int] = {}
    for k in range(len(paths)):
        best = None
        for h in paths[k]["ends"]:
            if h is None:
                continue
            for q in touch[h]:
                through = h in paths[q]["through"]
                if q >= k:
                    continue  # only onto a longer trajectory (paths are sorted)
                key = (through, paths[q]["length"])
                if best is None or key > best[0]:
                    best = (key, q)
        if best is not None:
            parent[k] = best[1]
            groot[gfind(k)] = gfind(best[1])

    end_parent = dict(parent)  # attachments by an end, before graphs are joined to main graphs
    roots = sorted({gfind(k) for k in range(len(paths))})
    head = {
        r: min(k for k in range(len(paths)) if gfind(k) == r) for r in roots
    }  # longest trajectory of each graph
    total = {r: sum(p["length"] for k, p in enumerate(paths) if gfind(k) == r) for r in roots}
    ranked = sorted(
        (r for r in roots if paths[head[r]]["length"] >= cfg.neurite_um), key=lambda r: -total[r]
    )
    main = ranked[: cfg.max_graphs]
    # every other graph joins the main graph it shares the most hubs with (the longest on ties)
    hubs_of = {r: {h for h, ks in touch.items() if any(gfind(k) == r for k in ks)} for r in roots}
    for r in roots:
        if r in main:
            continue
        shared = [
            (len(hubs_of[r] & hubs_of[m]), total[m], m) for m in main if hubs_of[r] & hubs_of[m]
        ]
        if shared:
            m = max(shared)[2]
            for k in range(len(paths)):
                if gfind(k) == r:
                    parent.setdefault(k, head[m])
            groot[r] = m
    gid = {r: n for n, r in enumerate(main)}
    vtraj: np.ndarray = np.full(n, -1, np.int64)
    kind: np.ndarray = np.full(n, SPUR, np.int8)
    kind[[v for v in range(n) if adj[v]]] = OTHER
    kind[junction] = HUB
    trajs, pairs = [], []
    for k, p in enumerate(paths):
        g = gid.get(gfind(k))
        for i in p["branches"]:
            if g is not None:
                inner = [v for v in branches[i] if not junction[v]]
                vtraj[inner] = g
                kind[inner] = BACKBONE if k == head[gfind(k)] else BRANCH
        trajs.append(
            {
                "id": k,
                "length_um": round(p["length"], 3),
                "branches": len(p["branches"]),
                "graph": g,
                "attached_to": parent.get(k),
            }
        )
        pairs += [
            {"hub": h, "branches": [i, j], "angle_deg": round(ang, 1), "offset_um": round(off, 3)}
            for h, i, j, ang, off in p["bends"]
        ]
    # rule 4a: a spine takes the graph at its junction (the junction's own id, else the most common among its graph neighbours)
    spine_graph = []
    for sp in spines:
        j = sp["junction"]
        g = int(vtraj[j])
        if g < 0:
            near = [int(vtraj[v]) for v, _ in adj[j] if vtraj[v] >= 0]
            g = max(set(near), key=near.count) if near else -1
        spine_graph.append(g)
        kind[sp["vertices"]] = SPINE
        if g >= 0:
            vtraj[sp["vertices"]] = g
    # rule 4c: a side trajectory attached by an end to a longer one, with nothing attached to it, is a spine up to spine_um and a
    # "long spine" cross area beyond; a trajectory passing straight through a hub on a longer one, both arms >= cross_arm_um, is a
    # "crossing" cross area (pieces that line up into one long neurite across the other)
    centre = defaultdict(list)
    for j in np.flatnonzero(junction):
        centre[hfind(int(j))].append(xyz[j])
    has_child = set(end_parent.values())
    struct_spines, cross = [], []
    for k, q in end_parent.items():
        p = paths[k]
        hub_id = next((hid for hid in p["ends"] if hid is not None and q in touch[hid]), None)
        g = gid.get(gfind(k))
        if k in has_child or hub_id is None:
            continue
        if p["length"] <= cfg.spine_um:
            struct_spines.append({"path": k, "hub": hub_id, "graph": g, "length_um": p["length"]})
            for i in p["branches"]:
                inner = [v for v in branches[i] if not junction[v]]
                kind[inner] = SPINE
        else:
            cross.append(
                {
                    "kind": "long spine",
                    "hub": hub_id,
                    "graph": g,
                    "path": k,
                    "length_um": round(p["length"], 3),
                    "onto": q,
                    "onto_length_um": round(paths[q]["length"], 3),
                }
            )
    for k, p in enumerate(paths):
        order = list(p["branches"])
        for b, (h, _i, _j, ang, _off) in enumerate(p["bends"]):
            left = sum(blen[x] for x in order[: b + 1])
            right = p["length"] - left
            others = [q for q in touch[h] if q < k]
            if not others or min(left, right) < cfg.cross_arm_um:
                continue
            q = min(others)
            cross.append(
                {
                    "kind": "crossing",
                    "hub": h,
                    "graph": gid.get(gfind(k)),
                    "path": k,
                    "length_um": round(p["length"], 3),
                    "arms_um": [round(left, 3), round(right, 3)],
                    "bend_deg": round(ang, 1),
                    "onto": q,
                    "onto_graph": gid.get(gfind(q)),
                    "onto_length_um": round(paths[q]["length"], 3),
                    "onto_passes": h in paths[q]["through"],
                }
            )
    for (
        h,
        ks,
    ) in touch.items():  # where the two main graphs meet (the merge site of a two-neurite merge)
        gs = sorted({gid[gfind(k)] for k in ks if gfind(k) in gid})
        if len(gs) >= 2:
            cross.append(
                {
                    "kind": "graph contact",
                    "hub": h,
                    "graph": gs[0],
                    "onto_graph": gs[1],
                    "paths": sorted(ks),
                    "length_um": round(max(paths[k]["length"] for k in ks), 3),
                    "onto_length_um": round(min(paths[k]["length"] for k in ks), 3),
                }
            )
    for c in cross:
        c["um"] = (
            np.mean(centre[c["hub"]], axis=0).round(3).tolist()
            if centre[c["hub"]]
            else xyz[c["hub"]].round(3).tolist()
        )
    rad = None if radii is None else np.asarray(radii, float)
    graphs = []
    for r in main:
        g = gid[r]
        bb = np.flatnonzero((vtraj == g) & (kind == BACKBONE))
        bb_r = float(np.median(rad[bb])) if rad is not None and len(bb) else None
        caliber = (
            None
            if bb_r is None
            else (
                "axon"
                if bb_r <= cfg.axon_max_radius_um
                else "dendrite"
                if bb_r >= cfg.dendrite_min_radius_um
                else "between"
            )
        )
        sps = [sp for sp, sg in zip(spines, spine_graph) if sg == g] + [
            sp for sp in struct_spines if sp["graph"] == g
        ]
        length = sum(p["length"] for k, p in enumerate(paths) if gfind(k) == r)
        graphs.append(
            {
                "id": g,
                "root": head[r],
                "root_length_um": round(paths[head[r]]["length"], 3),
                "roots_joined": sum(1 for q in roots if q != r and gfind(q) == r),
                "trajectories": sum(1 for k in range(len(paths)) if gfind(k) == r),
                "length_um": round(length, 3),
                "backbone_um": round(paths[head[r]]["length"], 3),
                "backbone_radius_um": None if bb_r is None else round(bb_r, 3),
                "caliber": caliber,
                "spines": len(sps),
                "spines_per_um": round(len(sps) / max(length, 1e-9), 3),
                "spine_length_um": (
                    round(float(np.median([sp["length_um"] for sp in sps])), 3) if sps else None
                ),
                "cross_areas": sum(
                    1 for c in cross if g in (c["graph"], c.get("onto_graph", c["graph"]))
                ),
            }
        )
    rec = {
        "spines": [
            {
                "by": "width",
                "junction": sp["junction"],
                "graph": g,
                "length_um": round(sp["length_um"], 3),
                "radius_um": round(sp["radius_um"], 3),
                "shaft_radius_um": round(sp["shaft_radius_um"], 3),
            }
            for sp, g in zip(spines, spine_graph)
        ]
        + [
            {
                "by": "structure",
                "hub": sp["hub"],
                "graph": sp["graph"],
                "path": sp["path"],
                "length_um": round(sp["length_um"], 3),
            }
            for sp in struct_spines
        ],
        "cross_areas": cross,
        "vertex_kind": kind,
        "spurs_pruned": pruned,
        "hubs": len(ends),
        "pairs": pairs,
        "trajectories": graphs,
        "paths": trajs,
        "side_branches": sum(1 for k in range(len(paths)) if k in parent),
    }
    return vtraj, rec


def _split_mixed(nearest, mask, big, vlab, vtraj, edges, xyz, sp, piece_vox, mixed_um):
    """Rule 4b: split a piece whose skeleton runs along two main graphs, each for at least ``mixed_um``, by nearest graph vertex.

    The sub-piece of the graph with the most skeleton keeps the piece label; the other gets a new label. A sub-piece under
    ``piece_vox`` voxels inside the parent stays with the original piece. Returns the new nearest-piece map, kept pieces and a record.
    """
    from scipy.spatial import cKDTree

    e = np.asarray(edges).reshape(-1, 2)
    elen = np.linalg.norm(xyz[e[:, 0]] - xyz[e[:, 1]], axis=1)
    nxt = int(max(nearest.max(), max(int(p) for p in big))) + 1
    out, kept, rec = nearest, [int(p) for p in big], []
    for p in (int(q) for q in big):
        same = (
            (vlab[e[:, 0]] == p)
            & (vlab[e[:, 1]] == p)
            & (vtraj[e[:, 0]] == vtraj[e[:, 1]])
            & (vtraj[e[:, 0]] >= 0)
        )
        on = defaultdict(float)
        for g, seg_len in zip(vtraj[e[same, 0]], elen[same]):
            on[int(g)] += float(seg_len)
        gs = sorted((g for g, seg_len in on.items() if seg_len >= mixed_um), key=lambda g: -on[g])
        if len(gs) < 2:
            continue
        seeds = np.flatnonzero((vlab == p) & np.isin(vtraj, gs))
        region = np.argwhere(out == p)
        _, k = cKDTree(xyz[seeds]).query(region * sp)
        g_of = vtraj[seeds][k]
        inside = mask[tuple(region.T)]
        sizes = {g: int((inside & (g_of == g)).sum()) for g in gs}
        if out is nearest:
            out = nearest.copy()
        new = {}
        for g in gs[1:]:
            if sizes[g] < piece_vox:
                continue
            out[tuple(region[g_of == g].T)] = nxt
            new[g] = nxt
            kept.append(nxt)
            nxt += 1
        if new:
            rec.append(
                {
                    "piece": p,
                    "skeleton_um": {str(g): round(on[g], 3) for g in gs},
                    "voxels": {str(g): sizes[g] for g in gs},
                    "new_labels": {str(g): lbl for g, lbl in new.items()},
                }
            )
    return out, np.asarray(kept), rec


def regroup_parent(
    mask: np.ndarray,
    fine: np.ndarray,
    vertices_zyx: np.ndarray,
    edges: np.ndarray,
    spacing_nm: tuple[float, float, float],
    cfg: ThresholdCrossingConfig = ThresholdCrossingConfig(),
    radii_um: np.ndarray | None = None,
) -> tuple[np.ndarray | None, dict]:
    """Regroup one parent.

    ``mask`` is the parent's boolean mask in a crop, ``fine`` the finer-level labels in the same crop, ``vertices_zyx`` the parent
    skeleton's vertices in crop voxel coordinates (z, y, x; voxel centres at integers) and ``edges`` its (n, 2) vertex pairs. ``radii_um`` (optional) is the per-vertex skeleton radius in micrometres and
    enables rule 4a spines.
    Returns crop labels 1..G (0 outside the parent) when the parent splits into G >= 2 groups, else ``None``, and a record.
    """
    sp = np.asarray(spacing_nm, dtype=float) / 1000.0
    piece_vox = cfg.piece_um3 / float(np.prod(sp))
    f = np.where(mask, fine, 0)
    ids, cnt = np.unique(f[f > 0], return_counts=True)
    big = ids[cnt >= piece_vox]
    rec: dict[str, Any] = {
        "pieces": [[int(i), int(c)] for i, c in zip(ids, cnt)],
        "kept_pieces": [int(i) for i in big],
    }
    if len(big) < 2:
        rec["decision"] = "fewer than 2 fine pieces"
        return None, rec
    kept = np.where(np.isin(f, big), f, 0)
    _, near = ndi.distance_transform_edt(kept == 0, sampling=sp, return_indices=True)
    nearest = kept[tuple(near)]
    vox = np.clip(np.rint(np.asarray(vertices_zyx, float)).astype(int), 0, np.array(mask.shape) - 1)
    xyz = np.asarray(vertices_zyx, float) * sp
    vlab = nearest[tuple(vox.T)]
    adj = _adjacency(len(xyz), edges, xyz)
    deg = np.array([len(a) for a in adj])
    junctions = []
    for j in np.flatnonzero(deg >= 3):
        dist, _ = _dijkstra(adj, int(j), None, cfg.junction_radius_um)
        labs = sorted({int(vlab[v]) for v in dist})
        if len(labs) >= 2:
            junctions.append({"vertex": int(j), "zyx": vox[j].tolist(), "pieces": labs})
    rec["crossing_junctions"] = junctions
    if not junctions:
        rec["decision"] = "no skeleton junction where the fine pieces differ"
        return None, rec
    vtraj, traj_rec = _trajectories(adj, xyz, cfg, radii_um) if cfg.trajectory_check else (None, {})
    kinds = traj_rec.pop("vertex_kind", None)
    if kinds is not None:
        traj_rec["vertex_kinds"] = {
            KIND_NAMES[k]: int(c) for k, c in zip(*np.unique(kinds, return_counts=True))
        }
    if cfg.trajectory_check and cfg.mixed_um > 0:
        nearest, big, mixed = _split_mixed(
            nearest, mask, big, vlab, vtraj, edges, xyz, sp, piece_vox, cfg.mixed_um
        )
        if mixed:
            vlab = nearest[tuple(vox.T)]
        traj_rec["mixed_split"] = mixed
    info: dict[int, dict[str, Any]] = {}
    for p in big:
        verts = np.flatnonzero(vlab == p).tolist()
        path = _backbone(adj, verts) if verts else []
        length = _length(path, xyz) if len(path) > 1 else 0.0
        ends = []
        if length > 0:
            ends = [
                (path[0], _end_tangent(path, xyz, cfg.tangent_um)),
                (path[-1], _end_tangent(path[::-1], xyz, cfg.tangent_um)),
            ]
        info[int(p)] = {"length_um": length, "ends": ends, "blob": length < cfg.blob_um}
    fill = np.where(mask, nearest, 0)
    contact: dict[tuple[int, int], int] = defaultdict(int)
    for ax in range(3):
        a = np.moveaxis(fill, ax, 0)
        x, y = a[:-1].ravel(), a[1:].ravel()
        m = (x != y) & (x > 0) & (y > 0)
        pairs, counts = np.unique(
            np.sort(np.stack([x[m], y[m]], 1), axis=1), axis=0, return_counts=True
        )
        for (u, v), c in zip(pairs, counts):
            contact[(int(u), int(v))] += int(c)
    rec["contacts"] = [[u, v, c] for (u, v), c in sorted(contact.items())]
    cands = []
    for u, v in ((int(x), int(y)) for n, x in enumerate(big) for y in big[n + 1 :]):
        if info[u]["blob"] or info[v]["blob"]:
            continue
        for i, (eu, tu) in enumerate(info[u]["ends"]):
            for k, (ev, tv) in enumerate(info[v]["ends"]):
                g = xyz[ev] - xyz[eu]
                gap = float(np.linalg.norm(g))
                if gap > cfg.gap_um:
                    continue
                cont = _angle(tu, -tv)
                if cont > cfg.continuation_deg:
                    continue
                if gap > cfg.line_check_um and (
                    _angle(tu, g) > cfg.line_deg or _angle(-tv, g) > cfg.line_deg
                ):
                    continue
                cands.append((cont, u, i, v, k, gap))
    cands.sort()
    root = {int(p): int(p) for p in big}
    ptraj: dict[int, int | None] = {int(p): None for p in big}
    if cfg.trajectory_check and vtraj is not None:
        votes_of = {}
        for p in (int(q) for q in big):
            votes = vtraj[(vlab == p) & (vtraj >= 0)]
            if len(votes):
                t, c = np.unique(votes, return_counts=True)
                ptraj[p] = int(t[np.argmax(c)])
                votes_of[str(p)] = [ptraj[p], round(float(c.max() / c.sum()), 3)]
        traj_rec["piece_trajectory"] = votes_of
    gtraj = dict(ptraj)

    def find(x: int) -> int:
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return True
        ta, tb = gtraj[ra], gtraj[rb]
        if ta is not None and tb is not None and ta != tb:
            return False
        root[ra] = rb
        gtraj[rb] = tb if tb is not None else ta
        return True

    by_traj: dict[int, list[int]] = defaultdict(list)
    for p, t in ptraj.items():
        if t is not None:
            by_traj[t].append(p)
    for members in by_traj.values():
        for q in members[1:]:
            union(members[0], q)
    used, joins, refused = set(), [], []
    for cont, u, i, v, k, gap in cands:
        if (u, i) in used or (v, k) in used:
            continue
        if not union(u, v):
            refused.append({"a": u, "b": v, "angle_deg": round(cont, 1), "gap_um": round(gap, 3)})
            continue
        used |= {(u, i), (v, k)}
        joins.append({"a": u, "b": v, "angle_deg": round(cont, 1), "gap_um": round(gap, 3)})
    orphan = {
        int(p)
        for p in big
        if info[int(p)]["blob"] or (cfg.trajectory_check and ptraj[int(p)] is None)
    }
    for p in sorted(orphan):
        touching = sorted(
            (
                (c, v if u == p else u)
                for (u, v), c in contact.items()
                if p in (u, v) and (v if u == p else u) not in orphan
            ),
            reverse=True,
        )
        for _, q in touching:
            if union(p, q):
                break
    groups = sorted({find(int(p)) for p in big})
    gid = {g: n + 1 for n, g in enumerate(groups)}
    lut = {int(p): gid[find(int(p))] for p in big}
    labels = np.zeros(mask.shape, np.int32)
    for p, g in lut.items():
        labels[(fill == p) & mask] = g
    rec.update(
        backbones={
            str(p): {"length_um": round(v["length_um"], 3), "blob": v["blob"]}
            for p, v in info.items()
        },
        joins=joins,
        refused_joins=refused,
        trajectory=traj_rec,
        groups=len(groups),
        group_of_piece={str(p): g for p, g in lut.items()},
        decision="split" if len(groups) > 1 else "regrouped into one",
    )
    return (labels if len(groups) > 1 else None), rec


def regroup_volume(
    base: np.ndarray,
    fine: np.ndarray,
    skeletons: Mapping[
        int, tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    spacing_nm: tuple[float, float, float],
    cfg: ThresholdCrossingConfig = ThresholdCrossingConfig(),
    parents: list[int] | None = None,
) -> tuple[np.ndarray, dict]:
    """Regroup every parent of at least ``cfg.floor_um3`` that has a skeleton (or the listed ``parents``).

    ``skeletons[id] = (vertices_zyx, edges[, radii_um])`` with vertices in whole-volume voxel coordinates. Returns a new label volume and a
    record per parent. The inputs are not modified.
    """
    if base.shape != fine.shape:
        raise ValueError(f"base {base.shape} and fine {fine.shape} differ")
    vox_um3 = float(np.prod(np.asarray(spacing_nm, float) / 1000.0))
    counts = np.bincount(base.ravel())
    if parents is None:
        parents = [
            int(i)
            for i in np.flatnonzero(counts >= cfg.floor_um3 / vox_um3)
            if i > 0 and int(i) in skeletons
        ]
    boxes = ndi.find_objects(base)
    out = base.copy()
    next_id = int(base.max()) + 1
    records: dict[str, dict] = {}
    for p in parents:
        box = boxes[p - 1]
        lo = np.array([max(0, s.start - 1) for s in box])
        hi = np.minimum([s.stop + 1 for s in box], base.shape)
        roi = tuple(slice(a, b) for a, b in zip(lo, hi))
        mask = base[roi] == p
        skel = skeletons[p]
        verts, edges = skel[0], skel[1]
        radii = skel[2] if len(skel) > 2 else None
        labels, rec = regroup_parent(
            mask, fine[roi], np.asarray(verts, float) - lo, edges, spacing_nm, cfg, radii
        )
        rec["voxels"] = int(counts[p])
        if labels is not None:
            sizes = np.bincount(labels[mask])[1:]
            order = np.argsort(-sizes)
            new = {int(order[0]) + 1: p}
            for g in order[1:]:
                new[int(g) + 1] = next_id
                next_id += 1
            view = out[roi]
            for g, nid in new.items():
                view[(labels == g) & mask] = nid
            rec["output_ids"] = {str(nid): int(sizes[g - 1]) for g, nid in new.items()}
            rec["groups_ge_floor"] = int((sizes >= cfg.floor_um3 / vox_um3).sum())
        records[str(p)] = rec
    split = {int(k) for k, r in records.items() if r.get("output_ids")}
    changed = set(np.unique(base[out != base]).tolist())
    if not changed <= split:
        raise AssertionError(f"labels changed outside split parents: {sorted(changed - split)[:5]}")
    if not np.array_equal(out > 0, base > 0):
        raise AssertionError("foreground changed")
    summary = {
        "config": asdict(cfg),
        "parents": len(parents),
        "split": len(split),
        "split_ge_floor_2plus": sum(1 for k in split if records[str(k)]["groups_ge_floor"] >= 2),
    }
    return out, {"summary": summary, "parents": records}
