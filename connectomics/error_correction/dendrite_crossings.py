"""Four-arm crossing detection and foreground-constrained two-shaft repair (ZYX nm)."""

import cc3d
import numpy as np
from scipy import ndimage as ndi
from skimage.graph import MCP_Geometric
from skimage.segmentation import watershed

_INNER = 1250.0
_OUTER = 2750.0
_PAIRS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))


def _junctions(vertices, edges, spacing):
    """Remove terminal twigs shorter than 2 µm before proposing a junction."""
    adj = [set() for _ in vertices]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    while True:
        trim = set()
        for leaf, links in enumerate(adj):
            if len(links) != 1:
                continue
            prev, node = leaf, next(iter(links))
            length = np.linalg.norm((vertices[prev] - vertices[node]) * spacing)
            path = [prev]
            while len(adj[node]) == 2 and length < 2000:
                (nxt,) = adj[node] - {prev}
                path.append(node)
                length += np.linalg.norm((vertices[node] - vertices[nxt]) * spacing)
                prev, node = node, nxt
            if len(adj[node]) >= 3 and length < 2000:
                trim.update(path)
        if not trim:
            break
        for node in trim:
            for other in list(adj[node]):
                adj[other].discard(node)
            adj[node].clear()
    branch = [i for i, n in enumerate(adj) if len(n) >= 3]
    centers = {tuple(vertices[i]) for i in branch}
    for i in branch:
        for start in adj[i]:
            prev, node = i, start
            path = [i, node]
            length = np.linalg.norm((vertices[i] - vertices[node]) * spacing)
            while len(adj[node]) == 2 and length < 1500:
                (nxt,) = adj[node] - {prev}
                length += np.linalg.norm((vertices[node] - vertices[nxt]) * spacing)
                prev, node = node, nxt
                path.append(node)
            if i < node and len(adj[node]) >= 3 and length <= 1500:
                pts = vertices[path]
                centers.add(
                    tuple(pts[np.argmin(np.linalg.norm((pts - pts.mean(0)) * spacing, axis=1))])
                )
    return sorted(centers)


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def _shell(mask, center, spacing, faces):
    """Find exactly four independent, sustained exits that admit one clear pairing."""
    center = np.asarray(center)
    shape = np.array(mask.shape)
    for boundary, distance in zip(
        faces, np.column_stack((center, shape - 1 - center)).ravel() * np.repeat(spacing, 2)
    ):
        if boundary and distance < _OUTER:
            return None
    ext = np.ceil(_OUTER / spacing).astype(int) + 2
    lo = np.maximum(center - ext, 0)
    roi = tuple(slice(a, b) for a, b in zip(lo, np.minimum(center + ext + 1, shape)))
    local = mask[roi]
    axes = np.ogrid[
        tuple(slice(int(a - c), int(a - c + n)) for a, c, n in zip(lo, center, local.shape))
    ]
    radius2 = sum((x * s) ** 2 for x, s in zip(axes, spacing))
    inner = local & (radius2 < _INNER**2)
    shell = local & ~inner & (radius2 <= _OUTER**2)
    parts = ndi.label(shell)[0]
    port = ndi.binary_dilation(inner) & shell
    far = shell & (radius2 >= (_OUTER - 250.0) ** 2)
    arms = np.intersect1d(parts[port], parts[far])
    if len(arms) != 4:
        return None
    dirs = []
    ports = []
    tips = []
    for arm in arms:
        near_pts = np.argwhere(port & (parts == arm))
        far_pts = np.argwhere(far & (parts == arm))

        def middle(pts):
            return pts[np.argmin(np.linalg.norm((pts - pts.mean(0)) * spacing, axis=1))]

        direction = (far_pts.mean(0) - near_pts.mean(0)) * spacing
        norm = np.linalg.norm(direction)
        if norm < 750:
            return None
        dirs.append(direction / norm)
        ports.append(middle(near_pts))
        tips.append(middle(far_pts))
    scores = sorted(
        (
            (min(_angle(dirs[a], dirs[b]), _angle(dirs[c], dirs[d])), (a, b, c, d))
            for a, b, c, d in _PAIRS
        ),
        reverse=True,
    )
    score, (a, b, c, d) = scores[0]
    u, v = dirs[a] - dirs[b], dirs[c] - dirs[d]
    axis = _angle(u / np.linalg.norm(u), v / np.linalg.norm(v))
    if score < 135 or score - scores[1][0] < 15 or min(axis, 180 - axis) < 35:
        return None
    order = [a, b, c, d]
    return {
        "center": center,
        "lo": lo,
        "roi": roi,
        "inner": inner,
        "local": local,
        "ports": np.array(ports)[order],
        "tips": np.array(tips)[order],
        "angle": score,
        "axis": min(axis, 180 - axis),
    }


def _routes(site, spacing):
    """Try both shaft orders; the two six-connected paths must be voxel-disjoint."""
    ports = site["ports"]
    inner = site["inner"]
    radius = ndi.distance_transform_edt(np.pad(site["local"], 1), sampling=spacing)[
        1:-1, 1:-1, 1:-1
    ]
    coords = np.argwhere(inner)
    xyz = coords * spacing
    costs = []
    for a, b in ports.reshape(2, 2, 3):
        ray = (b - a) * spacing
        t = np.clip((xyz - a * spacing) @ ray / (ray @ ray), 0, 1)
        distance = np.linalg.norm(xyz - a * spacing - t[:, None] * ray, axis=1)
        cost = np.full(inner.shape, np.inf)
        cost[tuple(coords.T)] = 1 + distance / 200 + 100 / (radius[tuple(coords.T)] + 1)
        cost[tuple(a)] = cost[tuple(b)] = 1
        costs.append(cost)
    best = None
    for order in ((0, 1), (1, 0)):
        used = np.zeros(inner.shape, np.uint8)
        total = 0.0
        for idx in order:
            cost = costs[idx].copy()
            cost[used != 0] = np.inf
            start, end = map(tuple, ports[2 * idx : 2 * idx + 2])
            walk = MCP_Geometric(cost, fully_connected=False, sampling=tuple(spacing))
            dist, _ = walk.find_costs([start], [end])
            if not np.isfinite(dist[end]):
                break
            total += dist[end]
            path = np.asarray(walk.traceback(end))
            used[tuple(path.T)] = idx + 1
        else:
            if best is None or total < best[0]:
                best = (total, used)
    return None if best is None else best[1]


def _partition(mask, site, spacing):
    """Lock the four exterior arms and both through-paths before filling the contact."""
    paths = _routes(site, spacing)
    if paths is None:
        return None, "no_disjoint_paths"
    outside = mask.copy()
    outside[site["roi"]] &= ~site["inner"]
    cc, n = cc3d.connected_components(outside, connectivity=6, return_N=True)
    ids = cc[site["roi"]][tuple(site["ports"].T)]
    if np.any(ids == 0) or set(ids[:2]) & set(ids[2:]):
        return None, "arms_reconnect_outside_site"
    lut = np.zeros(n + 1, np.uint8)
    lut[ids[:2]] = 1
    lut[ids[2:]] = 2
    pieces = lut[cc]
    local = pieces[site["roi"]]
    local[paths != 0] = paths[paths != 0]
    # Include any small side branches attached only through the junction.
    unknown = mask & (pieces == 0)
    if unknown.any():
        box = ndi.find_objects(unknown, max_label=1)[0]
        roi = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1)) for s, n in zip(box, mask.shape))
        patch = mask[roi]
        distance = ndi.distance_transform_edt(np.pad(patch, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
        pieces[roi] = watershed(-distance, pieces[roi], mask=patch, connectivity=1)
    if (
        not np.array_equal(pieces > 0, mask)
        or cc3d.connected_components(pieces, connectivity=6, return_N=True)[1] != 2
    ):
        return None, "child_connectivity_or_support"
    tips = pieces[site["roi"]][tuple(site["tips"].T)]
    if tips.tolist() != [1, 1, 2, 2]:
        return None, "arm_identity_failed"
    return pieces, "paired_connected_paths"


def crossing_fragments(mask, skeleton, spacing, faces=(False,) * 6):
    """Return a compact partition and audit. Skeleton vertices are local voxel indices in ZYX."""
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("crossing repair requires positive finite ZYX nm spacing")
    if skeleton is None:
        raise ValueError("dendrite_crossings requires the target skeleton")
    vertices, edges = map(np.asarray, skeleton)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("skeleton must have N×3 vertices and M×2 edges")
    if vertices.dtype.kind not in "iu" or edges.dtype.kind not in "iu":
        raise ValueError("skeleton vertices and edge indices must be integers")
    if np.any(vertices < 0) or np.any(vertices >= mask.shape) or not mask[tuple(vertices.T)].all():
        raise ValueError("skeleton vertices must be inside the selected parent")
    if np.any(edges < 0) or np.any(edges >= len(vertices)) or np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError("invalid skeleton edge")
    labels = mask.astype(np.uint32)
    records = []
    centers = _junctions(vertices.astype(np.int64), edges, spacing)
    # Keep only scalar coordinates between candidates; a full patch per candidate is unnecessary.
    ranked = []
    for center in centers:
        site = _shell(mask, center, spacing, faces)
        if site is not None:
            ranked.append((-site["angle"], center))
    accepted = []
    for _, center in sorted(ranked):
        if any(np.linalg.norm((np.array(center) - p) * spacing) < _INNER for p in accepted):
            continue
        parent = labels[center]
        current = labels == parent
        site = _shell(current, center, spacing, faces)
        if site is None:
            continue
        pieces, reason = _partition(current, site, spacing)
        record = {
            "center_zyx": list(map(int, center)),
            "min_pair_angle_deg": site["angle"],
            "axis_angle_deg": site["axis"],
            "paired_arms_zyx": (site["tips"] + site["lo"]).tolist(),
            "decision": reason,
        }
        records.append(record)
        if pieces is not None:
            # Preserve the largest part's local ID, including across repeated cuts.
            smaller = 1 if np.count_nonzero(pieces == 1) < np.count_nonzero(pieces == 2) else 2
            labels[pieces == smaller] = labels.max() + 1
            accepted.append(np.asarray(center))
    return labels, {
        "mode": "dendrite_crossings",
        "junction_centers": len(centers),
        "sites": records,
        "accepted": len(accepted),
        "coordinate_frame": "target ROI ZYX voxels",
    }
