"""Locate face-dependent dendrite joins and construct local review alternatives."""

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph


def _adjacency(points, shape):
    """Six-neighbour adjacency on sorted occupied indices; never wrap rows or planes."""
    xyz = np.column_stack(np.unravel_index(points, shape))
    nodes = np.arange(len(points), dtype=np.int32)
    starts, ends = [], []
    for axis, step in enumerate((int(shape[1]) * int(shape[2]), int(shape[2]), 1)):
        src = nodes[xyz[:, axis] < shape[axis] - 1]
        nbr = points[src] + step
        dst = np.searchsorted(points, nbr)
        valid = dst < len(points)
        src, dst, nbr = src[valid], dst[valid], nbr[valid]
        valid = points[dst] == nbr
        starts.append(src[valid])
        ends.append(dst[valid].astype(np.int32))
    a, b = np.concatenate(starts), np.concatenate(ends)
    adj = sparse.csr_matrix((np.ones(len(a), np.uint8), (a, b)), shape=(len(points), len(points)))
    return adj.maximum(adj.T), xyz


def _cores(graph, normal, layers, minimum):
    interior = np.flatnonzero(normal >= layers)
    sub = graph[interior][:, interior]
    n, labels = csgraph.connected_components(sub, directed=False)
    sizes = np.bincount(labels, minlength=n)
    keep = np.flatnonzero(sizes >= minimum)
    keep = keep[np.argsort(-sizes[keep], kind="stable")]
    lut = np.zeros(n, np.int32)
    lut[keep] = np.arange(1, len(keep) + 1)
    markers = np.zeros(len(normal), np.int32)
    markers[interior] = lut[labels]
    _, first = np.unique(labels, return_index=True)
    return markers, interior[first[keep]], sizes[keep].tolist()


def _preview(graph, markers, coords, normal, layers):
    # Shortest paths on the six-neighbour graph assign equal-cost band voxels
    # without constructing a dense empty bounding box.
    _, _, source = csgraph.dijkstra(
        graph,
        indices=np.flatnonzero(markers),
        min_only=True,
        unweighted=True,
        return_predecessors=True,
    )
    if np.any(source < 0):
        return None
    parts = markers[source].astype(np.uint8)
    for label in (1, 2):
        selected = parts == label
        if (
            csgraph.connected_components(
                graph[selected][:, selected], directed=False, return_labels=False
            )
            != 1
        ):
            return None
    a, b = graph.nonzero()
    cut = (a < b) & (parts[a] != parts[b])
    a, b = a[cut], b[cut]
    nearest = np.where(normal[a] <= normal[b], a, b)
    if not len(nearest) or np.any(normal[nearest] >= layers):
        return None
    return parts, coords[nearest]


def sparse_border_bridges(
    indices,
    shape,
    voxel_nm_zyx,
    volume_boundary_faces,
    *,
    min_core_voxels,
    depths_nm=(250, 500, 1000),
):
    """Screen sorted, unique C-order foreground indices in a ZYX volume.

    Preview indices use the input grid. Child values correspond one-to-one to
    those indices and cover exactly one original six-connected component.
    """
    shape = np.asarray(shape)
    points = np.asarray(indices)
    sp = np.asarray(voxel_nm_zyx, dtype=float)
    faces = np.asarray(volume_boundary_faces)
    depths = np.asarray(depths_nm, dtype=float)
    if shape.shape != (3,) or shape.dtype.kind not in "iu" or np.any(shape < 0):
        raise ValueError("Expected a 3D volume shape")
    if (
        points.ndim != 1
        or points.dtype.kind not in "iu"
        or (
            len(points)
            and (
                points[0] < 0
                or points[-1] >= int(shape[0]) * int(shape[1]) * int(shape[2])
                or np.any(points[1:] <= points[:-1])
            )
        )
    ):
        raise ValueError("Expected sorted unique foreground indices within the volume")
    if sp.shape != (3,) or not np.all(np.isfinite(sp) & (sp > 0)):
        raise ValueError("Expected finite positive ZYX voxel spacing")
    if faces.shape != (6,) or faces.dtype.kind != "b":
        raise ValueError("Specify six boolean acquisition face flags")
    if (
        depths.ndim != 1
        or len(depths) < 2
        or not np.all(np.isfinite(depths) & (depths > 0))
        or not np.all(np.diff(depths) > 0)
    ):
        raise ValueError("Expected at least two positive increasing depths in nm")
    if (
        isinstance(min_core_voxels, bool)
        or not isinstance(min_core_voxels, (int, np.integer))
        or min_core_voxels < 1
    ):
        raise ValueError("min_core_voxels must be a positive integer")
    records, previews = [], []
    if not faces.any() or not points.size:
        return records, previews
    graph, xyz = _adjacency(points.astype(np.int64, copy=False), shape)
    _, components = csgraph.connected_components(graph, directed=False)
    # Only connected components that have a voxel on a true face can contribute.
    for face in np.flatnonzero(faces):
        axis, high = divmod(int(face), 2)
        distance = shape[axis] - 1 - xyz[:, axis] if high else xyz[:, axis]
        for cid in np.unique(components[distance == 0]):
            selected = np.flatnonzero(components == cid)
            sub = graph[selected][:, selected]
            normal, coords = distance[selected], xyz[selected]
            row = {
                "face": "zyx"[axis] + ("+" if high else "-"),
                "component": int(cid) + 1,
                "depths": [],
                "stable": False,
                "status": "touch",
            }
            records.append(row)
            previous = None
            for nm in depths:
                layers = max(1, int(np.rint(nm / sp[axis])))
                markers, anchors, sizes = _cores(sub, normal, layers, min_core_voxels)
                row["depths"].append({"nm": float(nm), "layers": layers, "cores_vox": sizes})
                if previous is not None:
                    prev, prev_sizes, prev_layers, prev_nm = previous
                    ancestors = set(prev[anchors]) - {0}
                    if layers > prev_layers and len(ancestors) >= 2:
                        row["stable"] = True
                        if row["status"] == "touch":
                            row["status"] = "stable_multiple_or_unlocalized"
                        if len(prev_sizes) == 2 and row["status"] != "review":
                            prop = _preview(sub, prev, coords, normal, prev_layers)
                            if prop is not None:
                                parts, contact = prop
                                idx = np.argmin(
                                    np.linalg.norm((contact - contact.mean(0)) * sp, axis=1)
                                )
                                point = contact[idx]
                                depth = shape[axis] - 1 - point[axis] if high else point[axis]
                                row.update(
                                    status="review",
                                    contact_zyx=point.tolist(),
                                    contact_depth_nm=float((depth + 0.5) * sp[axis]),
                                    tested_pair_nm=[float(prev_nm), float(nm)],
                                    child_voxels=np.bincount(parts)[1:].tolist(),
                                    cut_edges=len(contact),
                                )
                                previews.append(
                                    {"record": row, "indices": points[selected], "values": parts}
                                )
                previous = markers, sizes, layers, nm
    return records, previews


def border_bridges(
    mask, voxel_nm_zyx, volume_boundary_faces, *, min_core_voxels, depths_nm=(250, 500, 1000)
):
    """Screen a dense ZYX mask and return records and tight local preview arrays.

    Face order is Z-, Z+, Y-, Y+, X-, X+. Set a face only when that crop face
    coincides with the acquisition volume. Origins and contact points are relative
    to the supplied mask. Each preview covers one original six-connected component.
    A bent shaft or a real bifurcation can produce identical evidence.
    """
    mask = np.asarray(mask, dtype=bool)
    records, alternatives = sparse_border_bridges(
        np.flatnonzero(mask),
        mask.shape,
        voxel_nm_zyx,
        volume_boundary_faces,
        min_core_voxels=min_core_voxels,
        depths_nm=depths_nm,
    )
    previews = []
    for alt in alternatives:
        pts = np.column_stack(np.unravel_index(alt["indices"], mask.shape))
        lo = pts.min(0)
        parts = np.zeros(pts.max(0) - lo + 1, np.uint8)
        parts[tuple((pts - lo).T)] = alt["values"]
        previews.append({"record": alt["record"], "origin_zyx": lo.tolist(), "parts": parts})
    return records, previews
