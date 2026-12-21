"""Experimental geometric enclosure evidence for clusters of one selected parent.

These measurements suggest links; they do not identify biological nuclei or edit
the segmentation. Background gaps are excluded from the host-support denominator
but retained in shell coverage and occupancy measurements.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

__all__ = ["nucleus_enclosure_links"]


def _natural_boundary(mask: np.ndarray) -> np.ndarray:
    """Candidate voxels with an observed noncandidate face neighbor.

    Array-edge faces are unknown, not candidate/background interfaces.
    """
    boundary = np.zeros_like(mask)
    for axis in range(3):
        lower, upper = [slice(None)] * 3, [slice(None)] * 3
        lower[axis], upper[axis] = slice(None, -1), slice(1, None)
        low, high = tuple(lower), tuple(upper)
        boundary[low] |= mask[low] & ~mask[high]
        boundary[high] |= mask[high] & ~mask[low]
    return boundary


def _context_surface(
    mask: np.ndarray, origin: np.ndarray, roi_shape: tuple, spacing: np.ndarray, shell_nm: float
) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    """Natural boundary and the subset with every shell sample inside the ROI."""
    natural = _natural_boundary(mask)
    eligible = natural.copy()
    missing_faces = []
    for axis in range(3):
        coordinate = np.arange(mask.shape[axis], dtype=np.float64) + origin[axis]
        broadcast_shape = [1, 1, 1]
        broadcast_shape[axis] = mask.shape[axis]
        for distance in (
            (coordinate + 1) * spacing[axis],
            (roi_shape[axis] - coordinate) * spacing[axis],
        ):
            incomplete = distance.reshape(broadcast_shape) <= shell_nm
            missing_faces.append(bool(np.any(natural & incomplete)))
            eligible &= ~incomplete
    return natural, eligible, missing_faces


def _elongation(mask: np.ndarray, spacing: np.ndarray, count: int) -> float | None:
    """Return the physical covariance axis ratio without allocating an N-by-3 cloud."""
    axes = [np.arange(size, dtype=np.float64) * step for size, step in zip(mask.shape, spacing)]
    centered = []
    covariance: np.ndarray = np.zeros((3, 3), dtype=np.float64)
    for axis in range(3):
        marginal = mask.sum(axis=tuple(i for i in range(3) if i != axis))
        coordinate = axes[axis] - np.dot(marginal, axes[axis]) / count
        centered.append(coordinate)
        covariance[axis, axis] = np.dot(marginal, coordinate**2) / count
    for left, right, equation in ((0, 1, "ijk,i,j->"), (0, 2, "ijk,i,k->"), (1, 2, "ijk,j,k->")):
        value = (
            np.einsum(
                equation, mask, centered[left], centered[right], dtype=np.float64, optimize=True
            )
            / count
        )
        covariance[left, right] = covariance[right, left] = value
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues[0] <= np.finfo(np.float64).eps * max(1.0, eigenvalues[-1]):
        return None
    return float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))


def nucleus_enclosure_links(
    clusters: np.ndarray,
    *,
    voxel_nm_zyx,
    shell_nm: float = 120.0,
    min_volume_um3: float = 15.0,
    min_radius_nm: float = 900.0,
    max_elongation: float = 1.5,
    min_host_fraction: float = 0.8,
    max_other_fraction: float = 0.05,
    min_occupied_fraction: float = 0.1,
    min_host_surface_fraction: float = 0.8,
    min_observed_surface_fraction: float = 0.5,
    boundary_mode: str = "abstain",
    volume_boundary_faces=None,
    exterior_labels: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], list[dict[str, Any]]]:
    """Propose candidate-to-larger-host links from a physical shell across gaps.

    ``clusters`` is a uint32 ZYX array with compact labels 1..N, zero outside
    the selected parent. ``exterior_labels`` optionally marks unrelated occupied
    voxels with nonzero values; it must not overlap selected-parent clusters.
    Host fractions use neighboring clusters plus unrelated occupancy as support.
    ``other_fraction`` specifically measures unrelated occupancy in that support.
    ``occupied_fraction`` uses ``evidence_shell_voxels``: the complete exterior
    shell for an interior candidate, or the eligible observed-surface shell below.
    ``host_surface_fraction`` is the fraction of candidate boundary voxels whose
    centers are within ``shell_nm`` of a host voxel center, using physical EDT
    distances. A boundary voxel has at least one of its six face neighbors
    outside the candidate. This is a voxel fraction, not a surface-area fraction.

    ``boundary_mode='observed'`` permits censoring only on explicitly declared
    volume faces, in Z-low/Z-high/Y-low/Y-high/X-low/X-high order. An arbitrary
    ROI crop still requires more context. Observed mode excludes cut-plane faces
    and natural boundary voxels whose radius-``shell_nm`` search includes any
    unobserved voxel center. Its shell is the observed exterior within that
    distance of the remaining eligible boundary. At least
    ``min_observed_surface_fraction`` of the observed natural boundary must
    remain. This fraction does not estimate the unknown complete surface.

    Volume and padded-mask inscribed radius remain conservative observed lower
    bounds. For a volume-cut candidate, covariance elongation is recorded but
    cannot establish whole-object shape, so its shape gate is explicitly unused.
    The observed-surface path therefore makes no roundness or nucleus claim.

    Every present cluster receives a diagnostic record. A rejected record can
    have null measurements when an earlier eligibility test already failed.
    Links remain experimental geometric evidence, never biological ground truth.
    Inputs are never modified.
    """
    clusters = np.asarray(clusters)
    if clusters.ndim != 3 or any(size == 0 for size in clusters.shape):
        raise ValueError("clusters must have a nonempty ZYX shape")
    if clusters.dtype != np.uint32:
        raise ValueError("clusters must have dtype uint32 and compact labels 1..N")
    spacing = np.asarray(voxel_nm_zyx, dtype=np.float64)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("voxel_nm_zyx must contain three finite positive values")
    parameters = {
        "shell_nm": shell_nm,
        "min_volume_um3": min_volume_um3,
        "min_radius_nm": min_radius_nm,
        "max_elongation": max_elongation,
        "min_host_fraction": min_host_fraction,
        "max_other_fraction": max_other_fraction,
        "min_occupied_fraction": min_occupied_fraction,
        "min_host_surface_fraction": min_host_surface_fraction,
        "min_observed_surface_fraction": min_observed_surface_fraction,
    }
    try:
        finite_scalars = all(
            np.isscalar(value) and bool(np.isfinite(value)) for value in parameters.values()
        )
    except (TypeError, ValueError):
        finite_scalars = False
    if not finite_scalars:
        raise ValueError("enclosure parameters must be finite scalars")
    if shell_nm <= 0 or min_volume_um3 < 0 or min_radius_nm < 0 or max_elongation < 1:
        raise ValueError("invalid enclosure shell, volume, radius, or elongation threshold")
    if any(
        not 0 <= value <= 1
        for value in (
            min_host_fraction,
            max_other_fraction,
            min_occupied_fraction,
            min_host_surface_fraction,
            min_observed_surface_fraction,
        )
    ):
        raise ValueError("enclosure fraction thresholds must lie in [0, 1]")
    if boundary_mode not in {"abstain", "observed"}:
        raise ValueError("boundary_mode must be 'abstain' or 'observed'")
    if volume_boundary_faces is None:
        volume_faces: np.ndarray = np.zeros(6, dtype=bool)
    else:
        volume_faces = np.asarray(volume_boundary_faces)
        if volume_faces.shape != (6,) or volume_faces.dtype != np.bool_:
            raise ValueError("volume_boundary_faces must contain six booleans")
    exterior = None if exterior_labels is None else np.asarray(exterior_labels)
    if exterior is not None:
        if exterior.shape != clusters.shape or exterior.dtype.kind not in "biu":
            raise ValueError("exterior_labels must be a matching boolean or integer ZYX array")
        if np.any((clusters != 0) & (exterior != 0)):
            raise ValueError("exterior_labels must not overlap selected-parent clusters")

    labels, counts = np.unique(clusters, return_counts=True)
    present = labels != 0
    labels, counts = labels[present], counts[present]
    if not np.array_equal(labels, np.arange(1, len(labels) + 1, dtype=np.uint32)):
        raise ValueError("clusters must use compact labels 1..N")
    if not len(labels):
        return [], []
    boxes = ndimage.find_objects(clusters, max_label=len(labels))
    sizes = {int(label): int(count) for label, count in zip(labels, counts)}
    voxel_um3 = float(np.prod(spacing / 1000.0))
    halo = np.ceil(shell_nm / spacing).astype(np.int64) + 1
    links: list[tuple[int, int]] = []
    records: list[dict[str, Any]] = []

    for label, bbox in zip(labels, boxes):
        candidate = int(label)
        count = sizes[candidate]
        cut_faces = np.asarray(
            [
                face
                for bound, size in zip(bbox, clusters.shape)
                for face in (bound.start == 0, bound.stop == size)
            ]
        )
        shape_censored = bool(np.any(cut_faces & volume_faces))
        record: dict[str, Any] = {
            "candidate_id": candidate,
            "host_id": None,
            "accepted": False,
            "reason": None,
            "candidate_voxels": count,
            "volume_um3": count * voxel_um3,
            "radius_nm": None,
            "elongation": None,
            "candidate_touches_roi_edge": bool(np.any(cut_faces)),
            "boundary_mode": boundary_mode,
            "volume_boundary_faces": volume_faces.tolist(),
            "candidate_cut_faces": cut_faces.tolist(),
            "shape_censored": shape_censored,
            "shape_gate_used": False,
            "shape_gate_reason": "not_evaluated",
            "volume_radius_are_lower_bounds": shape_censored,
            "cut_face_voxel_counts": None,
            "full_shell_voxels": None,
            "observed_shell_voxels": None,
            "shell_coverage_fraction": None,
            "shell_truncated": None,
            "gap_voxels": None,
            "neighbor_counts": {},
            "unrelated_voxels": None,
            "observed_support_voxels": None,
            "occupied_fraction": None,
            "host_fraction": None,
            "other_fraction": None,
            "nonhost_cluster_fraction": None,
            "candidate_surface_voxels": None,
            "host_covered_surface_voxels": None,
            "host_surface_fraction": None,
            "observed_natural_surface_voxels": None,
            "eligible_surface_voxels": None,
            "censored_surface_voxels": None,
            "observed_surface_fraction": None,
            "min_observed_surface_fraction": min_observed_surface_fraction,
            "missing_context_faces": None,
            "observed_surface_rule_used": False,
            "evidence_shell_voxels": None,
            "virtual_shell_voxels": None,
        }
        records.append(record)
        if record["volume_um3"] < min_volume_um3:
            record["reason"] = "below_min_volume"
            continue
        if record["candidate_touches_roi_edge"]:
            if boundary_mode == "abstain":
                record["reason"] = "candidate_truncated_by_roi_edge"
                continue
            if np.any(cut_faces & ~volume_faces):
                record["reason"] = "candidate_truncated_by_roi_crop"
                continue
        mask = clusters[bbox] == label
        record["cut_face_voxel_counts"] = [
            (
                int(np.count_nonzero(np.take(mask, side, axis=axis)))
                if cut_faces[2 * axis + end]
                else 0
            )
            for axis in range(3)
            for end, side in enumerate((0, -1))
        ]
        elongation = _elongation(mask, spacing, count)
        record["elongation"] = elongation
        record["shape_gate_used"] = not shape_censored
        record["shape_gate_reason"] = (
            "volume_cut_covariance_censored" if shape_censored else "uncensored_observed_shape"
        )
        if not shape_censored and (elongation is None or elongation > max_elongation):
            record["reason"] = "elongated_or_degenerate"
            continue
        radius = float(ndimage.distance_transform_edt(np.pad(mask, 1), sampling=spacing).max())
        record["radius_nm"] = radius
        if radius < min_radius_nm:
            record["reason"] = "below_min_radius"
            continue

        # A virtual halo also contains out-of-ROI samples, allowing explicit
        # comparison of complete shell support with the observed ROI portion.
        padded = np.pad(mask, tuple((int(width), int(width)) for width in halo))
        shell = (~padded) & (ndimage.distance_transform_edt(~padded, sampling=spacing) <= shell_nm)
        origin = np.asarray([bound.start for bound in bbox]) - halo
        end = np.asarray([bound.stop for bound in bbox]) + halo
        observed_lo = np.maximum(origin, 0)
        observed_hi = np.minimum(end, clusters.shape)
        global_slice = tuple(slice(int(lo), int(hi)) for lo, hi in zip(observed_lo, observed_hi))
        local_slice = tuple(
            slice(int(lo - start), int(hi - start))
            for lo, hi, start in zip(observed_lo, observed_hi, origin)
        )
        observed_shell = shell[local_slice]
        full_count = int(np.count_nonzero(shell))
        observed_count = int(np.count_nonzero(observed_shell))
        local_clusters = clusters[global_slice]
        candidate_mask = local_clusters == label
        natural, eligible, missing_faces = _context_surface(
            candidate_mask, observed_lo, clusters.shape, spacing, shell_nm
        )
        natural_count = int(np.count_nonzero(natural))
        eligible_count = int(np.count_nonzero(eligible))
        observed_fraction = eligible_count / natural_count if natural_count else 0.0
        record.update(
            virtual_shell_voxels=full_count,
            full_shell_voxels=None if shape_censored else full_count,
            observed_shell_voxels=observed_count,
            shell_coverage_fraction=(
                None if shape_censored else (observed_count / full_count if full_count else 0.0)
            ),
            shell_truncated=observed_count < full_count,
            observed_natural_surface_voxels=natural_count,
            eligible_surface_voxels=eligible_count,
            censored_surface_voxels=natural_count - eligible_count,
            observed_surface_fraction=observed_fraction,
            missing_context_faces=missing_faces,
        )
        evidence_shell = observed_shell
        if boundary_mode == "observed":
            if np.any(np.asarray(missing_faces) & ~volume_faces):
                record["reason"] = "shell_truncated_by_roi_crop"
                continue
            record["observed_surface_rule_used"] = shape_censored or eligible_count < natural_count
            if not eligible_count or observed_fraction < min_observed_surface_fraction:
                record["reason"] = "insufficient_observed_surface_context"
                continue
            if record["observed_surface_rule_used"]:
                evidence_shell = ~candidate_mask & (
                    ndimage.distance_transform_edt(~eligible, sampling=spacing) <= shell_nm
                )
        evidence_count = int(np.count_nonzero(evidence_shell))
        neighbor_labels, neighbor_sizes = np.unique(
            local_clusters[evidence_shell], return_counts=True
        )
        neighbors = {
            int(neighbor): int(size)
            for neighbor, size in zip(neighbor_labels, neighbor_sizes)
            if neighbor != 0
        }
        unrelated = (
            int(np.count_nonzero(exterior[global_slice][evidence_shell]))
            if exterior is not None
            else 0
        )
        support = sum(neighbors.values()) + unrelated
        record.update(
            evidence_shell_voxels=evidence_count,
            gap_voxels=evidence_count - support,
            neighbor_counts=neighbors,
            unrelated_voxels=unrelated,
            observed_support_voxels=support,
            occupied_fraction=support / evidence_count if evidence_count else 0.0,
            other_fraction=unrelated / support if support else 0.0,
        )
        if not full_count:
            record["reason"] = "empty_physical_shell"
            continue
        if record["shell_truncated"] and boundary_mode == "abstain":
            record["reason"] = "shell_truncated_by_roi_edge"
            continue
        if not support or record["occupied_fraction"] < min_occupied_fraction:
            record["reason"] = "insufficient_occupied_shell"
            continue
        if not neighbors:
            record["reason"] = "no_same_parent_host"
            continue
        ranked = sorted(neighbors, key=lambda neighbor: (-neighbors[neighbor], neighbor))
        host = ranked[0]
        record.update(
            host_id=host,
            host_fraction=neighbors[host] / support,
            nonhost_cluster_fraction=(sum(neighbors.values()) - neighbors[host]) / support,
        )
        if len(ranked) > 1 and neighbors[ranked[1]] == neighbors[host]:
            record["reason"] = "ambiguous_host_tie"
        elif record["host_fraction"] < min_host_fraction:
            record["reason"] = "insufficient_host_fraction"
        elif record["other_fraction"] > max_other_fraction:
            record["reason"] = "unrelated_parent_support"
        elif sizes[host] <= count:
            record["reason"] = "host_not_larger_than_candidate"
        else:
            boundary = eligible if record["observed_surface_rule_used"] else natural
            host_distance = ndimage.distance_transform_edt(local_clusters != host, sampling=spacing)
            boundary_count = int(np.count_nonzero(boundary))
            covered_count = int(np.count_nonzero(boundary & (host_distance <= shell_nm)))
            surface_fraction = covered_count / boundary_count
            record.update(
                candidate_surface_voxels=boundary_count,
                host_covered_surface_voxels=covered_count,
                host_surface_fraction=surface_fraction,
            )
            if surface_fraction < min_host_surface_fraction:
                record["reason"] = "insufficient_host_surface_coverage"
                continue
            record["accepted"] = True
            record["reason"] = (
                "experimental_observed_surface_link"
                if record["observed_surface_rule_used"]
                else "experimental_enclosure_link"
            )
            links.append((candidate, host))

    return links, records
