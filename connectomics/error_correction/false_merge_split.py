"""Targeted, voxel-preserving false-merge proposals from existing affinities.

Run with ``python -m connectomics.error_correction.false_merge_split
--config settings.yaml``. See ``FALSE_MERGE_SPLIT.md`` beside this module.
This is an experimental decoder; its outputs require biological validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import zarr
from omegaconf import OmegaConf

from .dendrite_crossings import crossing_fragments
from .split_emission import piece_counts, plan_emission
from .split_enclosure import nucleus_enclosure_links
from .split_fragments import normalize_affinities, split_fragments
from .split_graph import agglomerate, contacts


@dataclass
class FragmentConfig:
    mode: str = "tubes"
    axis: int = 0
    seed_threshold: float = 0.9
    min_seed_voxels: int = 50
    min_overlap_voxels: int = 100
    min_overlap_fraction: float = 0.2


@dataclass
class EnclosureConfig:
    enabled: bool = False
    boundary_mode: str = "abstain"
    min_observed_surface_fraction: float = 0.5
    shell_nm: float = 120.0
    min_volume_um3: float = 15.0
    min_radius_nm: float = 900.0
    max_elongation: float = 1.5
    min_host_fraction: float = 0.8
    max_other_fraction: float = 0.05
    min_occupied_fraction: float = 0.1
    min_host_surface_fraction: float = 0.8


@dataclass
class PointConstraint:
    parent: str = ""
    relation: str = "cannot_link"
    points_zyx: list[list[int]] = field(default_factory=list)


@dataclass
class SplitConfig:
    segmentation: str = ""
    segmentation_key: str = ""
    affinities: str = ""
    affinity_key: str = ""
    # Native voxel-centred skeleton archive (<parent>_v in ZYX µm, <parent>_e edges).
    dendrite_skeletons: str = ""
    output_dir: str = ""
    targets: list[str] = field(default_factory=list)
    voxel_nm_zyx: list[float] = field(default_factory=list)
    fragments: FragmentConfig = field(default_factory=FragmentConfig)
    enclosure: EnclosureConfig = field(default_factory=EnclosureConfig)
    premerge_threshold: float = 0.9
    merge_threshold: float = 0.85
    constraints: list[PointConstraint] = field(default_factory=list)
    max_roi_voxels: int = 300_000_000
    io_block_depth: int = 16
    save_intermediates: bool = True
    min_resolved_voxels: int = 0
    # Optional acceptance checks apply to PROCESSED targets, never protected IDs.
    control_min_largest_share: dict[str, float] = field(default_factory=dict)


def load_config(path: str | Path) -> SplitConfig:
    """Load a strict standalone workflow schema, rejecting unknown keys."""
    config = OmegaConf.merge(OmegaConf.structured(SplitConfig), OmegaConf.load(path))
    result = OmegaConf.to_object(config)
    if not isinstance(result, SplitConfig):
        raise TypeError("Expected a SplitConfig mapping")
    return result


def _id(value: str | int) -> int:
    if isinstance(value, bool) or not str(value).isdecimal():
        raise ValueError(f"Segment IDs must be positive decimal integers: {value!r}")
    number = int(value)
    if not 0 < number <= np.iinfo(np.uint64).max:
        raise ValueError(f"Segment ID outside uint64 range: {value}")
    return number


def _validate_config(config: SplitConfig) -> list[int]:
    for name in ("segmentation", "segmentation_key", "affinities", "output_dir"):
        if not getattr(config, name):
            raise ValueError(f"{name} is required")
    targets = [_id(value) for value in config.targets]
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("targets must be nonempty and unique")
    spacing = np.asarray(config.voxel_nm_zyx, dtype=float)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("voxel_nm_zyx must contain three finite positive values")
    if not 0 <= config.merge_threshold <= config.premerge_threshold <= 1:
        raise ValueError("Require 0 <= merge_threshold <= premerge_threshold <= 1")
    if config.io_block_depth < 1 or config.max_roi_voxels < 1:
        raise ValueError("I/O depth and ROI limit must be positive")
    if type(config.min_resolved_voxels) is not int or config.min_resolved_voxels < 0:
        raise ValueError("min_resolved_voxels must be a nonnegative integer")
    # Validate pure-stage parameters on a tiny empty ROI before reading data.
    if config.fragments.mode == "dendrite_crossings":
        if not config.dendrite_skeletons:
            raise ValueError("dendrite_crossings requires dendrite_skeletons")
    else:
        split_fragments(
            np.zeros((1, 1, 1), bool), np.ones((3, 1, 1, 1), np.float32), **asdict(config.fragments)
        )
    enclosure_settings = asdict(config.enclosure)
    del enclosure_settings["enabled"]
    nucleus_enclosure_links(
        np.zeros((1, 1, 1), np.uint32), voxel_nm_zyx=spacing, **enclosure_settings
    )
    for item in config.constraints:
        if _id(item.parent) not in targets:
            raise ValueError("Every constraint parent must be a selected target")
        if item.relation not in {"must_link", "cannot_link"}:
            raise ValueError("Constraint relation must be must_link or cannot_link")
        if len(item.points_zyx) != 2 or any(len(p) != 3 for p in item.points_zyx):
            raise ValueError("Each constraint requires two integer points_zyx")
        if any(type(v) is not int or v < 0 for p in item.points_zyx for v in p):
            raise ValueError("Constraint coordinates must be nonnegative integer voxel indices")
    for target, share in config.control_min_largest_share.items():
        if _id(target) not in targets or not 0 < share <= 1:
            raise ValueError("Controls must be processed targets with a share in (0, 1]")
    return sorted(targets)


def _scan_segmentation(source, targets: list[int], depth: int):
    """One bounded pass for bboxes, global ID maximum and dataset content digest."""
    bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    digest = hashlib.sha256()
    maximum = 0
    for start in range(0, source.shape[0], depth):
        block = source[start : start + depth]
        if block.dtype.kind == "i" and np.any(block < 0):
            raise ValueError("Segmentation labels must be nonnegative")
        maximum = max(maximum, int(block.max(initial=0)))
        digest.update(memoryview(np.ascontiguousarray(block)).cast("B"))
        for target in targets:
            if target > np.iinfo(block.dtype).max:
                continue
            coords = np.nonzero(block == target)
            if not coords[0].size:
                continue
            lo = np.array([int(axis.min()) for axis in coords])
            hi = np.array([int(axis.max()) + 1 for axis in coords])
            lo[0] += start
            hi[0] += start
            if target in bounds:
                lo = np.minimum(lo, bounds[target][0])
                hi = np.maximum(hi, bounds[target][1])
            bounds[target] = lo, hi
    missing = sorted(set(targets) - bounds.keys())
    if missing:
        raise ValueError(f"Target IDs absent from selected dataset: {missing}")
    return bounds, maximum, digest.hexdigest()


def _compact_lut(lut: np.ndarray) -> np.ndarray:
    compact = np.zeros_like(lut)
    if lut.size > 1:
        compact[1:] = np.unique(lut[1:], return_inverse=True)[1] + 1
    return compact


def _point_links(fragments, origin, parent: int, constraints):
    links: dict[str, list[tuple[int, int]]] = {"must_link": [], "cannot_link": []}
    for item in constraints:
        if _id(item.parent) != parent:
            continue
        ids = []
        for point in item.points_zyx:
            local = np.asarray(point) - origin
            if np.any(local < 0) or np.any(local >= fragments.shape):
                raise ValueError(f"Constraint point {point} lies outside parent {parent}")
            fragment = int(fragments[tuple(local)])
            if not fragment:
                raise ValueError(f"Constraint point {point} is not in parent {parent}")
            ids.append(fragment)
        if item.relation == "cannot_link" and ids[0] == ids[1]:
            raise ValueError(
                f"Cannot-link points in parent {parent} occupy the same initial fragment; "
                "use a finer fragment configuration or verified points in distinct pieces"
            )
        links[item.relation].append((ids[0], ids[1]))
    return links


def _filter_enclosure_links(n, inferred, forbidden, records):
    """Explicit constraints take precedence over provisional geometric links."""
    parent = list(range(n + 1))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    accepted = []
    for a, b in inferred:
        ra, rb = root(a), root(b)
        conflict = any({root(x), root(y)} == {ra, rb} for x, y in forbidden)
        if conflict:
            for record in records:
                if record["candidate_id"] == a and record["host_id"] == b:
                    record["accepted"] = False
                    record["reason"] = "explicit_cannot_link_conflict"
        else:
            parent[max(ra, rb)] = min(ra, rb)
            accepted.append((a, b))
    return accepted


def split_target(
    mask: np.ndarray,
    affinities: np.ndarray,
    config: SplitConfig,
    *,
    parent_id: int,
    origin_zyx=(0, 0, 0),
    exterior_labels: np.ndarray | None = None,
    volume_boundary_faces=(False, False, False, False, False, False),
    skeleton=None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return local final labels, initial fragments and auditable decisions.

    Inputs are read-only. Output labels are local uint32 component IDs, not global
    segment IDs. The global writer allocates those without floating-point casts.
    """
    if config.fragments.mode == "dendrite_crossings":
        fragments, fragment_stats = crossing_fragments(
            mask, skeleton, config.voxel_nm_zyx, volume_boundary_faces
        )
    else:
        fragments, fragment_stats = split_fragments(mask, affinities, **asdict(config.fragments))
    n_fragments = int(fragments.max(initial=0))
    if not n_fragments:
        raise ValueError("Selected target is empty")
    links = _point_links(fragments, np.asarray(origin_zyx), parent_id, config.constraints)
    graph = contacts(fragments, affinities, config.voxel_nm_zyx)
    prohibited = list(links["cannot_link"])
    if config.fragments.mode == "dendrite_crossings":
        # Through-path ownership is the proposal. Re-agglomerating its cut by the
        # same affinity that caused the merge would silently undo it. Explicit
        # must-links take precedence, including their transitive closure.
        closure, _ = agglomerate(n_fragments, {}, 1.0, must_link=links["must_link"])
        prohibited.extend((a, b) for a, b in graph if closure[a] != closure[b])
    pre_lut, pre_audit = agglomerate(
        n_fragments,
        graph,
        config.premerge_threshold,
        must_link=links["must_link"],
        cannot_link=prohibited,
    )
    pre_lut = _compact_lut(pre_lut)
    clusters = pre_lut[fragments]
    n_clusters = int(pre_lut.max())
    forbidden = [(int(pre_lut[a]), int(pre_lut[b])) for a, b in prohibited]
    inferred: list[tuple[int, int]] = []
    enclosure_records: list[dict[str, Any]] = []
    if config.enclosure.enabled:
        settings = asdict(config.enclosure)
        del settings["enabled"]
        inferred, enclosure_records = nucleus_enclosure_links(
            clusters,
            voxel_nm_zyx=config.voxel_nm_zyx,
            exterior_labels=exterior_labels,
            volume_boundary_faces=volume_boundary_faces,
            **settings,
        )
        inferred = _filter_enclosure_links(n_clusters, inferred, forbidden, enclosure_records)
    final_lut, final_audit = agglomerate(
        n_clusters,
        contacts(clusters, affinities, config.voxel_nm_zyx),
        config.merge_threshold,
        must_link=inferred,
        cannot_link=forbidden,
    )
    final_lut = _compact_lut(final_lut)
    result = final_lut[clusters]
    if not np.array_equal(result > 0, mask):
        raise RuntimeError("Internal error: target voxel support changed")
    sizes = piece_counts(result)
    report = {
        "parent_id": str(parent_id),
        "target_voxels": int(mask.sum()),
        "fragment_stats": fragment_stats,
        "initial_contact_edges": len(graph),
        "initial_contacts": [
            {"fragments": [a, b], "mean_affinity": total / area, "area_nm2": area}
            for (a, b), (total, area) in sorted(graph.items())
        ],
        "premerge_clusters": n_clusters,
        "premerge": pre_audit,
        "enclosure": enclosure_records,
        "final_merge": final_audit,
        "pieces": len(sizes),
        "largest_child_share": float(sizes.max() / sizes.sum()),
        "fragment_to_precluster": [int(v) for v in pre_lut],
        "precluster_to_piece": [int(v) for v in final_lut],
        "point_constraints": links,
        "volume_boundary_faces": [bool(v) for v in volume_boundary_faces],
    }
    return result, fragments, report


def _revision():
    try:
        root = Path(__file__).resolve().parents[3]
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"commit": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def run(config: SplitConfig) -> dict[str, Any]:
    """Write a new directory; remove only this invocation's incomplete files on failure."""
    targets = _validate_config(config)
    seg_path = Path(config.segmentation).expanduser().resolve()
    aff_path = Path(config.affinities).expanduser().resolve()
    destination = Path(config.output_dir).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")
    if destination == seg_path or destination == aff_path or aff_path in destination.parents:
        raise ValueError("Output must not alias or be inside an input")
    # Reserve a fresh output directory. report.json is the completion marker.
    destination.mkdir(parents=True, exist_ok=False)
    try:
        report = _run_into(config, targets, seg_path, aff_path, destination)
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    except BaseException:
        shutil.rmtree(destination)
        raise


def _run_into(config, targets, seg_path, aff_path, destination):
    aff_store = zarr.open(str(aff_path), mode="r")
    affinity = aff_store[config.affinity_key] if config.affinity_key else aff_store
    before = seg_path.stat()
    with ExitStack() as stack:
        handle = stack.enter_context(h5py.File(seg_path, "r"))
        archive = None
        if config.fragments.mode == "dendrite_crossings":
            archive = stack.enter_context(np.load(config.dendrite_skeletons, allow_pickle=False))
        source = handle[config.segmentation_key]
        if (
            not isinstance(source, h5py.Dataset)
            or source.ndim != 3
            or source.dtype.kind not in "ui"
        ):
            raise ValueError("Segmentation must be a 3D unsigned/nonnegative integer HDF5 dataset")
        if not hasattr(affinity, "shape") or tuple(affinity.shape) != (3, *source.shape):
            raise ValueError(
                "Affinities must be an array of shape (3, Z, Y, X) matching segmentation"
            )
        if affinity.dtype != np.uint8 and not np.issubdtype(affinity.dtype, np.floating):
            raise ValueError("Affinities must be uint8/255 or floating probabilities")
        bounds, maximum, digest = _scan_segmentation(source, targets, config.io_block_depth)
        report = {
            "schema": "targeted-false-merge-split/2",
            "status": "experimental_proposal",
            "created_utc": datetime.now(UTC).isoformat(),
            "code": _revision(),
            "config": asdict(config),
            "sources": {
                "segmentation": str(seg_path),
                "segmentation_key": config.segmentation_key,
                "segmentation_dtype": str(source.dtype),
                "segmentation_shape": list(source.shape),
                "segmentation_content_sha256": digest,
                "affinities": str(aff_path),
                "affinity_key": config.affinity_key,
                "affinity_dtype": str(affinity.dtype),
                "affinity_convention": "CZYX; channels +Z,+Y,+X; edge(p,p+axis) stored at p",
            },
            "targets": [],
            "controls": [],
            "biological_acceptance": "not_evaluated",
            "requires_status_mask": True,
            "assignment_contract": (
                "main retains original parent labels at unresolved voxels as baseline "
                "placeholders; object_assignment is zero there; read unresolved with main"
            ),
        }
        spacing = np.asarray(config.voxel_nm_zyx)
        halo = np.ones(3, dtype=int)
        if config.enclosure.enabled:
            halo = np.ceil(config.enclosure.shell_nm / spacing).astype(int) + 2
        with h5py.File(destination / "seg.h5", "w") as output:
            corrected = output.create_dataset(
                "main", shape=source.shape, dtype=np.uint64, chunks=True, compression="gzip"
            )
            corrected.attrs["voxel_nm_zyx"] = config.voxel_nm_zyx
            for key in ("frame", "factor_zyx", "grid_phase_l0"):
                if key in source.attrs:
                    corrected.attrs[key] = source.attrs[key]
            corrected.attrs["source_dataset"] = config.segmentation_key
            corrected.attrs["requires_status_mask"] = True
            corrected.attrs["unresolved_dataset"] = "unresolved"
            corrected.attrs["object_assignment_dataset"] = "object_assignment"
            unresolved = output.create_dataset(
                "unresolved", shape=source.shape, dtype=np.uint8, chunks=True, compression="gzip"
            )
            assigned = output.create_dataset(
                "object_assignment",
                shape=source.shape,
                dtype=np.uint64,
                chunks=True,
                compression="gzip",
            )
            assigned.attrs["zero_means"] = "background or unknown; consult main and unresolved"
            for start in range(0, source.shape[0], config.io_block_depth):
                corrected[start : start + config.io_block_depth] = source[
                    start : start + config.io_block_depth
                ]
            for target in targets:
                lo, hi = bounds[target]
                lo, hi = np.maximum(0, lo - halo), np.minimum(source.shape, hi + halo)
                roi_shape = hi - lo
                if math.prod(int(v) for v in roi_shape) > config.max_roi_voxels:
                    raise ValueError(f"Parent {target} exceeds max_roi_voxels: {tuple(roi_shape)}")
                roi = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
                local = source[roi]
                mask = local == target
                raw_aff = np.ascontiguousarray(affinity[(slice(None),) + roi])
                aff_digest = hashlib.sha256(memoryview(raw_aff).cast("B")).hexdigest()
                probabilities = normalize_affinities(raw_aff)
                del raw_aff
                skeleton = None
                if archive is not None:
                    vox = archive[f"{target}_v"] * 1000.0 / spacing - 0.5
                    if not np.allclose(vox, np.rint(vox), atol=0.001, rtol=0):
                        raise ValueError(
                            f"Skeleton for {target} differs from the native voxel grid"
                        )
                    skeleton = (np.rint(vox).astype(np.int64) - lo, archive[f"{target}_e"])
                pieces, fragments, rec = split_target(
                    mask,
                    probabilities,
                    config,
                    parent_id=target,
                    origin_zyx=lo,
                    **({"skeleton": skeleton} if archive is not None else {}),
                    exterior_labels=(local != 0) & ~mask,
                    volume_boundary_faces=tuple(
                        bool(face)
                        for axis in range(3)
                        for face in (lo[axis] == 0, hi[axis] == source.shape[axis])
                    ),
                )
                del probabilities
                protected = []
                for constraint in config.constraints:
                    if _id(constraint.parent) == target:
                        protected.extend(
                            int(pieces[tuple(np.asarray(point) - lo)])
                            for point in constraint.points_zyx
                        )
                lut, maximum, emission = plan_emission(
                    pieces,
                    parent_id=target,
                    maximum_id=maximum,
                    min_resolved_voxels=config.min_resolved_voxels,
                    protected_pieces=protected,
                )
                replacement = corrected[roi]
                replacement[mask] = lut[pieces[mask]]
                corrected[roi] = replacement
                uncertain_lut = np.zeros(len(lut), dtype=np.uint8)
                uncertain_lut[emission["unresolved_piece_ids"]] = 1
                uncertain = unresolved[roi]
                uncertain[mask] = uncertain_lut[pieces[mask]]
                unresolved[roi] = uncertain
                rec.update(
                    bbox_zyx=[[int(a), int(b)] for a, b in zip(lo, hi)],
                    affinity_roi_sha256=aff_digest,
                    children=emission["children"],
                    emission=emission,
                    largest_child_share=emission["largest_resolved_share"],
                    target_volume_um3=float(mask.sum() * np.prod(spacing) / 1e9),
                )
                report["targets"].append(rec)
                if config.save_intermediates or emission["unresolved_piece_count"]:
                    with h5py.File(destination / f"parent_{target}.h5", "w") as artifact:
                        artifact.attrs["origin_zyx"] = lo
                        artifact.attrs["parent_id"] = str(target)
                        artifact.attrs["voxel_nm_zyx"] = config.voxel_nm_zyx
                        if config.save_intermediates:
                            artifact.create_dataset("fragments", data=fragments, compression="gzip")
                        artifact.create_dataset("pieces", data=pieces, compression="gzip")
                        artifact.create_dataset("piece_to_global", data=lut)
                        artifact.create_dataset("unresolved_pieces", data=uncertain_lut)
                del pieces, fragments, local, mask, replacement, uncertain
            # Verify the persisted file, including overlapping target bboxes.
            verified_resolved = {}
            verified_unresolved = {rec["parent_id"]: 0 for rec in report["targets"]}
            for start in range(0, source.shape[0], config.io_block_depth):
                original = source[start : start + config.io_block_depth]
                changed = corrected[start : start + config.io_block_depth]
                uncertain = unresolved[start : start + config.io_block_depth] > 0
                selected = np.isin(original, np.asarray(targets, dtype=np.uint64))
                if not np.array_equal(original[~selected], changed[~selected]):
                    raise RuntimeError("Internal error: a non-target voxel changed")
                if np.any(uncertain & ~selected):
                    raise RuntimeError("Internal error: unresolved mask extends outside targets")
                if not np.array_equal(original[uncertain], changed[uncertain]):
                    raise RuntimeError("Internal error: unresolved voxels lost original parent")
                object_ids = changed.copy()
                object_ids[uncertain] = 0
                assigned[start : start + config.io_block_depth] = object_ids
                if not np.array_equal(assigned[start : start + config.io_block_depth], object_ids):
                    raise RuntimeError("Persisted object-assignment verification failed")
                for rec in report["targets"]:
                    parent_mask = original == int(rec["parent_id"])
                    verified_unresolved[rec["parent_id"]] += int(
                        np.count_nonzero(parent_mask & uncertain)
                    )
                    ids, counts = np.unique(
                        object_ids[parent_mask & ~uncertain], return_counts=True
                    )
                    for label, count in zip(ids, counts):
                        key = str(int(label))
                        verified_resolved[key] = verified_resolved.get(key, 0) + int(count)
                    child_ids = np.asarray([int(c["id"]) for c in rec["children"]], dtype=np.uint64)
                    if not np.array_equal(parent_mask, np.isin(changed, child_ids)):
                        raise RuntimeError("Internal error: a child's support crossed parents")
            for rec in report["targets"]:
                if verified_unresolved[rec["parent_id"]] != rec["emission"]["unresolved_voxels"]:
                    raise RuntimeError("Persisted unresolved voxel count disagrees with report")
                for child in rec["children"]:
                    if verified_resolved.get(child["id"], 0) != child["resolved_voxels"]:
                        raise RuntimeError("Persisted resolved voxel count disagrees with report")
            verified_constraints = []
            for constraint in config.constraints:
                values = [int(corrected[tuple(point)]) for point in constraint.points_zyx]
                if any(unresolved[tuple(point)] for point in constraint.points_zyx):
                    raise RuntimeError("Explicit constraint endpoint was marked unresolved")
                same = values[0] == values[1]
                if not all(values) or same != (constraint.relation == "must_link"):
                    raise RuntimeError("A point constraint failed in the persisted segmentation")
                verified_constraints.append(
                    {**asdict(constraint), "child_ids": [str(v) for v in values], "verified": True}
                )
            report["persisted_point_constraints"] = verified_constraints
        after = seg_path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("Source segmentation changed during processing")
    for target, minimum in config.control_min_largest_share.items():
        record = next(r for r in report["targets"] if r["parent_id"] == str(_id(target)))
        share = record["largest_child_share"]
        report["controls"].append(
            {
                "parent_id": str(_id(target)),
                "largest_child_share": share,
                "minimum": minimum,
                "numerator": "largest resolved child voxels (unresolved excluded)",
                "denominator": "all original parent voxels",
                "passed": share >= minimum,
            }
        )
    report["control_checks_passed"] = (
        all(item["passed"] for item in report["controls"]) if report["controls"] else None
    )
    report["voxel_preservation_verified"] = True
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    report = run(load_config(args.config))
    print(
        json.dumps(
            {
                "output_dir": report["config"]["output_dir"],
                "targets": [
                    {
                        "parent_id": r["parent_id"],
                        "pieces": r["pieces"],
                        "largest_child_share": r["largest_child_share"],
                    }
                    for r in report["targets"]
                ],
                "control_checks_passed": report["control_checks_passed"],
            },
            indent=2,
        )
    )
    # Preserve failed-control artifacts for diagnosis, but fail the scheduled check.
    return 2 if report["control_checks_passed"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
