"""JSON-only diagnostics for targeted false-merge split reports.

This module explains recorded algorithmic partitions and contact support. It
does not identify anatomical parts, infer correct cuts, or read volume data.
The emitted IDs in a v2 report may include a shared unresolved placeholder;
sharing that ID is not evidence that proposal pieces were biologically merged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["trace_pair", "audit_report"]

_SCHEMAS = {"targeted-false-merge-split/1", "targeted-false-merge-split/2"}


def _integer(value: Any, name: str, lower: int = 0, upper: int | None = None) -> int:
    if type(value) is not int or value < lower or (upper is not None and value > upper):
        raise ValueError(f"{name} must be an integer in the declared range")
    return value


def _global_id(value: Any) -> str:
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    return str(_integer(value, "global segment ID", 1, 2**64 - 1))


def _number(value: Any, name: str, *, positive: bool = False, probability: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if (positive and result <= 0) or (probability and not 0 <= result <= 1):
        raise ValueError(f"{name} is outside its valid range")
    return result


def _mapping(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _list(value: Any, name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON list")
    return value


def _pair(value: Any, maximum: int, name: str) -> tuple[int, int]:
    values = _list(value, name)
    if len(values) != 2:
        raise ValueError(f"{name} requires exactly two IDs")
    return _integer(values[0], name, 1, maximum), _integer(values[1], name, 1, maximum)


def _lut(value: Any, name: str) -> list[int]:
    values = [_integer(v, name) for v in _list(value, name)]
    if len(values) < 2 or values[0] != 0 or any(v == 0 for v in values[1:]):
        raise ValueError(f"{name} must preserve zero and map positive IDs to positive IDs")
    present = set(values[1:])
    if present != set(range(1, len(present) + 1)):
        raise ValueError(f"{name} output IDs must be compact")
    return values


@dataclass(frozen=True)
class _Target:
    raw: dict
    parent_id: str
    pre: list[int]
    final: list[int]
    edges: list[dict] | None

    @property
    def n_fragments(self) -> int:
        return len(self.pre) - 1

    @property
    def n_pieces(self) -> int:
        return max(self.final)

    def piece(self, fragment: int) -> int:
        return self.final[self.pre[fragment]]


def _target(value: Any) -> _Target:
    raw = _mapping(value, "target report")
    parent = _global_id(raw.get("parent_id"))
    pre = _lut(raw.get("fragment_to_precluster"), "fragment_to_precluster")
    final = _lut(raw.get("precluster_to_piece"), "precluster_to_piece")
    if len(final) != max(pre) + 1:
        raise ValueError("precluster_to_piece length does not match the precluster count")
    for name, expected in (("premerge_clusters", max(pre)), ("pieces", max(final))):
        if name in raw and _integer(raw[name], name, 1) != expected:
            raise ValueError(f"{name} disagrees with the recorded mappings")
    if "fragment_stats" in raw:
        count = _mapping(raw["fragment_stats"], "fragment_stats").get("fragments")
        if _integer(count, "fragment_stats.fragments", 1) != len(pre) - 1:
            raise ValueError("fragment_stats.fragments disagrees with the recorded mappings")
    edges: list[dict[str, Any]] | None = None
    if "initial_contacts" in raw:
        edges, seen = [], set()
        for entry in _list(raw["initial_contacts"], "initial_contacts"):
            entry = _mapping(entry, "initial contact")
            a, b = sorted(_pair(entry.get("fragments"), len(pre) - 1, "contact fragments"))
            if a == b or (a, b) in seen:
                raise ValueError("initial contacts must have unique, distinct fragment pairs")
            seen.add((a, b))
            edges.append(
                {
                    "fragments": [a, b],
                    "mean_affinity": _number(
                        entry.get("mean_affinity"), "mean_affinity", probability=True
                    ),
                    "area_nm2": _number(entry.get("area_nm2"), "area_nm2", positive=True),
                }
            )
        edges.sort(key=lambda entry: entry["fragments"])
        if "initial_contact_edges" in raw:
            if _integer(raw["initial_contact_edges"], "initial_contact_edges") != len(edges):
                raise ValueError("initial_contact_edges does not match initial_contacts")
    return _Target(raw, parent, pre, final, edges)


def _piece_records(target: _Target) -> dict[int, dict] | None:
    """Normalize proposal sizes; never group v2 pieces by emitted global ID."""
    emission = target.raw.get("emission")
    if emission is not None:
        entries = _list(_mapping(emission, "emission").get("piece_counts"), "piece_counts")
    elif "children" in target.raw:
        entries = _list(target.raw["children"], "children")
    else:
        return None
    records: dict[int, dict[str, Any]] = {}
    for entry in entries:
        entry = _mapping(entry, "proposal piece")
        piece = _integer(entry.get("local_piece"), "local_piece", 1, target.n_pieces)
        if piece in records:
            raise ValueError("duplicate proposal local_piece")
        status = entry.get("status") if emission is not None else "legacy_emitted"
        if not isinstance(status, str) or not status:
            raise ValueError("proposal emission status must be a nonempty string")
        global_id = entry.get("global_id") if emission is not None else entry.get("id")
        records[piece] = {
            "local_piece": piece,
            "voxels": _integer(entry.get("voxels"), "piece voxels", 1),
            "emission_status": status,
            "global_id": None if global_id is None else _global_id(global_id),
        }
    if set(records) != set(range(1, target.n_pieces + 1)):
        raise ValueError("piece records must cover every proposal piece exactly once")
    total = sum(record["voxels"] for record in records.values())
    if "target_voxels" in target.raw:
        if _integer(target.raw["target_voxels"], "target_voxels", 1) != total:
            raise ValueError("piece voxel counts disagree with target_voxels")
    return records


def _contributions(target: _Target, left: set[int], right: set[int]) -> dict:
    if target.edges is None:
        return {"status": "unavailable", "reason": "initial_contacts_not_recorded"}
    edges = [
        dict(edge)
        for edge in target.edges
        if (edge["fragments"][0] in left and edge["fragments"][1] in right)
        or (edge["fragments"][1] in left and edge["fragments"][0] in right)
    ]
    area = math.fsum(edge["area_nm2"] for edge in edges)
    total = math.fsum(edge["area_nm2"] * edge["mean_affinity"] for edge in edges)
    for edge in edges:
        edge["area_fraction"] = edge["area_nm2"] / area
    return {
        "status": "available",
        "initial_edges": sorted(edges, key=lambda edge: (-edge["area_nm2"], edge["fragments"])),
        "edge_count": len(edges),
        "area_nm2": area,
        "mean_affinity": total / area if area else None,
    }


def _replay(
    target: _Target,
    name: str,
    initial_members: dict[int, set[int]],
    expected: list[int],
    selected: tuple[int, int],
) -> tuple[dict | None, str | None]:
    """Replay chronology, checking the final partition up to compact relabeling."""
    stage = _mapping(target.raw.get(name), name)
    if "must_link_merges" not in stage or "affinity_merges" not in stage:
        return None, f"{name}_merge_chronology_not_recorded"
    n = len(expected) - 1
    if "n_fragments" in stage and _integer(stage["n_fragments"], "stage n_fragments") != n:
        raise ValueError(f"{name} node count disagrees with mappings")
    parent = list(range(n + 1))
    members = {node: set(ids) for node, ids in initial_members.items()}

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    first_event = None
    for kind in ("must_link_merges", "affinity_merges"):
        for index, entry in enumerate(_list(stage[kind], kind)):
            if kind == "must_link_merges":
                a, b = _pair(entry, n, "must-link event")
                event: dict[str, Any] = {"roots": [a, b]}
            else:
                entry = _mapping(entry, "affinity event")
                a, b = _pair(entry.get("roots"), n, "affinity event roots")
                event = {
                    "roots": [a, b],
                    "mean_affinity": _number(
                        entry.get("mean_affinity"), "event mean", probability=True
                    ),
                    "area_nm2": _number(entry.get("area_nm2"), "event area", positive=True),
                }
            if a >= b or root(a) != a or root(b) != b:
                raise ValueError(f"{name} event {index} does not join two active ordered roots")
            connects = root(selected[0]) != root(selected[1]) and {
                root(selected[0]),
                root(selected[1]),
            } == {a, b}
            if connects and first_event is None:
                contribution = _contributions(target, members[a], members[b])
                first_event = {
                    "stage": name,
                    "event_list": kind,
                    "event_index": index,
                    "recorded_event": event,
                    "left_initial_fragments": sorted(members[a]),
                    "right_initial_fragments": sorted(members[b]),
                    "contributing_contacts": contribution,
                }
                if kind == "affinity_merges" and contribution["status"] == "available":
                    matches = (
                        contribution["mean_affinity"] is not None
                        and math.isclose(
                            contribution["mean_affinity"],
                            event["mean_affinity"],
                            rel_tol=1e-6,
                            abs_tol=1e-8,
                        )
                        and math.isclose(contribution["area_nm2"], event["area_nm2"], rel_tol=1e-6)
                    )
                    if not matches:
                        raise ValueError("connecting event weights disagree with initial contacts")
                    first_event["recorded_weights_reconstructed"] = True
                if kind == "must_link_merges":
                    # Root pairs record an applied union, not the anatomical or
                    # geometric reason for a constraint. Do not invent one.
                    first_event["constraint_origin"] = "not_inferred_from_union_roots"
                    first_event["affinity_caused_merge"] = False
            parent[b] = a
            members[a].update(members.pop(b))

    by_root: dict[int, int] = {}
    by_piece: dict[int, int] = {}
    for node in range(1, n + 1):
        representative, piece = root(node), expected[node]
        if by_root.setdefault(representative, piece) != piece:
            raise ValueError(f"{name} history merges nodes separated by its recorded mapping")
        if by_piece.setdefault(piece, representative) != representative:
            raise ValueError(f"{name} history omits a union required by its recorded mapping")
    return first_event, None


def trace_pair(target_report: dict, a: int, b: int) -> dict:
    """Trace two INITIAL fragment IDs to their first connecting recorded union.

    The result distinguishes same-initial-fragment, separate proposal pieces,
    affinity unions, and must-link unions. Missing chronology is explicitly
    ambiguous. Must-link contact means, if present, are support diagnostics,
    never an assertion that affinity or a verified anatomical rule caused it.
    """
    target = _target(target_report)
    a = _integer(a, "initial fragment ID", 1, target.n_fragments)
    b = _integer(b, "initial fragment ID", 1, target.n_fragments)
    pieces = [target.piece(a), target.piece(b)]
    records = _piece_records(target)
    result: dict[str, Any] = {
        "parent_id": target.parent_id,
        "initial_fragments": [a, b],
        "preclusters": [target.pre[a], target.pre[b]],
        "proposal_pieces": pieces,
        "emitted_global_ids": [records[p]["global_id"] for p in pieces] if records else None,
        "anatomical_interpretation": "not_inferred",
        "first_connection": None,
    }
    if a == b:
        result["status"] = "same_initial_fragment"
        return result
    pre_event, unavailable = _replay(
        target, "premerge", {i: {i} for i in range(1, target.n_fragments + 1)}, target.pre, (a, b)
    )
    if unavailable:
        result.update(status="ambiguous_missing_chronology", reason=unavailable)
        return result
    members: dict[int, set[int]] = defaultdict(set)
    for fragment in range(1, target.n_fragments + 1):
        members[target.pre[fragment]].add(fragment)
    final_event, unavailable = _replay(
        target, "final_merge", dict(members), target.final, (target.pre[a], target.pre[b])
    )
    if unavailable:
        result.update(status="ambiguous_missing_chronology", reason=unavailable)
        return result
    if pieces[0] != pieces[1]:
        result["status"] = "separate_proposal_pieces"
        result["note"] = "A shared emitted placeholder ID does not merge proposal pieces."
        return result
    event = pre_event if target.pre[a] == target.pre[b] else final_event
    if event is None:
        raise ValueError("mappings join distinct fragments but no connecting event was found")
    result["first_connection"] = event
    result["status"] = (
        "merged_by_must_link" if event["event_list"] == "must_link_merges" else "merged_by_affinity"
    )
    return result


def _summarize_target(target: _Target, small_voxels: int) -> dict:
    records = _piece_records(target)
    if records is None:
        raise ValueError("small-piece audit requires children or emission.piece_counts")
    small = {piece: rec for piece, rec in records.items() if rec["voxels"] < small_voxels}
    result: dict[str, Any] = {
        "parent_id": target.parent_id,
        "proposal_piece_count": target.n_pieces,
        "small_voxels_exclusive": small_voxels,
        "small_piece_count": len(small),
        "small_piece_voxels": sum(rec["voxels"] for rec in small.values()),
        "small_emission_status_counts": dict(
            Counter(rec["emission_status"] for rec in small.values())
        ),
        "contact_support_available": target.edges is not None,
        "global_ids_do_not_define_proposal_partition": True,
        "small_pieces": [],
    }
    if target.edges is None:
        result["reason"] = "initial_contacts_not_recorded"
        result["small_pieces"] = [dict(rec, contact_status="unavailable") for rec in small.values()]
        return result
    internal: Counter = Counter()
    external: Counter = Counter()
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for edge in target.edges:
        a, b = sorted(target.piece(fragment) for fragment in edge["fragments"])
        if a == b:
            internal[a] += 1
        else:
            external[a] += 1
            external[b] += 1
            grouped[(a, b)].append(edge)
    final_stage = _mapping(target.raw.get("final_merge"), "final_merge")
    threshold = final_stage.get("threshold")
    if threshold is not None:
        threshold = _number(threshold, "final threshold", probability=True)
    forbidden = set()
    for pair in _list(final_stage.get("cannot_link", []), "cannot_link"):
        a, b = _pair(pair, len(target.final) - 1, "final cannot-link")
        forbidden.add(tuple(sorted((target.final[a], target.final[b]))))
    neighbours: dict[int, list[dict]] = defaultdict(list)
    for (a, b), entries in sorted(grouped.items()):
        area = math.fsum(edge["area_nm2"] for edge in entries)
        mean = math.fsum(edge["area_nm2"] * edge["mean_affinity"] for edge in entries) / area
        support = {
            "mean_affinity": mean,
            "area_nm2": area,
            "initial_edges": len(entries),
            "explicit_cannot_link": (a, b) in forbidden,
            "at_or_above_final_threshold": mean >= threshold if threshold is not None else None,
        }
        neighbours[a].append(dict(support, neighbour_local_piece=b))
        neighbours[b].append(dict(support, neighbour_local_piece=a))
    categories: Counter = Counter()
    rows = []
    for piece, rec in sorted(small.items()):
        adjacent = sorted(
            neighbours[piece],
            key=lambda entry: (-entry["mean_affinity"], entry["neighbour_local_piece"]),
        )
        status = (
            "has_external_contacts"
            if adjacent
            else "internal_contacts_only"
            if internal[piece]
            else "no_initial_contact_edges"
        )
        categories[status] += 1
        rows.append(
            dict(
                rec,
                contact_status=status,
                internal_initial_edges=internal[piece],
                external_initial_edges=external[piece],
                external_neighbour_count=len(adjacent),
                best_external_contact=adjacent[0] if adjacent else None,
            )
        )
    result.update(
        small_pieces=rows, small_contact_status_counts=dict(categories), final_threshold=threshold
    )
    return result


def audit_report(report: dict, small_voxels: int = 1000) -> dict:
    """Summarize proposal sizes and final external contact means for schema 1/2.

    Small means strictly fewer than ``small_voxels`` voxels. An absent contact
    list means unavailable evidence, never a claim that pieces are isolated.
    Emission statuses are copied as declared; they do not establish correctness.
    """
    report = _mapping(report, "report")
    if report.get("schema") not in _SCHEMAS:
        raise ValueError("unsupported targeted split report schema")
    small_voxels = _integer(small_voxels, "small_voxels", 1)
    targets = [_target(entry) for entry in _list(report.get("targets"), "targets")]
    if not targets or len({target.parent_id for target in targets}) != len(targets):
        raise ValueError("report targets must be nonempty with unique parent IDs")
    return {
        "source_schema": report["schema"],
        "anatomical_interpretation": "not_inferred",
        "targets": [_summarize_target(target, small_voxels) for target in targets],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--fragments", nargs=2, type=int, metavar=("A", "B"))
    parser.add_argument("--small-voxels", type=int, default=1000)
    parser.add_argument("--output", type=Path, help="Write JSON exclusively; never overwrite")
    args = parser.parse_args(argv)
    path = args.report.expanduser().resolve()
    data = path.read_bytes()
    report = json.loads(data)
    parent = _global_id(args.parent)
    summary = audit_report(report, args.small_voxels)
    selected = next((entry for entry in summary["targets"] if entry["parent_id"] == parent), None)
    if selected is None:
        raise ValueError(f"Parent {parent} not found in report")
    result = {
        "source_report": {
            "path": str(path),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        },
        "artifact_directory": str(path.parent),
        "recorded_code": report.get("code"),
        "recorded_sources": report.get("sources"),
        "source_schema": report["schema"],
        "audit": selected,
        "trace": None,
    }
    if args.fragments:
        target = next(
            entry for entry in report["targets"] if _global_id(entry["parent_id"]) == parent
        )
        result["trace"] = trace_pair(target, *args.fragments)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.expanduser().open("x", encoding="utf-8") as stream:
            stream.write(text)
        print(
            json.dumps(
                {
                    "output": str(args.output.expanduser().resolve()),
                    "parent_id": parent,
                    "source_report_sha256": result["source_report"]["sha256"],
                    "trace_status": None if result["trace"] is None else result["trace"]["status"],
                }
            )
        )
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
