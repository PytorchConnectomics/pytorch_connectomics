"""Audit independent, hand-written histories without volume files or a decoder run."""

import copy
import hashlib
import json

import pytest

from connectomics.error_correction.split_audit import audit_report, main, trace_pair

PARENT = str(2**63 + 9)


def fixture():
    # Premerge joins 1-2. The next aggregate contact is (.4*1 + .9*3)/4=.775.
    # Final merge joins preclusters 1-2, leaving original fragment 4 separate.
    return {
        "parent_id": PARENT,
        "target_voxels": 2003,
        "fragment_stats": {"fragments": 4},
        "premerge_clusters": 3,
        "pieces": 2,
        "fragment_to_precluster": [0, 1, 1, 2, 3],
        "precluster_to_piece": [0, 1, 1, 2],
        "initial_contact_edges": 4,
        "initial_contacts": [
            {"fragments": [1, 2], "mean_affinity": 0.95, "area_nm2": 2},
            {"fragments": [1, 3], "mean_affinity": 0.4, "area_nm2": 1},
            {"fragments": [2, 3], "mean_affinity": 0.9, "area_nm2": 3},
            {"fragments": [3, 4], "mean_affinity": 0.2, "area_nm2": 1},
        ],
        "premerge": {
            "n_fragments": 4,
            "threshold": 0.9,
            "must_link_merges": [],
            "affinity_merges": [{"roots": [1, 2], "mean_affinity": 0.95, "area_nm2": 2}],
        },
        "final_merge": {
            "n_fragments": 3,
            "threshold": 0.7,
            "must_link_merges": [],
            "affinity_merges": [{"roots": [1, 2], "mean_affinity": 0.775, "area_nm2": 4}],
            "cannot_link": [],
        },
        "children": [
            {"id": PARENT, "local_piece": 1, "voxels": 2000},
            {"id": str(int(PARENT) + 1), "local_piece": 2, "voxels": 3},
        ],
    }


def report(target=None, version=1):
    return {
        "schema": f"targeted-false-merge-split/{version}",
        "targets": [fixture() if target is None else target],
        "code": {"commit": "recorded-version", "dirty": False},
        "sources": {"segmentation_content_sha256": "recorded-source-digest"},
    }


def test_trace_final_dynamic_aggregate_and_original_contact_contributions():
    target = fixture()
    before = copy.deepcopy(target)
    result = trace_pair(target, 1, 3)
    assert result["status"] == "merged_by_affinity"
    assert result["anatomical_interpretation"] == "not_inferred"
    event = result["first_connection"]
    assert event["stage"] == "final_merge" and event["event_index"] == 0
    assert event["left_initial_fragments"] == [1, 2]
    assert event["right_initial_fragments"] == [3]
    assert event["recorded_weights_reconstructed"]
    contribution = event["contributing_contacts"]
    assert contribution["mean_affinity"] == pytest.approx(0.775)
    assert contribution["area_nm2"] == 4
    assert [edge["fragments"] for edge in contribution["initial_edges"]] == [[2, 3], [1, 3]]
    assert [edge["area_fraction"] for edge in contribution["initial_edges"]] == [0.75, 0.25]
    assert target == before


def test_trace_premerge_and_same_initial_fragment():
    result = trace_pair(fixture(), 1, 2)
    assert result["first_connection"]["stage"] == "premerge"
    assert result["first_connection"]["recorded_event"]["mean_affinity"] == 0.95
    same = trace_pair(fixture(), 3, 3)
    assert same["status"] == "same_initial_fragment"
    assert same["first_connection"] is None


def test_trace_separate_proposals_has_no_connecting_event():
    result = trace_pair(fixture(), 1, 4)
    assert result["status"] == "separate_proposal_pieces"
    assert result["proposal_pieces"] == [1, 2]
    assert result["emitted_global_ids"] == [PARENT, str(int(PARENT) + 1)]
    assert result["first_connection"] is None


@pytest.mark.parametrize("stage", ["premerge", "final_merge"])
def test_must_link_history_is_not_misrepresented_as_affinity_or_anatomy(stage):
    target = fixture()
    target[stage]["must_link_merges"] = [[1, 2]]
    target[stage]["affinity_merges"] = []
    result = trace_pair(target, 1, 2 if stage == "premerge" else 3)
    assert result["status"] == "merged_by_must_link"
    event = result["first_connection"]
    assert event["stage"] == stage
    assert not event["affinity_caused_merge"]
    assert event["constraint_origin"] == "not_inferred_from_union_roots"
    assert "mean_affinity" not in event["recorded_event"]
    assert "recorded_weights_reconstructed" not in event


def test_disconnected_must_link_does_not_invent_contact_support():
    target = fixture()
    target["initial_contacts"] = [target["initial_contacts"][0], target["initial_contacts"][3]]
    target["initial_contact_edges"] = 2
    target["final_merge"]["must_link_merges"] = [[1, 2]]
    target["final_merge"]["affinity_merges"] = []
    event = trace_pair(target, 1, 3)["first_connection"]
    assert event["contributing_contacts"]["edge_count"] == 0
    assert event["contributing_contacts"]["mean_affinity"] is None


def test_missing_enclosure_union_chronology_is_explicitly_ambiguous():
    target = fixture()
    del target["final_merge"]["must_link_merges"]
    target["enclosure"] = [{"candidate_id": 2, "host_id": 1, "accepted": True}]
    result = trace_pair(target, 1, 3)
    assert result["status"] == "ambiguous_missing_chronology"
    assert result["first_connection"] is None


def test_absent_contact_evidence_is_unavailable_not_zero_support():
    target = fixture()
    del target["initial_contacts"]
    trace = trace_pair(target, 1, 3)
    assert trace["first_connection"]["contributing_contacts"]["status"] == "unavailable"
    summary = audit_report(report(target))["targets"][0]
    assert not summary["contact_support_available"]
    assert summary["small_pieces"][0]["contact_status"] == "unavailable"


def test_small_piece_audit_reconstructs_final_contact_means():
    summary = audit_report(report())["targets"][0]
    assert summary["small_piece_count"] == 1
    assert summary["small_piece_voxels"] == 3
    assert summary["small_emission_status_counts"] == {"legacy_emitted": 1}
    row = summary["small_pieces"][0]
    assert row["contact_status"] == "has_external_contacts"
    assert row["external_initial_edges"] == row["external_neighbour_count"] == 1
    assert row["best_external_contact"] == {
        "mean_affinity": 0.2,
        "area_nm2": 1.0,
        "initial_edges": 1,
        "explicit_cannot_link": False,
        "at_or_above_final_threshold": False,
        "neighbour_local_piece": 1,
    }
    assert audit_report(report(), small_voxels=3)["targets"][0]["small_piece_count"] == 0


def test_isolates_and_internal_only_components_are_distinguished():
    target = fixture()
    target["initial_contacts"] = target["initial_contacts"][:1]
    target["initial_contact_edges"] = 1
    target["precluster_to_piece"] = [0, 1, 2, 3]
    target["pieces"] = 3
    target["final_merge"]["affinity_merges"] = []
    target["target_voxels"] = 14
    target["children"] = [
        {"id": str(int(PARENT) + p), "local_piece": p, "voxels": n}
        for p, n in [(1, 10), (2, 3), (3, 1)]
    ]
    summary = audit_report(report(target))["targets"][0]
    assert summary["small_contact_status_counts"] == {
        "internal_contacts_only": 1,
        "no_initial_contact_edges": 2,
    }


def test_high_mean_external_contact_reports_explicit_cannot_link():
    target = fixture()
    target["precluster_to_piece"] = [0, 1, 2, 3]
    target["pieces"] = 3
    target["final_merge"]["affinity_merges"] = []
    target["final_merge"]["cannot_link"] = [[1, 2]]
    target["children"] = [
        {"id": str(int(PARENT) + p), "local_piece": p, "voxels": n}
        for p, n in [(1, 1000), (2, 1000), (3, 3)]
    ]
    rows = audit_report(report(target), small_voxels=1001)["targets"][0]["small_pieces"]
    best = rows[0]["best_external_contact"]
    assert best["mean_affinity"] == pytest.approx(0.775)
    assert best["explicit_cannot_link"] and best["at_or_above_final_threshold"]


def test_v2_shared_unresolved_global_id_does_not_merge_proposal_pieces():
    target = fixture()
    target["emission"] = {
        "piece_counts": [
            {"local_piece": 1, "voxels": 2000, "status": "resolved", "global_id": PARENT},
            {"local_piece": 2, "voxels": 3, "status": "unresolved", "global_id": PARENT},
        ]
    }
    target["children"] = [{"id": PARENT, "local_pieces": [1, 2], "voxels": 2003}]
    trace = trace_pair(target, 1, 4)
    assert trace["status"] == "separate_proposal_pieces"
    assert trace["emitted_global_ids"] == [PARENT, PARENT]
    summary = audit_report(report(target, version=2))["targets"][0]
    assert summary["small_piece_count"] == 1
    assert summary["small_pieces"][0]["emission_status"] == "unresolved"
    assert summary["small_pieces"][0]["contact_status"] == "has_external_contacts"


@pytest.mark.parametrize("bad", [0, -1, 5, True, 1.5, "1"])
def test_invalid_initial_fragment_ids_are_rejected(bad):
    with pytest.raises(ValueError, match="initial fragment ID"):
        trace_pair(fixture(), bad, 1)


@pytest.mark.parametrize("field", ["mean_affinity", "area_nm2"])
def test_connecting_event_weight_mismatch_is_rejected(field):
    target = fixture()
    target["final_merge"]["affinity_merges"][0][field] = 0.5
    with pytest.raises(ValueError, match="weights disagree"):
        trace_pair(target, 1, 3)


def test_invalid_history_and_inconsistent_mappings_are_rejected():
    target = fixture()
    target["fragment_to_precluster"] = [0, 1, 2, 2, 3]
    with pytest.raises(ValueError, match="history"):
        trace_pair(target, 1, 3)
    target = fixture()
    target["premerge"]["affinity_merges"].append(
        {"roots": [1, 2], "mean_affinity": 0.95, "area_nm2": 2}
    )
    with pytest.raises(ValueError, match="active ordered roots"):
        trace_pair(target, 1, 4)


def test_invalid_report_schema_contacts_sizes_and_ids_are_rejected():
    data = report()
    data["schema"] = "targeted-false-merge-split/99"
    with pytest.raises(ValueError, match="schema"):
        audit_report(data)
    target = fixture()
    target["initial_contacts"][0]["mean_affinity"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        audit_report(report(target))
    target = fixture()
    target["children"][0]["voxels"] = 1999
    with pytest.raises(ValueError, match="voxel counts"):
        audit_report(report(target))
    target = fixture()
    target["parent_id"] = str(2**64)
    with pytest.raises(ValueError, match="global segment ID"):
        audit_report(report(target))
    with pytest.raises(ValueError, match="small_voxels"):
        audit_report(report(), small_voxels=0)


def test_cli_pins_source_report_and_never_overwrites(tmp_path, capsys):
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report()))
    output = tmp_path / "audit.json"
    args = ["--report", str(source), "--parent", PARENT, "--fragments", "1", "3"]
    assert main(args + ["--output", str(output)]) == 0
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads(output.read_text())
    assert printed == {
        "output": str(output),
        "parent_id": PARENT,
        "source_report_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "trace_status": saved["trace"]["status"],
    }
    assert saved["source_report"]["sha256"] == printed["source_report_sha256"]
    assert saved["artifact_directory"] == str(tmp_path)
    assert saved["trace"]["first_connection"]["stage"] == "final_merge"
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == saved
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        main(args + ["--output", str(output)])
    assert output.read_bytes() == before
    with pytest.raises(ValueError, match="not found"):
        main(["--report", str(source), "--parent", "2"])
