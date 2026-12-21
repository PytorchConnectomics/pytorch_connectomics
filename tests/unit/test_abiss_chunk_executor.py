"""Tests for the runtime-owned ABISS chunk executor."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import yaml

from connectomics.runtime import abiss_chunk


def test_abiss_build_identity_detects_changed_binaries_and_worker_scripts(tmp_path, monkeypatch):
    home = tmp_path / "installation"
    binary = home / "build/ws"
    binary.parent.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="missing build/ws"):
        abiss_chunk._abiss_build_identity(home)
    binary.write_bytes(b"first binary")
    initial = abiss_chunk._abiss_build_identity(home)
    assert initial.startswith("ws-sha256:")
    binary.write_bytes(b"replacement")
    assert initial != abiss_chunk._abiss_build_identity(home)

    (home / ".git").mkdir()
    binary.chmod(0o755)
    monkeypatch.setattr(abiss_chunk.subprocess, "check_output", lambda *a, **kw: "fixture\n")
    tracked = abiss_chunk._abiss_build_identity(home)
    assert tracked.startswith("git:fixture:runtime-sha256:")
    worker = home / "scripts/worker.sh"
    worker.parent.mkdir()
    worker.write_text("echo hello")
    assert tracked != abiss_chunk._abiss_build_identity(home)


def _prepared(
    tmp_path: Path,
    *,
    stages: tuple[str, ...] = ("watershed", "remap_watershed"),
) -> abiss_chunk.PreparedConfig:
    return abiss_chunk.PreparedConfig(
        workdir=tmp_path / "run" / "work",
        secrets_dir=tmp_path / "run" / "secrets",
        param_path=tmp_path / "run" / "secrets" / "param",
        abiss_home=tmp_path / "lib" / "abiss",
        param_payload={
            "NAME": "fixture",
            "AFF_PATH": "file:///input/affinity",
            "SEG_PATH": "file:///output/segmentation",
            "BBOX": [0, 0, 0, 1024, 1024, 512],
            "CHUNK_SIZE": [512, 512, 256],
            "AGG_THRESHOLD": "0.3",
            "UPLOAD_CMD": "fixture-upload",
            "DOWNLOAD_CMD": "fixture-download",
        },
        root_tag="1_0_0_0",
        top_mip=1,
        stage_overlap="0",
        stage_meta="",
        stages=stages,
    )


def test_execute_false_returns_plan_without_writes_or_result_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prepared = _prepared(tmp_path)

    def unexpected(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("dry resolution performed I/O")

    monkeypatch.setattr(abiss_chunk, "_write_param", unexpected)
    monkeypatch.setattr(abiss_chunk, "_execute_stage", unexpected)
    monkeypatch.setattr(abiss_chunk, "_discover_segmentation", unexpected)

    result = abiss_chunk.run_abiss_chunk(prepared)

    assert result.executed is False
    assert result.segmentation is None
    assert result.seg_cloudpath == "file:///output/segmentation"
    assert [plan.stage for plan in result.stage_plans] == [
        "watershed",
        "remap_watershed",
    ]
    assert not (tmp_path / "run").exists()


def test_execute_writes_param_and_runs_stages_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prepared = _prepared(tmp_path)
    calls: list[tuple[list[str], str, dict[str, str], bool]] = []
    discovered: list[str] = []
    output_marker = object()

    def fake_run(argv: list[str], *, cwd: str, env: dict[str, str], check: bool) -> None:
        calls.append((argv, cwd, env, check))

    def fake_discover(path: str) -> object:
        discovered.append(path)
        return output_marker

    monkeypatch.setattr(abiss_chunk.subprocess, "run", fake_run)
    monkeypatch.setattr(abiss_chunk, "_discover_segmentation", fake_discover)

    result = abiss_chunk.run_abiss_chunk(prepared, execute=True)

    with prepared.param_path.open("r", encoding="utf-8") as f:
        assert json.load(f) == dict(prepared.param_payload)
    assert prepared.param_path.read_text(encoding="utf-8").endswith("\n")

    scripts_dir = prepared.abiss_home / "scripts"
    assert [call[0] for call in calls] == [
        [
            "bash",
            str(scripts_dir / "run_batch.sh"),
            "ws",
            "1",
            "1_0_0_0",
        ],
        [
            "bash",
            str(scripts_dir / "remap_batch.sh"),
            "ws",
            "1",
            "1_0_0_0",
        ],
    ]
    assert all(call[1] == str(prepared.workdir) for call in calls)
    assert all(call[3] is True for call in calls)
    assert [call[2]["STAGE"] for call in calls] == ["ws", "ws"]
    for _, _, env, _ in calls:
        assert env["WORKER_HOME"] == str(prepared.abiss_home)
        assert env["SECRETS"] == str(prepared.secrets_dir)
        assert env["AIRFLOW_TMP_DIR"] == str(prepared.workdir / ".airflow")

    assert discovered == ["file:///output/segmentation"]
    assert result.executed is True
    assert result.segmentation is output_marker


def test_default_stage_order_preserves_four_stage_pipeline(tmp_path: Path) -> None:
    prepared = _prepared(tmp_path, stages=abiss_chunk.STAGES_ALL)

    result = abiss_chunk.run_abiss_chunk(prepared)

    assert [Path(plan.argv[1]).name for plan in result.stage_plans] == [
        "run_batch.sh",
        "remap_batch.sh",
        "run_batch.sh",
        "remap_batch.sh",
    ]
    assert [plan.argv[2] for plan in result.stage_plans] == ["ws", "ws", "me", "agg"]
    assert [plan.env["STAGE"] for plan in result.stage_plans] == ["ws", "ws", "agg", "agg"]


def test_nucleus_config_inserts_competition_between_remap_and_agglomeration(
    tmp_path: Path,
) -> None:
    payload = {
        **_prepared(tmp_path).param_payload,
        "NUC_PATH": "/input/nuclei.h5::main",
        "NUC_COMPETITION_MANIFEST": str(tmp_path / "competition" / "manifest.json"),
    }
    prepared = replace(
        _prepared(tmp_path),
        param_payload=payload,
        stages=abiss_chunk.default_stages(payload),
    )

    result = abiss_chunk.run_abiss_chunk(prepared)

    assert [plan.stage for plan in result.stage_plans] == list(abiss_chunk.STAGES_WITH_NUCLEUS)
    competition = result.stage_plans[2]
    assert Path(competition.argv[1]).name == "nucleus_competition.py"
    assert competition.argv[2] == str(prepared.param_path)
    assert competition.env["STAGE"] == "nucleus_competition"
    assert competition.env["PARAM_JSON"] == str(prepared.param_path)


def test_competitive_growth_names_the_watershed_it_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """nucleus_competition.py refuses a watershed it cannot identify.

    It looks for a manifest.json under WS_PATH carrying `abiss_build_id` and
    `provenance_sha`, and the only writer used to be an external driver -- so a
    chunk config with NUC_PATH ran the watershed and then died at the new stage.
    """
    ws_dir = tmp_path / "precomputed" / "ws"
    payload = {
        **_prepared(tmp_path).param_payload,
        "WS_PATH": "file://" + str(ws_dir),
        "NUC_PATH": "/input/nuclei.h5::main",
        "NUC_COMPETITION_MANIFEST": str(tmp_path / "competition" / "manifest.json"),
    }
    prepared = replace(_prepared(tmp_path), param_payload=payload)
    prepared.param_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.param_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(abiss_chunk, "_abiss_build_identity", lambda home: "git:fixture")
    monkeypatch.setattr(abiss_chunk.subprocess, "run", lambda *a, **k: None)

    plan = abiss_chunk._stage_plan(prepared, "competitive_nucleus_growth")
    abiss_chunk._execute_stage(prepared, plan)

    manifest = json.loads((ws_dir / "manifest.json").read_text())
    assert manifest["abiss_build_id"] == "git:fixture"
    assert len(manifest["provenance_sha"]) == 64
    assert manifest["execution_bbox"] == payload["BBOX"]


def test_an_explicit_ws_manifest_is_not_overwritten(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = {
        **_prepared(tmp_path).param_payload,
        "WS_PATH": "file://" + str(tmp_path / "ws"),
        "NUC_PATH": "/input/nuclei.h5::main",
        "NUC_COMPETITION_MANIFEST": str(tmp_path / "competition" / "manifest.json"),
        "WS_MANIFEST": str(tmp_path / "elsewhere" / "manifest.json"),
    }
    prepared = replace(_prepared(tmp_path), param_payload=payload)
    monkeypatch.setattr(abiss_chunk, "_write_watershed_manifest", _unexpected_manifest_write)
    monkeypatch.setattr(abiss_chunk.subprocess, "run", lambda *a, **k: None)

    abiss_chunk._execute_stage(
        prepared, abiss_chunk._stage_plan(prepared, "competitive_nucleus_growth")
    )


def _unexpected_manifest_write(cfg: Any) -> None:
    raise AssertionError("an explicit WS_MANIFEST must win")


def test_nucleus_constraints_can_disable_competitive_growth(tmp_path: Path) -> None:
    payload = {
        **_prepared(tmp_path).param_payload,
        "NUC_PATH": "/input/nuclei.h5::main",
        "NUC_COMPETITION_MANIFEST": str(tmp_path / "competition" / "manifest.json"),
        "NUC_COMPETITION_ENABLED": False,
    }

    assert abiss_chunk.default_stages(payload) == abiss_chunk.STAGES_ALL


def test_prepare_config_derives_nucleus_manifest_and_physical_resolution(
    tmp_path: Path,
) -> None:
    source_h5 = tmp_path / "affinity.h5"
    with h5py.File(source_h5, "w") as handle:
        handle.create_dataset("main", data=np.zeros((3, 4, 6, 8), dtype=np.uint8))
    config_path = tmp_path / "abiss.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "abiss_chunk": {
                    "abiss_home": str(tmp_path / "abiss"),
                    "workdir": str(tmp_path / "work"),
                    "secrets_dir": str(tmp_path / "secrets"),
                    "source_affinity_h5": str(source_h5),
                    "source_dataset": "main",
                    "resolution_xyz": [9, 9, 20],
                    "param": {
                        "NAME": "nucleus",
                        "BBOX": [0, 0, 0, 8, 6, 4],
                        "CHUNK_SIZE": [8, 6, 4],
                        "NUC_PATH": str(tmp_path / "nuclei.h5") + "::main",
                        "NUC_RATIO": [4, 8, 8],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    workflow = abiss_chunk.prepare_config(config_path)

    assert workflow.param_payload["NUC_VOXEL_SIZE_ZYX_NM"] == [20, 9, 9]
    assert workflow.param_payload["NUC_COMPETITION_MANIFEST"] == str(
        (workflow.workdir / "nucleus_competition" / "manifest.json").resolve()
    )
    assert workflow.execution_config().stages == abiss_chunk.STAGES_WITH_NUCLEUS


def test_nonzero_stage_exit_propagates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    prepared = _prepared(tmp_path)
    calls = 0

    def fake_run(argv: list[str], *, cwd: str, env: dict[str, str], check: bool) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise subprocess.CalledProcessError(17, argv)

    def unexpected_discovery(path: str) -> None:
        raise AssertionError(f"discovered result after failed stage: {path}")

    monkeypatch.setattr(abiss_chunk.subprocess, "run", fake_run)
    monkeypatch.setattr(abiss_chunk, "_discover_segmentation", unexpected_discovery)

    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        abiss_chunk.run_abiss_chunk(prepared, execute=True)

    assert exc_info.value.returncode == 17
    assert calls == 2


def test_result_discovery_opens_segmentation_layer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prepared = _prepared(tmp_path, stages=())
    opened: list[tuple[str, bool]] = []
    marker = object()

    def fake_cloud_volume(path: str, *, progress: bool) -> object:
        opened.append((path, progress))
        return marker

    monkeypatch.setattr(abiss_chunk, "_open_cloudvolume", fake_cloud_volume)

    result = abiss_chunk.run_abiss_chunk(prepared, execute=True)

    assert opened == [("file:///output/segmentation", False)]
    assert result.segmentation is marker


def test_runtime_secrets_stages_param_without_touching_credential_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prepared = replace(
        _prepared(tmp_path, stages=("watershed",)),
        secrets_dir=tmp_path / "credentials" / "secrets",
        param_path=tmp_path / "run" / "param",
        runtime_secrets_dir=tmp_path / "run" / ".abiss_secrets",
    )
    prepared.secrets_dir.mkdir(parents=True)
    credential = prepared.secrets_dir / "s3-secret"
    credential.write_text("credential source\n", encoding="utf-8")
    (prepared.secrets_dir / "config.sh").write_text("stale config\n", encoding="utf-8")
    (prepared.secrets_dir / "param").write_text("historical param\n", encoding="utf-8")
    monkeypatch.setattr(abiss_chunk.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(abiss_chunk, "_discover_segmentation", lambda path: object())

    result = abiss_chunk.run_abiss_chunk(prepared, execute=True)

    assert json.loads(prepared.param_path.read_text()) == dict(prepared.param_payload)
    assert prepared.runtime_secrets_dir is not None
    runtime_param = prepared.runtime_secrets_dir / "param"
    assert json.loads(runtime_param.read_text()) == dict(prepared.param_payload)
    runtime_credential = prepared.runtime_secrets_dir / "s3-secret"
    assert runtime_credential.is_symlink()
    assert runtime_credential.resolve() == credential.resolve()
    assert runtime_credential.read_text(encoding="utf-8") == "credential source\n"
    assert not (prepared.runtime_secrets_dir / "config.sh").exists()
    assert (prepared.secrets_dir / "param").read_text(encoding="utf-8") == "historical param\n"
    assert result.stage_plans[0].env["SECRETS"] == str(prepared.runtime_secrets_dir)


def test_custom_param_path_does_not_clobber_shared_secrets_param(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prepared = replace(
        _prepared(tmp_path, stages=()),
        secrets_dir=tmp_path / "shared" / "secrets",
        param_path=tmp_path / "run" / "param",
    )
    prepared.secrets_dir.mkdir(parents=True)
    shared_param = prepared.secrets_dir / "param"
    shared_param.write_text("shared historical state\n", encoding="utf-8")
    monkeypatch.setattr(abiss_chunk, "_discover_segmentation", lambda path: object())

    abiss_chunk.run_abiss_chunk(prepared, execute=True)

    assert json.loads(prepared.param_path.read_text()) == dict(prepared.param_payload)
    assert shared_param.read_text(encoding="utf-8") == "shared historical state\n"


def test_write_param_false_preserves_prepared_param(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prepared = replace(_prepared(tmp_path, stages=()), write_param=False)
    prepared.param_path.parent.mkdir(parents=True)
    prepared.param_path.write_text("already prepared\n", encoding="utf-8")
    monkeypatch.setattr(abiss_chunk, "_discover_segmentation", lambda path: object())

    abiss_chunk.run_abiss_chunk(prepared, execute=True)

    assert prepared.param_path.read_text(encoding="utf-8") == "already prepared\n"


def test_write_param_invalidates_derived_abiss_config(tmp_path: Path) -> None:
    param_path = tmp_path / "secrets" / "param"
    param_path.parent.mkdir(parents=True)
    config_path = param_path.parent / "config.sh"
    config_path.write_text('export AGG_THRESHOLD="0.2"\n', encoding="utf-8")

    abiss_chunk._write_param(param_path, {"AGG_THRESHOLD": 0.7})

    assert json.loads(param_path.read_text(encoding="utf-8")) == {"AGG_THRESHOLD": 0.7}
    assert not config_path.exists()


def test_replay_output_initialization_uses_validated_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = dict(_prepared(tmp_path).param_payload)
    payload.update(
        {
            "WS_PATH": (tmp_path / "run" / "ws").as_uri(),
            "SCRATCH_PATH": (tmp_path / "run" / "scratch").as_uri(),
            "CHUNKMAP_OUTPUT": (tmp_path / "run" / "scratch" / "ws" / "chunkmap").as_uri(),
        }
    )
    prepared = replace(
        _prepared(tmp_path, stages=()),
        param_payload=payload,
        output_layer_spec=abiss_chunk.OutputLayerSpec(
            resolution_xyz=(9, 9, 20),
            chunk_size_xyz=(64, 64, 64),
        ),
        write_param=False,
    )
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        abiss_chunk,
        "_prepare_segmentation_output_layers",
        lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(abiss_chunk, "_discover_segmentation", lambda path: object())

    abiss_chunk.run_abiss_chunk(prepared, execute=True)

    assert calls == [
        {
            "ws_cloudpath": payload["WS_PATH"],
            "seg_cloudpath": payload["SEG_PATH"],
            "bbox_xyz": payload["BBOX"],
            "resolution_xyz": (9, 9, 20),
            "chunk_size_xyz": (64, 64, 64),
        }
    ]
    assert (tmp_path / "run" / "scratch" / "ws" / "chunkmap").is_dir()


def test_thin_cli_delegates_to_api_and_yaml_builds_same_execution_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import scripts.run_abiss_chunk as cli

    source_h5 = tmp_path / "affinity.h5"
    with h5py.File(source_h5, "w") as f:
        f.create_dataset("main", data=np.zeros((3, 4, 6, 8), dtype=np.uint8))

    config_path = tmp_path / "abiss.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "abiss_chunk": {
                    "abiss_home": str(tmp_path / "abiss"),
                    "workdir": str(tmp_path / "outputs" / "work"),
                    "secrets_dir": str(tmp_path / "outputs" / "secrets"),
                    "source_affinity_h5": str(source_h5),
                    "source_dataset": "main",
                    "root_tag": "0_0_0_0",
                    "top_mip": 0,
                    "param": {
                        "NAME": "equivalence",
                        "BBOX": [0, 0, 0, 8, 6, 4],
                        "CHUNK_SIZE": [8, 6, 4],
                    },
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    workflow = abiss_chunk.prepare_config(config_path)
    prepared = workflow.execution_config(stages=("watershed",), write_param=False)
    prepared_calls: list[abiss_chunk.PreparedConfig] = []

    def fake_prepare_config(path: Path) -> abiss_chunk.ChunkWorkflowConfig:
        assert path == config_path.resolve()
        return workflow

    def fake_run(value: abiss_chunk.PreparedConfig, *, execute: bool) -> abiss_chunk.RunResult:
        assert execute is True
        prepared_calls.append(value)
        return abiss_chunk.RunResult(
            prepared=value,
            stage_plans=(),
            executed=True,
            segmentation=object(),
        )

    monkeypatch.setattr(abiss_chunk, "prepare_config", fake_prepare_config)
    monkeypatch.setattr(abiss_chunk, "run_abiss_chunk", fake_run)

    exit_code = cli.main(
        [
            "--config",
            str(config_path),
            "--skip-prepare",
            "--stages",
            "watershed",
        ]
    )

    assert cli.main is abiss_chunk.main
    assert exit_code == 0
    assert prepared_calls == [prepared]
    assert prepared.workdir == workflow.workdir
    assert prepared.secrets_dir == workflow.secrets_dir
    assert prepared.param_path == workflow.param_path
    assert prepared.abiss_home == workflow.abiss_home
    assert prepared.param_payload == workflow.param_payload
    assert prepared.seg_cloudpath == workflow.seg_cloudpath
    assert prepared.write_param is False


# --------------------------------------------------------------------------------
# BBOX preflight (review_v2 "still-open": validate BBOX before workers start).
# --------------------------------------------------------------------------------


def _affinity_h5(tmp_path: Path, shape=(3, 40, 30, 20)) -> Path:
    path = tmp_path / "aff.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("main", data=np.zeros(shape, dtype="float16"))
    return path


def test_affinity_extent_is_read_as_xyz(tmp_path: Path) -> None:
    """Stored (C, Z, Y, X) must be reported as (X, Y, Z) to match ABISS' BBOX order."""
    path = _affinity_h5(tmp_path)  # Z=40, Y=30, X=20
    extent = abiss_chunk._affinity_extent_xyz(abiss_chunk._normalize_cloudpath(path))
    assert extent == (20, 30, 40)


def test_bbox_beyond_the_affinity_is_rejected(tmp_path: Path) -> None:
    cloudpath = abiss_chunk._normalize_cloudpath(_affinity_h5(tmp_path))

    abiss_chunk._validate_bbox_against_affinity(cloudpath, [0, 0, 0, 20, 30, 40])

    with pytest.raises(ValueError, match="axis Z"):
        abiss_chunk._validate_bbox_against_affinity(cloudpath, [0, 0, 0, 20, 30, 41])
    with pytest.raises(ValueError, match="axis X"):
        abiss_chunk._validate_bbox_against_affinity(cloudpath, [0, 0, 0, 21, 30, 40])
    with pytest.raises(ValueError, match="axis Y"):
        abiss_chunk._validate_bbox_against_affinity(cloudpath, [0, 30, 0, 20, 30, 40])


def test_bbox_check_is_skipped_for_remote_layers() -> None:
    """A precomputed/gs:// layer keeps its extent in `info`; never guess or fail."""
    assert abiss_chunk._affinity_extent_xyz("gs://bucket/affinity") is None
    abiss_chunk._validate_bbox_against_affinity("gs://bucket/affinity", [0, 0, 0, 9, 9, 9])


# --------------------------------------------------------------------------------
# Param-file contract with ABISS (j0126 reproduction report).
# --------------------------------------------------------------------------------


def _abiss_yaml(tmp_path: Path, param: dict[str, Any], **abiss: Any) -> Path:
    source_h5 = tmp_path / "affinity.h5"
    with h5py.File(source_h5, "w") as handle:
        handle.create_dataset("main", data=np.zeros((3, 4, 6, 8), dtype=np.uint8))
    config_path = tmp_path / "abiss.yaml"
    section: dict[str, Any] = {
        "abiss_home": str(tmp_path / "abiss"),
        "workdir": str(tmp_path / "work"),
        "secrets_dir": str(tmp_path / "secrets"),
        "source_affinity_h5": str(source_h5),
        "source_dataset": "main",
        "param": param,
    }
    section.update(abiss)
    config_path.write_text(yaml.safe_dump({"abiss_chunk": section}), encoding="utf-8")
    return config_path


def test_aff_channels_is_written_as_an_index_list(tmp_path: Path) -> None:
    """`volume_backends._channels_for` reads AFF_CHANNELS as INDICES, not a count.

    Emitting the count `3` for a 3-channel volume asks for channel index 3 and the
    h5/zarr backends raise `AFF_CHANNELS [3] out of range`. The precomputed backend
    ignores the key, which is why this stayed invisible.
    """
    config_path = _abiss_yaml(
        tmp_path, {"NAME": "chan", "BBOX": [0, 0, 0, 8, 6, 4], "CHUNK_SIZE": [8, 6, 4]}
    )

    payload = abiss_chunk.prepare_config(config_path).param_payload

    assert payload["AFF_CHANNELS"] == [0, 1, 2]


def test_empty_nucleus_keys_are_dropped_from_the_param_file(tmp_path: Path) -> None:
    """ABISS tests `if "NUC_PATH" in global_param` -- presence, not truthiness.

    Writing `NUC_PATH: ""` makes `cut_chunk_agg` open `""` and die with
    `UnsupportedProtocolError` minutes into the decode.
    """
    config_path = _abiss_yaml(
        tmp_path,
        {
            "NAME": "nonuc",
            "BBOX": [0, 0, 0, 8, 6, 4],
            "CHUNK_SIZE": [8, 6, 4],
            "NUC_PATH": "",
            "NUC_RATIO": [4, 8, 8],
            "NUC_OFFSET": [0, 0, 0],
            "NUC_MIN_SHARE": 0.02,
        },
    )

    payload = abiss_chunk.prepare_config(config_path).param_payload

    assert not [key for key in payload if key.startswith("NUC_")]


def test_configured_nucleus_keys_survive(tmp_path: Path) -> None:
    config_path = _abiss_yaml(
        tmp_path,
        {
            "NAME": "nuc",
            "BBOX": [0, 0, 0, 8, 6, 4],
            "CHUNK_SIZE": [8, 6, 4],
            "NUC_PATH": str(tmp_path / "nuclei.h5") + "::main",
            "NUC_RATIO": [4, 8, 8],
        },
    )

    payload = abiss_chunk.prepare_config(config_path).param_payload

    assert payload["NUC_PATH"].endswith("nuclei.h5::main")
    assert payload["NUC_RATIO"] == [4, 8, 8]


def test_keep_mask_on_a_precomputed_affinity_is_rejected(tmp_path: Path) -> None:
    """A precomputed AFF_PATH silently drops AFF_KEEP_MASK; fail instead."""
    config_path = _abiss_yaml(
        tmp_path,
        {
            "NAME": "masked",
            "BBOX": [0, 0, 0, 8, 6, 4],
            "CHUNK_SIZE": [8, 6, 4],
            "AFF_PATH": f"file://{tmp_path}/precomputed/affinity",
            "AFF_KEEP_MASK": f"{tmp_path}/keep.zarr",
        },
    )

    with pytest.raises(ValueError, match="does not apply it"):
        abiss_chunk.prepare_config(config_path)


def test_keep_mask_on_an_h5_affinity_is_accepted(tmp_path: Path) -> None:
    source_h5 = tmp_path / "affinity.h5"
    config_path = _abiss_yaml(
        tmp_path,
        {
            "NAME": "masked",
            "BBOX": [0, 0, 0, 8, 6, 4],
            "CHUNK_SIZE": [8, 6, 4],
            "AFF_PATH": str(source_h5),
            "AFF_KEEP_MASK": f"{tmp_path}/keep.zarr",
        },
    )

    payload = abiss_chunk.prepare_config(config_path).param_payload

    assert payload["AFF_KEEP_MASK"] == f"{tmp_path}/keep.zarr"


def test_unmasked_precomputed_affinity_still_works(tmp_path: Path) -> None:
    """No AFF_KEEP_MASK means decoding unmasked on purpose; the guard is silent."""
    config_path = _abiss_yaml(
        tmp_path,
        {
            "NAME": "plain",
            "BBOX": [0, 0, 0, 8, 6, 4],
            "CHUNK_SIZE": [8, 6, 4],
            "AFF_PATH": f"file://{tmp_path}/precomputed/affinity",
        },
    )

    assert "AFF_KEEP_MASK" not in abiss_chunk.prepare_config(config_path).param_payload
