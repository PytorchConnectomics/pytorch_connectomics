"""Regression tests for PR-03: distributed eval deadlocks, device ordinals, and rank stdout."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchmetrics

from connectomics.config import Config
from connectomics.evaluation import EvaluationContext, run_evaluation_stage
from connectomics.metrics.metrics_seg import (
    AdaptedRandError,
    BinaryOverlap,
    InstanceAccuracy,
    InstanceAccuracySimple,
    VariationOfInformation,
)
from connectomics.runtime import dispatch
from connectomics.runtime.sharding import (
    maybe_enable_independent_test_sharding,
    resolve_local_rank_from_env,
    resolve_single_device_ordinals,
)
from connectomics.runtime.test_metrics import log_test_epoch_metrics
from connectomics.training.lightning.trainer import create_trainer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_eval_tensors() -> tuple[np.ndarray, np.ndarray]:
    gt: np.ndarray = np.zeros((4, 6, 6), dtype=np.int32)
    gt[:, 0:3, 0:3] = 1
    gt[:, 0:3, 3:6] = 2

    pred: np.ndarray = np.zeros((4, 6, 6), dtype=np.int32)
    pred[:, 0:3, 0:3] = 1
    pred[:, 0:2, 3:6] = 2
    pred[:, 3:4, 0:2] = 3  # extra false-positive object
    return pred, gt


def _build_eval_context(
    *,
    distributed_single_volume_sharding: bool,
    logged: dict[str, float],
    per_volume: list[dict[str, Any]],
) -> EvaluationContext:
    cfg = Config()
    cfg.evaluation.enabled = True
    cfg.evaluation.metrics = [
        "adapted_rand",
        "voi",
        "instance_accuracy",
        "instance_accuracy_detail",
        "jaccard",
        "accuracy",
    ]

    # Intentionally instantiate every metric with default sync_on_compute=True to prove
    # neither per-volume evaluation nor epoch logging triggers a collective deadlock.
    metrics = {
        "adapted_rand": AdaptedRandError(return_all_stats=True),
        "voi": VariationOfInformation(),
        "instance_accuracy": InstanceAccuracy(thresh=0.5, criterion="iou"),
        "instance_accuracy_detail": InstanceAccuracySimple(thresh=0.5, criterion="iou"),
        "jaccard": BinaryOverlap("jaccard"),
        "accuracy": BinaryOverlap("accuracy"),
    }

    def _record_log(name: str, value: Any, **kwargs: Any) -> None:
        # Mirror PyTorch Lightning's ResultMetric behavior: if a torchmetrics.Metric
        # object is logged directly, Lightning invokes `.compute()` on it.
        resolved = value.compute() if isinstance(value, torchmetrics.Metric) else value
        logged[name] = float(resolved.item() if hasattr(resolved, "item") else resolved)

    return EvaluationContext(
        cfg=cfg,
        evaluation_cfg=cfg.evaluation,
        inference_cfg=cfg.inference,
        device=torch.device("cpu"),
        enabled=True,
        metrics=metrics,
        log_fn=_record_log,
        metrics_sink=per_volume.append,
        distributed_single_volume_sharding=distributed_single_volume_sharding,
    )


def _gloo_eval_worker(rank: int, world_size: int, store_path: str, result_dir: str) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=15),
    )
    try:
        t0 = time.monotonic()
        logged: dict[str, float] = {}
        per_volume: list[dict[str, Any]] = []
        context = _build_eval_context(
            distributed_single_volume_sharding=True,
            logged=logged,
            per_volume=per_volume,
        )

        # Mirror runtime/test_runner.py: under distributed single-volume sharding only rank 0
        # runs postprocessing and per-volume evaluation, while all ranks hit epoch end.
        if rank == 0:
            pred, labels = _synthetic_eval_tensors()
            stage_result = run_evaluation_stage(
                context,
                pred,
                labels,
                filenames=["vol0"],
                batch_idx=0,
            )
            assert stage_result.computed is True

        log_test_epoch_metrics(context)
        dist.barrier()
        elapsed_s = time.monotonic() - t0

        out_path = Path(result_dir) / f"rank_{rank}.json"
        out_path.write_text(
            json.dumps({"logged": logged, "per_volume": per_volume, "elapsed_s": elapsed_s}),
            encoding="utf-8",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.usefixtures("loopback_port")
def test_distributed_single_volume_eval_no_collective_deadlock(tmp_path: Path):
    """2-process Gloo test: rank-0 eval + epoch logging completes cleanly and matches 1-proc."""
    # Single-process reference baseline
    ref_logged: dict[str, float] = {}
    ref_per_volume: list[dict[str, Any]] = []
    ref_ctx = _build_eval_context(
        distributed_single_volume_sharding=False,
        logged=ref_logged,
        per_volume=ref_per_volume,
    )
    pred, labels = _synthetic_eval_tensors()
    run_evaluation_stage(ref_ctx, pred, labels, filenames=["vol0"], batch_idx=0)
    log_test_epoch_metrics(ref_ctx)

    # Real 2-process Gloo execution (15s Gloo collective timeout; 90s join allows NFS spawn import)
    store_path = tmp_path / "gloo_store"
    ctx = mp.spawn(
        _gloo_eval_worker,
        args=(2, str(store_path), str(tmp_path)),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + 90.0
    finished = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if ctx.join(timeout=remaining):
            finished = True
            break
    if not finished:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
    assert finished is True, "2-process Gloo evaluation timed out (collective deadlock)"

    rank0 = json.loads((tmp_path / "rank_0.json").read_text(encoding="utf-8"))
    rank1 = json.loads((tmp_path / "rank_1.json").read_text(encoding="utf-8"))

    assert rank0["elapsed_s"] < 10.0
    assert rank1["elapsed_s"] < 10.0

    assert rank1["logged"] == {}
    assert rank1["per_volume"] == []
    assert len(rank0["per_volume"]) == 1
    assert set(rank0["logged"].keys()) == set(ref_logged.keys())
    for key, expected in ref_logged.items():
        assert rank0["logged"][key] == pytest.approx(expected, rel=1e-6, abs=1e-6)
    for key in (
        "adapted_rand_error",
        "voi_split",
        "voi_merge",
        "voi_total",
        "instance_accuracy",
        "instance_accuracy_detail",
        "jaccard",
        "accuracy",
    ):
        assert rank0["per_volume"][0][key] == pytest.approx(
            ref_per_volume[0][key], rel=1e-6, abs=1e-6
        )


def test_resolve_single_device_ordinals_matrix():
    """Verify device ordinal resolution across torchrun, Slurm isolation, and standalone modes."""
    # CPU / no devices
    assert resolve_single_device_ordinals(0, local_rank=0) is None

    # torchrun with 4 visible GPUs: each local rank gets its own ordinal
    for local_rank in range(4):
        assert resolve_single_device_ordinals(4, local_rank=local_rank) == [local_rank]

    # Slurm --gpus-per-task=1 isolates each task to 1 visible GPU even when SLURM_LOCALID > 0
    assert resolve_single_device_ordinals(1, local_rank=2) == [0]

    # Standalone --shard-id with no local rank env
    assert resolve_single_device_ordinals(1, local_rank=None) == [0]
    assert resolve_single_device_ordinals(4, local_rank=None) == [0]

    # Out-of-range local rank on multi-GPU node must fail loudly
    with pytest.raises(ValueError, match="out of range"):
        resolve_single_device_ordinals(2, local_rank=3)


def _make_test_args(config_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        config=str(config_path),
        demo=False,
        debug_config=False,
        mode="test",
        checkpoint=None,
        reset_optimizer=False,
        reset_scheduler=False,
        reset_epoch=False,
        reset_max_epochs=None,
        reset_early_stopping=False,
        fast_dev_run=0,
        external_prefix=None,
        params=None,
        param_source=None,
        tune_trials=None,
        tune_timeout=None,
        tune_trial_timeout=None,
        nnunet_preprocess=False,
        overrides=[],
        shard_id=None,
        num_shards=None,
    )


@pytest.mark.parametrize("local_rank", [0, 1, 2, 3])
def test_independent_sharding_torchrun_assigns_distinct_gpu_ordinals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_rank: int
):
    cfg = Config()
    cfg.system.num_gpus = 4
    args = _make_test_args(tmp_path / "cfg.yaml")

    for key in ("SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RANK", str(local_rank))
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    monkeypatch.setattr(
        "connectomics.runtime.sharding.resolve_accelerator_type",
        lambda _acc: "cuda",
    )
    monkeypatch.setattr(
        "connectomics.runtime.sharding.get_accelerator_device_count",
        lambda _acc: 4,
    )
    monkeypatch.setattr(
        "connectomics.runtime.sharding.resolve_test_image_paths",
        lambda _cfg: ["v0", "v1", "v2", "v3"],
    )

    assert maybe_enable_independent_test_sharding(args, cfg) is True
    assert args.shard_id == local_rank
    assert args.num_shards == 4
    assert cfg.system.num_gpus == 1
    assert cfg.system.device_ids == [local_rank]

    captured: dict[str, Any] = {}

    class _FakeTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        "connectomics.training.lightning.trainer.resolve_accelerator_type",
        lambda _acc: "cuda",
    )
    monkeypatch.setattr(
        "connectomics.training.lightning.trainer.get_accelerator_device_count",
        lambda _acc: 4,
    )
    monkeypatch.setattr("connectomics.training.lightning.trainer.pl.Trainer", _FakeTrainer)

    create_trainer(cfg, run_dir=tmp_path, mode="test")
    assert captured["accelerator"] == "gpu"
    assert captured["devices"] == [local_rank]
    assert captured["strategy"] == "auto"


def test_independent_sharding_slurm_isolated_gpu_pins_device_zero_with_lightning_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from pytorch_lightning.plugins.environments import LightningEnvironment

    cfg = Config()
    cfg.system.num_gpus = 4
    args = _make_test_args(tmp_path / "cfg.yaml")

    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SLURM_PROCID", "2")
    monkeypatch.setenv("SLURM_NTASKS", "4")
    monkeypatch.setenv("SLURM_LOCALID", "2")
    monkeypatch.setattr(
        "connectomics.runtime.sharding.resolve_accelerator_type",
        lambda _acc: "cuda",
    )
    monkeypatch.setattr(
        "connectomics.runtime.sharding.get_accelerator_device_count",
        lambda _acc: 1,
    )
    monkeypatch.setattr(
        "connectomics.runtime.sharding.resolve_test_image_paths",
        lambda _cfg: ["v0", "v1", "v2", "v3"],
    )

    assert maybe_enable_independent_test_sharding(args, cfg) is True
    assert cfg.system.num_gpus == 1
    assert cfg.system.device_ids == [0]

    captured: dict[str, Any] = {}

    class _FakeTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        "connectomics.training.lightning.trainer.resolve_accelerator_type",
        lambda _acc: "cuda",
    )
    monkeypatch.setattr(
        "connectomics.training.lightning.trainer.get_accelerator_device_count",
        lambda _acc: 1,
    )
    monkeypatch.setattr("connectomics.training.lightning.trainer.pl.Trainer", _FakeTrainer)

    create_trainer(cfg, run_dir=tmp_path, mode="test")
    assert captured["devices"] == [0]
    assert isinstance(captured["plugins"], list)
    assert isinstance(captured["plugins"][0], LightningEnvironment)


def test_independent_sharding_explicit_shard_id_single_gpu_pins_device_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config()
    cfg.system.num_gpus = 4
    args = _make_test_args(tmp_path / "cfg.yaml")
    args.shard_id = 1
    args.num_shards = 4

    for key in (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "SLURM_LOCALID",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        "connectomics.runtime.sharding.resolve_accelerator_type",
        lambda _acc: "cuda",
    )
    monkeypatch.setattr(
        "connectomics.runtime.sharding.get_accelerator_device_count",
        lambda _acc: 1,
    )

    assert maybe_enable_independent_test_sharding(args, cfg) is True
    assert cfg.system.num_gpus == 1
    assert cfg.system.device_ids == [0]


def test_run_test_avoids_throwaway_trainer_when_devices_are_limited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config()
    cfg.system.num_gpus = 4
    args = _make_test_args(tmp_path / "cfg.yaml")

    factory_calls: list[int] = []
    tested: list[Any] = []

    class _FakeTrainer:
        def test(self, model, datamodule, ckpt_path=None):
            tested.append((model, datamodule, ckpt_path))

    def _trainer_factory():
        factory_calls.append(cfg.system.num_gpus)
        return _FakeTrainer()

    monkeypatch.setattr(dispatch, "maybe_enable_naive_chunk_sharding", lambda *_a: False)
    monkeypatch.setattr(dispatch, "maybe_enable_independent_test_sharding", lambda *_a: False)
    monkeypatch.setattr(dispatch, "has_assigned_test_shard", lambda *_a: True)
    monkeypatch.setattr(
        dispatch,
        "create_datamodule",
        lambda *_a, **_kw: argparse.Namespace(test_data_dicts=[{"image": "a.h5"}]),
    )
    monkeypatch.setattr(
        dispatch,
        "preflight_test_cache_hit",
        lambda *_a, **_kw: (False, None, 0),
    )

    dispatch._run_test(
        args,
        cfg,
        Mock(),
        _trainer_factory,
        tmp_path,
        None,
        has_saved_prediction=False,
        saved_prediction_path="",
    )

    # Trainer factory must be called exactly once, AFTER maybe_limit_test_devices capped num_gpus=1
    assert factory_calls == [1]
    assert len(tested) == 1


@pytest.mark.parametrize(
    "env_key, env_val, expected_suppressed",
    [
        ("LOCAL_RANK", "0", False),
        ("LOCAL_RANK", "1", True),
        ("SLURM_LOCALID", "0", False),
        ("SLURM_LOCALID", "2", True),
    ],
)
def test_suppress_nonzero_rank_stdout_honors_local_rank_and_slurm_localid(
    monkeypatch: pytest.MonkeyPatch,
    env_key: str,
    env_val: str,
    expected_suppressed: bool,
):
    for key in ("LOCAL_RANK", "SLURM_LOCALID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(env_key, env_val)

    orig_stdout = sys.stdout
    try:
        dispatch.suppress_nonzero_rank_stdout()
        assert (sys.stdout is not orig_stdout) is expected_suppressed
    finally:
        if sys.stdout is not orig_stdout:
            sys.stdout.close()
        sys.stdout = orig_stdout
        dispatch._RANK_STDOUT_REDIRECT = None


def test_resolve_local_rank_from_env_precedence(monkeypatch: pytest.MonkeyPatch):
    for key in ("LOCAL_RANK", "SLURM_LOCALID"):
        monkeypatch.delenv(key, raising=False)
    assert resolve_local_rank_from_env() is None

    monkeypatch.setenv("SLURM_LOCALID", "3")
    assert resolve_local_rank_from_env() == 3

    monkeypatch.setenv("LOCAL_RANK", "1")
    assert resolve_local_rank_from_env() == 1


def test_cli_suppresses_stdout_logging_before_basicconfig_on_nonzero_slurm_rank():
    """Real cli.main startup emits sentinel logs on rank 0 and suppresses them on rank 1."""
    code = (
        "import logging; "
        "import connectomics.runtime.cli as cli; "
        "import connectomics.runtime.dispatch as dispatch; "
        "cli.setup_config = lambda _args: ("
        "    logging.getLogger('pr03_cli_sentinel').info('CLI_LOG_SENTINEL'), object()"
        ")[1]; "
        "dispatch.prepare_cli_args = lambda _args, _root=None: None; "
        "dispatch.dispatch_runtime = lambda _args, _cfg: print('CLI_PRINT_SENTINEL'); "
        "cli.main(['--config', 'dummy.yaml'])"
    )

    def _run_with_slurm_localid(local_id: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("LOCAL_RANK", None)
        env["SLURM_LOCALID"] = local_id
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    rank0 = _run_with_slurm_localid("0")
    assert rank0.returncode == 0, rank0.stderr
    assert "CLI_LOG_SENTINEL" in rank0.stdout
    assert "CLI_PRINT_SENTINEL" in rank0.stdout

    rank1 = _run_with_slurm_localid("1")
    assert rank1.returncode == 0, rank1.stderr
    assert "CLI_LOG_SENTINEL" not in rank1.stdout
    assert "CLI_PRINT_SENTINEL" not in rank1.stdout
