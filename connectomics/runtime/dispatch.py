"""Runtime mode dispatch for the command-line entry point."""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import torch

from ..config import Config
from ..training.lightning import (
    ConnectomicsModule,
    cleanup_run_directory,
    create_datamodule,
    create_trainer,
    modify_checkpoint_state,
    setup_seed_everything,
)
from ..training.lightning.callbacks import ResyncLRToSchedulerCallback
from ..utils.output_naming import resolve_prediction_cache_suffix
from .cache_resolver import (
    create_decode_only_datamodule,
    handle_test_cache_hit,
    has_cached_final_predictions,
    has_cached_predictions_in_output_dir,
    has_tta_prediction_file,
    preflight_test_cache_hit,
    try_cache_only_test_execution,
)
from .checkpoint_dispatch import setup_runtime_directories
from .sharding import (
    has_assigned_test_shard,
    maybe_enable_independent_test_sharding,
    maybe_enable_naive_chunk_sharding,
    maybe_limit_test_devices,
    resolve_test_stage_runtime,
    shard_test_datamodule,
)
from .test_context import PredictionReplayModule
from .test_runner import attach_test_runner, run_prediction_replay

_RANK_STDOUT_REDIRECT = None
seed_everything = setup_seed_everything()


def suppress_nonzero_rank_stdout() -> None:
    """Silence duplicate stdout from non-zero DDP/Slurm subprocesses."""
    global _RANK_STDOUT_REDIRECT
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is None:
        local_rank = os.environ.get("SLURM_LOCALID")
    if local_rank is None or local_rank == "0":
        return
    _RANK_STDOUT_REDIRECT = open(os.devnull, "w")
    sys.stdout = _RANK_STDOUT_REDIRECT


def prepare_cli_args(args: Any) -> None:
    """Apply CLI-only defaults before config resolution."""
    if args.demo:
        if not args.config:
            args.config = "pkg://connectomics/config/minimal_demo.yaml"
        if args.fast_dev_run == 0:
            args.fast_dev_run = 1
        if args.mode != "train":
            args.mode = "train"
        print(f"Demo mode: using minimal config {args.config}")

    if not args.config:
        print("Error: --config is required (or use --demo for a quick test)")
        print("\nUsage:")
        print("  pytc --config tutorials/mito_lucchi++/mito_lucchi++.yaml")
        print("  pytc --demo")
        sys.exit(1)


def configure_matmul_precision(cfg: Config) -> None:
    """Enable Tensor Core matmul precision when supported by available CUDA devices."""
    requested_gpus = cfg.system.num_gpus
    if requested_gpus <= 0 or not torch.cuda.is_available():
        return

    try:
        visible_gpus = torch.cuda.device_count()
        check_gpus = min(requested_gpus, visible_gpus)

        has_tensor_cores = False
        for idx in range(check_gpus):
            major, _minor = torch.cuda.get_device_capability(idx)
            if major >= 7:
                has_tensor_cores = True
                break

        if has_tensor_cores:
            torch.set_float32_matmul_precision("medium")
    except Exception as exc:
        print(f"WARNING: Could not configure float32 matmul precision automatically: {exc}")


def _create_runtime_model(
    args: Any,
    cfg: Config,
    run_dir: Path,
    *,
    has_saved_prediction: bool,
    saved_prediction_path: str,
    tta_cached: bool,
) -> tuple[ConnectomicsModule | PredictionReplayModule, str | None]:
    if (
        args.mode != "train"
        and cfg.inference.checkpoint_weights == "ema"
        and not has_saved_prediction
        and not tta_cached
        and not args.checkpoint
    ):
        raise ValueError("inference.checkpoint_weights=ema requires a Lightning --checkpoint")
    if has_saved_prediction:
        print(f"  Decode-only mode: loading predictions from {saved_prediction_path}")
        print("  Skipping model build entirely.")
        model = PredictionReplayModule(cfg)
        ckpt_path = None
    elif tta_cached:
        print(
            f"  Cached predictions found; "
            f"creating lightweight module (skipping {cfg.model.arch.type} build)."
        )
        model = PredictionReplayModule(cfg)
        ckpt_path = None
    elif args.external_prefix:
        print(f"Creating model: {cfg.model.arch.type}")
        model = ConnectomicsModule(cfg, skip_loss=args.mode != "train")
        print(
            "   WARNING: External weights loaded - checkpoint path will not "
            "be used for training/testing"
        )
        ckpt_path = None
    else:
        print(f"Creating model: {cfg.model.arch.type}")
        model = ConnectomicsModule(cfg, skip_loss=args.mode != "train")
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Model parameters: {num_params:,}")
        ckpt_path = modify_checkpoint_state(
            args.checkpoint,
            run_dir,
            reset_optimizer=args.reset_optimizer,
            reset_scheduler=args.reset_scheduler,
            reset_epoch=args.reset_epoch,
            reset_early_stopping=args.reset_early_stopping,
        )

    attach_test_runner(model)
    model._prediction_checkpoint_path = args.checkpoint or getattr(
        getattr(cfg, "model", None),
        "external_weights_path",
        None,
    )
    return model, ckpt_path


def _run_training(
    args: Any, cfg: Config, model: ConnectomicsModule, trainer: Any, ckpt_path
) -> None:
    if ckpt_path and (args.reset_scheduler or args.reset_optimizer):
        trainer.callbacks.append(ResyncLRToSchedulerCallback())

    print("Loading training data...")
    datamodule = create_datamodule(cfg, mode=args.mode, fast_dev_run=bool(args.fast_dev_run))
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    trainer.fit(
        model,
        datamodule=datamodule,
        ckpt_path=ckpt_path,
    )
    print("\n[OK]Training completed successfully!")


def _run_test(
    args: Any,
    cfg: Config,
    model: ConnectomicsModule | PredictionReplayModule,
    trainer_or_factory: Any,
    run_dir: Path,
    ckpt_path,
    *,
    has_saved_prediction: bool,
    saved_prediction_path: str,
) -> None:
    print("\n" + "=" * 60)
    print("RUNNING TEST")
    print("=" * 60)

    # Plain test mode is already resolved by CLI setup, including its explicit
    # overrides. Re-merging here would discard those overrides and join
    # relative data paths twice. Only tune-test needs a stage transition.
    if args.mode == "tune-test":
        cfg = resolve_test_stage_runtime(cfg)
    cfg.inference.save_cache_suffix = resolve_prediction_cache_suffix(
        cfg,
        args.mode,
        checkpoint_path=args.checkpoint,
    )

    naive_chunk_sharding = maybe_enable_naive_chunk_sharding(args, cfg)
    independent_sharding = (
        False if naive_chunk_sharding else maybe_enable_independent_test_sharding(args, cfg)
    )
    if not has_assigned_test_shard(cfg, args):
        return

    sharded = args.shard_id is not None and args.num_shards is not None
    if has_saved_prediction:
        if sharded and args.shard_id != 0:
            # One named prediction file is one unit of work; shards cannot split it.
            print(
                f"  Shard {args.shard_id}/{args.num_shards}: decode-only runs on shard 0, "
                "nothing to do."
            )
            return
        print(f"Loading saved predictions from {saved_prediction_path}...")
        datamodule = create_decode_only_datamodule(cfg, saved_prediction_path)
    else:
        print("Loading test data...")
        datamodule = create_datamodule(cfg, mode="test")
        if sharded and not naive_chunk_sharding:
            datamodule = shard_test_datamodule(datamodule, args.shard_id, args.num_shards)

    devices_limited = maybe_limit_test_devices(cfg, datamodule)

    if args.mode == "tune-test":
        from .tune_runner import load_and_apply_best_params

        print("\n" + "=" * 80)
        print("LOADING BEST PARAMETERS")
        print("=" * 80)

        cfg = load_and_apply_best_params(cfg, checkpoint_path=args.checkpoint)
        cfg.inference.save_cache_suffix = resolve_prediction_cache_suffix(
            cfg,
            args.mode,
            checkpoint_path=args.checkpoint,
        )

    test_ckpt_path = ckpt_path
    cache_hit, cached_suffix, cache_count = preflight_test_cache_hit(
        cfg,
        datamodule,
        checkpoint_path=args.checkpoint,
    )
    if cache_hit:
        skip_test_loop, test_ckpt_path = handle_test_cache_hit(
            args,
            cfg,
            cached_suffix,
            cache_count,
            ckpt_path,
        )
        if skip_test_loop:
            return

    if isinstance(model, PredictionReplayModule):
        # Nothing to predict: decode/evaluate in this process, without a Trainer or DDP ranks.
        run_prediction_replay(model, datamodule)
        return

    if callable(trainer_or_factory):
        trainer = trainer_or_factory()
    elif independent_sharding or devices_limited:
        trainer = create_trainer(
            cfg,
            run_dir=run_dir,
            fast_dev_run=args.fast_dev_run,
            ckpt_path=ckpt_path,
            mode="test",
        )
    else:
        trainer = trainer_or_factory

    trainer.test(
        model,
        datamodule,
        ckpt_path=test_ckpt_path,
    )


def dispatch_runtime(args: Any, cfg: Config) -> None:
    """Dispatch the configured runtime mode."""
    if (
        args.mode != "train"
        and cfg.inference.checkpoint_weights == "ema"
        and (args.external_prefix or cfg.model.external_weights_path)
    ):
        raise ValueError(
            "inference.checkpoint_weights=ema requires a Lightning --checkpoint; "
            "external-prefix/external_weights_path loading does not select EMA state."
        )
    configure_matmul_precision(cfg)

    if args.mode in ["test", "tune", "tune-test"]:
        cfg.inference.save_cache_suffix = resolve_prediction_cache_suffix(cfg, args.mode)

    if args.mode == "train":
        from . import preflight_check, print_preflight_issues

        issues = preflight_check(cfg)
        if issues:
            print_preflight_issues(issues)

    run_dir, output_base = setup_runtime_directories(args, cfg)

    if cfg.system.seed is not None:
        seed_everything(cfg.system.seed, workers=True, verbose=False)

    if args.mode == "test":
        maybe_enable_independent_test_sharding(args, cfg)
        if not has_assigned_test_shard(cfg, args):
            return

    if try_cache_only_test_execution(
        cfg,
        args.mode,
        args.shard_id,
        args.num_shards,
        checkpoint_path=args.checkpoint,
    ):
        return

    if args.mode == "tune":
        from .tune_runner import try_skip_tune_with_cached_results

        if try_skip_tune_with_cached_results(cfg, checkpoint_path=args.checkpoint):
            return

    saved_prediction_path = getattr(getattr(cfg, "decoding", None), "load_prediction_path", "")
    has_saved_prediction = bool(
        saved_prediction_path
        and isinstance(saved_prediction_path, str)
        and saved_prediction_path.strip()
    )
    if args.mode == "tune":
        tta_cached = has_cached_predictions_in_output_dir(
            cfg,
            mode="tune",
            checkpoint_path=args.checkpoint,
        )
    elif args.mode == "tune-test":
        tune_cache_hit = has_cached_predictions_in_output_dir(
            cfg,
            mode="tune",
            checkpoint_path=args.checkpoint,
        )
        # The active tune-test config is tune-resolved here, so its top-level
        # data split still points at ``data.val``. Resolve a separate test-stage
        # view before checking the test cache; otherwise a completed tuning
        # cache in the shared checkpoint test directory is mistaken for the
        # unseen test volume and a lightweight model is built.
        test_cache_cfg = resolve_test_stage_runtime(deepcopy(cfg))
        test_cache_hit = (
            has_saved_prediction
            or has_tta_prediction_file(test_cache_cfg)
            or has_cached_predictions_in_output_dir(
                test_cache_cfg,
                mode="test",
                checkpoint_path=args.checkpoint,
            )
        )
        tta_cached = tune_cache_hit and test_cache_hit
    else:
        tta_cached = args.mode == "test" and (
            has_saved_prediction
            or has_tta_prediction_file(cfg)
            or has_cached_predictions_in_output_dir(
                cfg,
                mode=args.mode,
                checkpoint_path=args.checkpoint,
            )
            # Final segmentations left to evaluate need no network either.
            or has_cached_final_predictions(cfg, checkpoint_path=args.checkpoint)
        )
    model_has_saved_prediction = has_saved_prediction and (
        args.mode == "test" or (args.mode == "tune-test" and tta_cached)
    )

    # Tune with cached intermediate predictions runs entirely in numpy/Optuna,
    # with no Lightning involvement, so skip the replay module too.
    if args.mode == "tune" and tta_cached:
        model = None
        ckpt_path = None
    else:
        model, ckpt_path = _create_runtime_model(
            args,
            cfg,
            run_dir,
            has_saved_prediction=model_has_saved_prediction,
            saved_prediction_path=saved_prediction_path,
            tta_cached=tta_cached,
        )

    def _make_trainer():
        print("Creating Lightning trainer...")
        return create_trainer(
            cfg,
            run_dir=run_dir,
            fast_dev_run=args.fast_dev_run,
            ckpt_path=ckpt_path,
            mode=args.mode,
        )

    try:
        if args.mode == "train":
            _run_training(args, cfg, cast(ConnectomicsModule, model), _make_trainer(), ckpt_path)

        if args.mode in ["tune", "tune-test"]:
            from .tune_runner import run_tuning

            tuning_checkpoint_path = (
                args.checkpoint if args.mode == "tune" and model is None else ckpt_path
            )
            run_tuning(model, _make_trainer, cfg, checkpoint_path=tuning_checkpoint_path)

        if args.mode in ["tune-test", "test"]:
            assert model is not None
            _run_test(
                args,
                cfg,
                model,
                _make_trainer,
                run_dir,
                ckpt_path,
                has_saved_prediction=has_saved_prediction,
                saved_prediction_path=saved_prediction_path,
            )

        if getattr(args, "demo", False):
            print("\nDEMO COMPLETED SUCCESSFULLY")

    except Exception as exc:
        mode_name = args.mode.capitalize() if args.mode else "Operation"
        print(f"\n{mode_name} failed: {exc}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
    finally:
        if args.mode == "train":
            cleanup_run_directory(output_base)


__all__ = [
    "configure_matmul_precision",
    "dispatch_runtime",
    "prepare_cli_args",
    "suppress_nonzero_rank_stdout",
]
