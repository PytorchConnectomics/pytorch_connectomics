"""Command-line parsing and runtime configuration setup."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from ..config import (
    Config,
    load_config,
    resolve_default_profiles,
    validate_config,
)
from ..config.pipeline import print_config, resolve_data_paths, update_from_cli
from .preflight import validate_runtime_coherence

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None):
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="PyTorch Connectomics Training with OmegaConf Config",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        required=False,
        type=str,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run quick demo with the packaged minimal config (auto fast-dev-run=1)",
    )
    parser.add_argument(
        "--debug-config",
        action="store_true",
        help="Print fully resolved runtime config (after default/mode/profile merging)",
    )
    parser.add_argument(
        "--mode",
        choices=["train", "test", "tune", "tune-test"],
        default="train",
        help=(
            "Mode: train, test (with optional labels for metrics), tune, or "
            "tune-test (default: train)"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        type=str,
        help="Path to checkpoint for resuming/testing/prediction",
    )
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="Reset optimizer state when loading checkpoint (useful for changing learning rate)",
    )
    parser.add_argument(
        "--reset-scheduler",
        action="store_true",
        help="Reset scheduler state when loading checkpoint",
    )
    parser.add_argument(
        "--reset-epoch",
        action="store_true",
        help="Reset epoch counter when loading checkpoint (start from epoch 0)",
    )
    parser.add_argument(
        "--reset-early-stopping",
        action="store_true",
        help="Reset early stopping patience counter when loading checkpoint",
    )
    parser.add_argument(
        "--reset-max-epochs",
        type=int,
        default=None,
        help=(
            "Override max_epochs from config (useful when resuming training "
            "with different epoch count)"
        ),
    )
    parser.add_argument(
        "--fast-dev-run",
        type=int,
        nargs="?",
        const=1,
        default=0,
        help="Run N batches for quick debugging (default: 0, no argument defaults to 1)",
    )
    parser.add_argument(
        "--nnunet-preprocess",
        action="store_true",
        help=(
            "Enable nnU-Net-style preprocessing (foreground crop, spacing-aware "
            "resampling, normalization) for this run"
        ),
    )
    parser.add_argument(
        "--external-prefix",
        type=str,
        default=None,
        help="Prefix to strip from external checkpoint keys (e.g., 'model.' for BANIS checkpoints)",
    )
    test_group = parser.add_argument_group("test", "Test/inference arguments")
    test_group.add_argument(
        "--shard-id",
        type=int,
        default=None,
        help="Shard index for distributing test volumes across machines (0-indexed)",
    )
    test_group.add_argument(
        "--num-shards",
        type=int,
        default=None,
        help="Total number of shards for distributing test volumes across machines",
    )

    tune_group = parser.add_argument_group("tune", "Parameter tuning arguments")
    tune_group.add_argument(
        "--params",
        type=str,
        default=None,
        help="Path to parameter file (overrides config parameter_source)",
    )
    tune_group.add_argument(
        "--param-source",
        choices=["fixed", "tuned", "optuna"],
        default=None,
        help="Parameter source: fixed, tuned, or optuna (overrides config)",
    )
    tune_group.add_argument(
        "--tune-trials",
        type=int,
        default=None,
        help="Number of Optuna trials (overrides config, use with --mode tune or tune-test)",
    )
    tune_group.add_argument(
        "--tune-timeout",
        type=int,
        default=None,
        help="Whole-study Optuna timeout in seconds (overrides tune.timeout)",
    )
    tune_group.add_argument(
        "--tune-trial-timeout",
        type=int,
        default=None,
        help="Per-trial tuning timeout in seconds (overrides tune.trial_timeout)",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Config overrides in key=value format (e.g., data.dataloader.batch_size=8)",
    )

    return parser.parse_args(argv)


def _default_train_output_base(config_path: Path) -> str:
    """Return the default train-mode output base derived from the YAML stem.

    Train-mode runtime layers ``<timestamp>/checkpoints`` on top of this
    value (see ``training.lightning.runtime.setup_run_directory``).
    """
    return f"outputs/{config_path.stem}"


def setup_config(args) -> Config:
    """Load, merge, validate, and return the runtime config for the requested mode."""
    from ..config.hardware import get_accelerator_device_count, resolve_runtime_resource_sentinels

    logger.info("Loading config: %s", args.config)
    cfg = load_config(args.config)

    config_path = Path(args.config)

    if args.overrides:
        logger.info("Applying %d CLI overrides", len(args.overrides))
        cfg = update_from_cli(cfg, args.overrides)

    cfg = resolve_default_profiles(cfg, mode=args.mode)

    # Re-apply CLI overrides after stage resolution: pre-resolution lets
    # `default.X` / `<mode>.X` overrides propagate into top-level X via the
    # stage merge, while post-resolution ensures any top-level CLI override
    # wins over the YAML-explicit `default.X` value that would otherwise
    # clobber it.
    if args.overrides:
        cfg = update_from_cli(cfg, args.overrides)

    cfg = resolve_data_paths(cfg)

    # Resolve top-level save_path after profile/stage resolution so
    # default-stage merges cannot overwrite the YAML-stem default.
    if not cfg.save_path:
        cfg.save_path = _default_train_output_base(config_path)
    else:
        cfg.save_path = str(Path(cfg.save_path))

    # Train mode does not run inference, so cfg.inference.save_path is left
    # empty. Test/tune modes with --checkpoint receive their save_path from
    # configure_checkpoint_output_paths. The remaining case is the decode-only
    # / no-checkpoint test/tune flow (e.g. cfg.decoding.load_prediction_path
    # is set); give it a deterministic YAML-stem default so decoded outputs
    # and evaluation reports do not silently fall back to cwd or to the
    # input prediction's parent dir.
    if args.mode != "train" and not getattr(cfg.inference, "save_path", None):
        cfg.inference.save_path = _default_train_output_base(config_path)

    if cfg.tune is not None:
        if args.tune_trials is not None:
            logger.info("Overriding tune.n_trials: %s -> %s", cfg.tune.n_trials, args.tune_trials)
            cfg.tune.n_trials = args.tune_trials

        if args.tune_timeout is not None:
            logger.info("Overriding tune.timeout: %s -> %s", cfg.tune.timeout, args.tune_timeout)
            cfg.tune.timeout = args.tune_timeout

        if args.tune_trial_timeout is not None:
            logger.info(
                "Overriding tune.trial_timeout: %s -> %s",
                cfg.tune.trial_timeout,
                args.tune_trial_timeout,
            )
            cfg.tune.trial_timeout = args.tune_trial_timeout
    elif any(
        value is not None
        for value in (args.tune_trials, args.tune_timeout, args.tune_trial_timeout)
    ):
        logger.warning("Ignoring --tune-* CLI overrides because the config has no tune section")

    if args.reset_max_epochs is not None:
        logger.info(
            "Overriding max_epochs: %s -> %s",
            cfg.optimization.max_epochs,
            args.reset_max_epochs,
        )
        cfg.optimization.max_epochs = args.reset_max_epochs

    if args.external_prefix is not None and args.checkpoint:
        logger.info("Loading external weights from checkpoint with prefix %r", args.external_prefix)
        cfg.model.external_weights_path = args.checkpoint
        cfg.model.external_weights_key_prefix = args.external_prefix

    if args.fast_dev_run:
        fast_dev_num_gpus = min(
            1,
            get_accelerator_device_count(getattr(cfg.system, "accelerator", "auto")),
        )
        logger.info("Fast-dev-run mode: Overriding config for debugging")
        logger.info("   - num_gpus: %s -> %s", cfg.system.num_gpus, fast_dev_num_gpus)
        logger.info(
            "   - num_workers: %s -> 0 (avoid multiprocessing in debug mode)",
            cfg.system.num_workers,
        )
        logger.info(
            "   - batch_size: Controlled by PyTorch Lightning (--fast-dev-run=%s)",
            args.fast_dev_run,
        )
        logger.info("   - input patch: 64^3 for lightweight debug")
        logger.info("   - MedNeXt size: S for lightweight debug")
        cfg.system.num_gpus = fast_dev_num_gpus
        cfg.system.num_workers = 0
        cfg.model.input_size = [64, 64, 64]
        cfg.model.output_size = [64, 64, 64]
        cfg.data.dataloader.patch_size = [64, 64, 64]
        cfg.model.mednext.size = "S"

    cfg = resolve_runtime_resource_sentinels(cfg, print_results=True)

    if cfg.system.accelerator == "cpu":
        if cfg.system.num_gpus > 0:
            logger.info("No accelerator available, setting num_gpus=0")
            cfg.system.num_gpus = 0
        if cfg.system.num_workers > 0:
            logger.info("CPU mode: setting num_workers=0 to avoid dataloader crashes")
            cfg.system.num_workers = 0

    if getattr(args, "nnunet_preprocess", False):
        logger.info("Enabling nnU-Net preprocessing from CLI flag")
        cfg.data.nnunet_preprocessing.enabled = True

    logger.info("Validating configuration...")
    validate_config(cfg)
    validate_runtime_coherence(cfg)

    if getattr(args, "debug_config", False):
        logger.info("\n========================")
        logger.info("RESOLVED CONFIG (DEBUG)")
        logger.info("========================")
        print_config(cfg, resolve=True)

    return cfg


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI options, resolve config, and dispatch the requested runtime mode."""
    args = parse_args(argv)

    from ..utils.torch_safe_globals import register_torch_safe_globals
    from .dispatch import dispatch_runtime, prepare_cli_args, suppress_nonzero_rank_stdout

    suppress_nonzero_rank_stdout()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    register_torch_safe_globals()

    prepare_cli_args(args)

    mode_labels = {
        "train": "Training",
        "test": "Testing",
        "tune": "Parameter Tuning",
        "tune-test": "Parameter Tuning + Testing",
    }
    mode_label = mode_labels.get(args.mode, args.mode.capitalize())
    print("\n" + "=" * 60)
    print(f"PyTorch Connectomics | {mode_label}")
    print("=" * 60)
    cfg = setup_config(args)

    dispatch_runtime(args, cfg)


def main_demo(argv: Sequence[str] | None = None) -> None:
    """Run the quick minimal demo (``pytc-demo`` console script)."""
    extra_args = list(sys.argv[1:] if argv is None else argv)
    main(["--demo", *extra_args])


__all__ = ["main", "main_demo", "parse_args", "setup_config"]
