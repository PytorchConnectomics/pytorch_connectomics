"""
Optuna-based hyperparameter tuning for decoding/post-processing parameters.

This module provides automated parameter optimization for instance segmentation
post-processing, particularly for watershed-based decoding with binary, contour,
and distance predictions.

Usage:
    from connectomics.decoding.tuning.optuna_tuner import OptunaDecodingTuner

    tuner = OptunaDecodingTuner(cfg, predictions, ground_truth)
    study = tuner.optimize()
    best_params = study.best_params
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import h5py
import numpy as np
from omegaconf import DictConfig, OmegaConf

try:
    import optuna
    from optuna.pruners import HyperbandPruner, MedianPruner
    from optuna.samplers import CmaEsSampler, GridSampler, RandomSampler, TPESampler

    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

from ...utils.config_access import cfg_get as _cfg_value
from ..registry import get_decoder
from .results import TunerResultsMixin
from .trial_eval import _bad_objective_value, _execute_trial_payload
from .worker_ipc import TrialEvaluationTimeoutError, _run_trial_payload_with_timeout

logger = logging.getLogger(__name__)

__all__ = [
    "OptunaDecodingTuner",
]


def _expand_tuning_paths(path_or_pattern: Any, *, field_name: str) -> list[str]:
    """Expand string/list path inputs used by the tuning loader."""
    import glob

    if path_or_pattern is None:
        return []

    if isinstance(path_or_pattern, (str, Path)):
        pattern = str(path_or_pattern)
        if "*" in pattern or "?" in pattern:
            return sorted(glob.glob(pattern))
        return [pattern]

    if isinstance(path_or_pattern, list):
        expanded: list[str] = []
        for entry in path_or_pattern:
            expanded.extend(_expand_tuning_paths(entry, field_name=field_name))
        return expanded

    raise TypeError(f"{field_name} must be string or list, got {type(path_or_pattern)}")


def _print_best_params_yaml(best_params_file: Path) -> None:
    """Print the current best-params YAML to stdout for interactive tune runs."""
    try:
        best_params = OmegaConf.load(best_params_file)
        yaml_text = OmegaConf.to_yaml(best_params).rstrip()
    except Exception:
        yaml_text = best_params_file.read_text().rstrip()

    logger.info("%s", "=" * 80)
    logger.info("BEST PARAMETERS | %s", best_params_file)
    logger.info("%s", "=" * 80)
    if yaml_text:
        logger.info("%s", yaml_text)
    else:
        logger.info("[empty]")


def _expand_glob_or_list(value: Any) -> list[str]:
    """Expand a path / glob pattern / list-of-paths into a sorted list."""
    from glob import glob

    if isinstance(value, list):
        return list(value)
    text = str(value)
    if "*" in text or "?" in text:
        matches = sorted(glob(text))
        if not matches:
            raise FileNotFoundError(f"No files found matching pattern: {text}")
        return matches
    return [text]


def _resolve_nerl_num_workers(value: int) -> int:
    """Resolve ``nerl_num_workers``: ``-1`` means use all available CPUs."""
    if value < 0:
        return max(1, mp.cpu_count())
    return max(1, value)


class OptunaDecodingTuner(TunerResultsMixin):
    """
    Optuna-based parameter tuner for decoding/post-processing.

    This class handles automated hyperparameter optimization for instance
    segmentation post-processing, supporting:
    - Binary + Contour + Distance watershed decoding
    - Post-processing (small instance removal)
    - Single and multi-objective optimization
    - Flexible parameter search spaces with tuple support

    Args:
        cfg: OmegaConf configuration with tune and tune.parameter_space sections
        predictions: Model predictions (C, D, H, W) or path to .h5 file
        ground_truth: Ground truth labels (D, H, W) or path to .h5 file
        mask: Optional foreground mask (D, H, W) or path to .h5 file

    Example:
        >>> tuner = OptunaDecodingTuner(cfg, predictions, ground_truth)
        >>> study = tuner.optimize()
        >>> print(f"Best adapted_rand: {study.best_value:.4f}")
        >>> print(f"Best params: {study.best_params}")
    """

    def __init__(
        self,
        cfg: DictConfig,
        predictions: Union[np.ndarray, List[np.ndarray], str, Path],
        ground_truth: Union[np.ndarray, List[np.ndarray], str, Path],
        mask: Optional[Union[np.ndarray, List[np.ndarray], str, Path]] = None,
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna not available. Install with: pip install optuna")

        self.cfg = cfg

        # Load data — supports lists of arrays for per-volume evaluation
        if isinstance(predictions, list):
            # Multi-volume mode: evaluate each volume independently and average
            self.predictions_list = predictions
            self.ground_truth_list = (
                ground_truth
                if isinstance(ground_truth, list)
                else [self._load_data(ground_truth, "ground_truth")]
            )
            self.mask_list = (
                mask
                if isinstance(mask, list)
                else (
                    [self._load_data(mask, "mask")] * len(self.predictions_list)
                    if mask is not None
                    else None
                )
            )
            self.multi_volume = True
            logger.info("Multi-volume mode: %d volumes", len(self.predictions_list))
        else:
            # Single-volume mode
            if isinstance(ground_truth, list):
                raise ValueError("Single-volume predictions require a single ground_truth value")
            if isinstance(mask, list):
                raise ValueError("Single-volume predictions require a single mask value")
            loaded_pred = self._load_data(predictions, "predictions")
            loaded_gt = self._load_data(ground_truth, "ground_truth")
            loaded_mask = self._load_data(mask, "mask") if mask is not None else None
            self.predictions_list = [loaded_pred]
            self.ground_truth_list = [loaded_gt]
            self.mask_list = [loaded_mask] if loaded_mask is not None else None
            self.multi_volume = False

        # Validate data shapes
        self._validate_data()

        # Extract tune-only optimization config through local handles.
        tune_cfg = getattr(cfg, "tune", None)
        if tune_cfg is None:
            raise ValueError("Missing tune configuration required for Optuna tuning")
        self.tune_cfg: Any = tune_cfg
        # Output files. The runner sets these to its checkpoint-aware names; standalone
        # use falls back to plain names under ``tune.save_path``.
        self.best_params_path: Optional[Path] = None
        self.study_db_path: Optional[Path] = None

        param_space_cfg = getattr(self.tune_cfg, "parameter_space", None)
        if param_space_cfg is None:
            raise ValueError("Missing tune.parameter_space configuration for Optuna tuning")
        self.param_space_cfg: Any = param_space_cfg

        self._nerl_context = self._build_nerl_context()

        # Resolve decoder function from registry
        self.decoder_fn_name = self.param_space_cfg.decoding.function_name
        self.decoder_fn = get_decoder(self.decoder_fn_name)

        # Initialize trial counter
        self.trial_count = 0

        # Batch threshold optimisation: when the decoder supports multi-
        # threshold evaluation in a single call (watershed + region-graph
        # computed once), we enumerate all threshold candidates and sweep
        # them in one decoder invocation per trial.
        #
        # Supported decoders:
        #   - decode_abiss  (param: ws_merge_threshold → cli_args batch)
        #   - decode_waterz (param: thresholds → return_all_thresholds)
        self._abiss_batch_enabled = False
        self._abiss_all_merge_thresholds: list[float] = []
        self._waterz_batch_enabled = False
        self._waterz_all_thresholds: list[float] = []

        if self.decoder_fn_name == "decode_abiss":
            mt_cfg = None
            if (
                hasattr(self.param_space_cfg, "decoding")
                and self.param_space_cfg.decoding.parameters
            ):
                mt_cfg = self.param_space_cfg.decoding.parameters.get("ws_merge_threshold", None)
            if mt_cfg is not None:
                lo, hi = mt_cfg.range
                step = mt_cfg.step
                if step:
                    self._abiss_all_merge_thresholds = [
                        round(lo + i * step, 10) for i in range(int(round((hi - lo) / step)) + 1)
                    ]
                else:
                    self._abiss_all_merge_thresholds = [round(lo, 10), round(hi, 10)]
                self._abiss_batch_enabled = True
                logger.info(
                    "ABISS batch mode: will sweep %d merge thresholds per ABISS call: %s",
                    len(self._abiss_all_merge_thresholds),
                    self._abiss_all_merge_thresholds,
                )

        if self.decoder_fn_name == "decode_waterz":
            thr_cfg = None
            if (
                hasattr(self.param_space_cfg, "decoding")
                and self.param_space_cfg.decoding.parameters
            ):
                thr_cfg = self.param_space_cfg.decoding.parameters.get("thresholds", None)
            if thr_cfg is not None:
                lo, hi = thr_cfg.range
                step = thr_cfg.step
                if step:
                    self._waterz_all_thresholds = [
                        round(lo + i * step, 10) for i in range(int(round((hi - lo) / step)) + 1)
                    ]
                else:
                    self._waterz_all_thresholds = [round(lo, 10), round(hi, 10)]
                self._waterz_batch_enabled = True
                logger.info(
                    "Waterz batch mode: will sweep %d thresholds per waterz call: %s",
                    len(self._waterz_all_thresholds),
                    self._waterz_all_thresholds,
                )

    def _build_nerl_context(self) -> Optional[Dict[str, Any]]:
        """Resolve skeleton/evaluation_cfg required for NERL-driven tuning."""
        if self.tune_cfg.optimization.single_objective.metric != "nerl":
            return None

        tune_data_cfg = getattr(self.tune_cfg, "data", None)
        tune_val_cfg = getattr(tune_data_cfg, "val", None)
        skeleton_value = getattr(tune_val_cfg, "skeleton", None)
        if skeleton_value is None:
            test_data_cfg = getattr(getattr(self.cfg, "data", None), "test", None)
            skeleton_value = getattr(test_data_cfg, "skeleton", None)
        if skeleton_value is None:
            raise ValueError(
                "metric='nerl' requires tune.data.val.skeleton (or data.test.skeleton) "
                "to point at a skeleton .pkl / ERLGraph .npz."
            )
        skeleton_values = _expand_glob_or_list(skeleton_value)

        skeleton_mask_value = getattr(tune_val_cfg, "skeleton_mask", None)
        if skeleton_mask_value is None:
            test_data_cfg = getattr(getattr(self.cfg, "data", None), "test", None)
            skeleton_mask_value = getattr(test_data_cfg, "skeleton_mask", None)
        skeleton_mask_values = (
            _expand_glob_or_list(skeleton_mask_value) if skeleton_mask_value is not None else None
        )

        evaluation_cfg = getattr(self.cfg, "evaluation", None)
        resolution = getattr(tune_val_cfg, "resolution", None)
        if resolution is None:
            test_data_cfg = getattr(getattr(self.cfg, "data", None), "test", None)
            resolution = getattr(test_data_cfg, "resolution", None)

        from connectomics.metrics.nerl import NerlGraphOptions

        return {
            "skeleton_values": skeleton_values,
            "skeleton_mask_values": skeleton_mask_values,
            "resolution": resolution,
            "merge_threshold": int(_cfg_value(evaluation_cfg, "nerl_merge_threshold", 50)),
            "chunk_num": int(_cfg_value(evaluation_cfg, "nerl_chunk_num", 1)),
            "num_workers": _resolve_nerl_num_workers(
                int(_cfg_value(evaluation_cfg, "nerl_num_workers", -1))
            ),
            "graph_options": NerlGraphOptions(
                skeleton_id_attribute=_cfg_value(
                    evaluation_cfg,
                    "nerl_skeleton_id_attribute",
                    "id",
                ),
                skeleton_position_attribute=_cfg_value(
                    evaluation_cfg,
                    "nerl_skeleton_position_attribute",
                    "index_position",
                ),
                skeleton_edge_length_attribute=_cfg_value(
                    evaluation_cfg,
                    "nerl_skeleton_edge_length_attribute",
                    "edge_length",
                ),
                skeleton_position_order=_cfg_value(
                    evaluation_cfg,
                    "nerl_skeleton_position_order",
                    "xyz",
                ),
                prediction_position_order=_cfg_value(
                    evaluation_cfg,
                    "nerl_prediction_position_order",
                    None,
                ),
            ),
        }

    def _get_trial_timeout_seconds(self) -> float | None:
        """Return the configured per-trial timeout in seconds, if enabled."""
        timeout = getattr(self.tune_cfg, "trial_timeout", None)
        if timeout is None:
            return None

        timeout_value = float(timeout)
        if timeout_value <= 0:
            return None
        return timeout_value

    def _execute_evaluation(self, evaluation_kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run trial evaluation inline or in a timeout-capable child process."""
        timeout_sec = self._get_trial_timeout_seconds()
        if timeout_sec is None:
            return _execute_trial_payload(evaluation_kind, payload)
        return _run_trial_payload_with_timeout(
            evaluation_kind,
            payload,
            timeout_sec=timeout_sec,
        )

    def _handle_timed_out_trial(
        self,
        trial: optuna.Trial,
        *,
        evaluation_kind: str,
        params: Dict[str, Any],
        direction: str,
    ) -> float:
        """Record timeout metadata and return the worst objective value."""
        timeout_sec = self._get_trial_timeout_seconds()
        trial.set_user_attr("timed_out", True)
        trial.set_user_attr("timeout_stage", evaluation_kind)
        if timeout_sec is not None:
            trial.set_user_attr("trial_timeout", timeout_sec)

        logger.warning(
            "Trial %d timed out after %.1fs during %s evaluation: params=%s",
            self.trial_count,
            timeout_sec or 0.0,
            evaluation_kind,
            params,
        )
        return _bad_objective_value(direction)

    def _load_data(self, data: np.ndarray | str | Path, name: str) -> np.ndarray:
        """Load data from array or HDF5 file."""
        if isinstance(data, np.ndarray):
            return data

        # Load from file
        path = Path(data)
        if not path.exists():
            raise FileNotFoundError(f"{name} file not found: {path}")

        with h5py.File(path, "r") as f:
            # Try common HDF5 dataset names
            for key in ["main", "data", "volume", "image", "label"]:
                if key in f:
                    return f[key][:]

            # Use first dataset
            first_key = list(f.keys())[0]
            warnings.warn(
                f"Using first dataset '{first_key}' from {path}. Available keys: {list(f.keys())}",
                stacklevel=2,
            )
            return f[first_key][:]

    def _validate_data(self):
        """Validate data shapes and types for each volume in the list."""
        for i in range(len(self.predictions_list)):
            pred = self.predictions_list[i]
            gt = self.ground_truth_list[i]

            # Handle 2D predictions: (C, H, W) → (C, 1, H, W)
            if pred.ndim == 3:
                expanded_shape = pred.shape[:1] + (1,) + pred.shape[1:]
                logger.info(
                    "Volume %d: 2D data detected, expanding predictions: %s -> %s",
                    i,
                    pred.shape,
                    expanded_shape,
                )
                pred = pred[:, np.newaxis, :, :]
                self.predictions_list[i] = pred

            if pred.ndim != 4:
                raise ValueError(
                    f"Volume {i}: Predictions should be 4D (C, D, H, W), got shape {pred.shape}"
                )

            # Handle 2D ground truth: (H, W) → (1, H, W)
            if gt.ndim == 2:
                expanded_shape = (1,) + gt.shape
                logger.info(
                    "Volume %d: 2D ground truth detected, expanding: %s -> %s",
                    i,
                    gt.shape,
                    expanded_shape,
                )
                gt = gt[np.newaxis, :, :]
                self.ground_truth_list[i] = gt

            if gt.ndim != 3:
                raise ValueError(
                    f"Volume {i}: Ground truth should be 3D (D, H, W), got shape {gt.shape}"
                )

            # Check spatial dimensions match
            if pred.shape[1:] != gt.shape:
                raise ValueError(
                    f"Volume {i}: Spatial dimensions mismatch: "
                    f"predictions {pred.shape[1:]} vs ground_truth {gt.shape}"
                )

            # Handle mask if provided
            if self.mask_list is not None:
                mask = self.mask_list[i]
                if mask is not None:
                    if mask.ndim == 2:
                        logger.info(
                            "Volume %d: 2D mask detected, expanding: %s -> %s",
                            i,
                            mask.shape,
                            (1,) + mask.shape,
                        )
                        mask = mask[np.newaxis, :, :]
                        self.mask_list[i] = mask

                    if mask.shape != gt.shape:
                        raise ValueError(
                            f"Volume {i}: Mask shape {mask.shape} doesn't match "
                            f"ground truth shape {gt.shape}"
                        )

    def optimize(self) -> optuna.Study:
        """
        Run Optuna optimization.

        Returns:
            Optuna study object with optimization results
        """
        # Create sampler
        sampler = self._create_sampler()

        # Create pruner
        pruner = self._create_pruner()

        # Get optimization direction
        direction = self._get_optimization_direction()

        # Fail before the study runs, not after, when its result has nowhere to go.
        self._best_params_file()

        # Resolve storage: auto-generate SQLite path when save_study=True
        storage = self.tune_cfg.storage
        if not storage and self.tune_cfg.save_study:
            output_dir = self.tune_cfg.save_path
            db_path = self.study_db_path or (
                Path(output_dir) / f"{self.tune_cfg.study_name}.db" if output_dir else None
            )
            if db_path is not None:
                storage = f"sqlite:///{db_path}"
                logger.info("Auto-generated study storage: %s", storage)
        if storage and storage.startswith("sqlite:///"):
            db_path = storage.replace("sqlite:///", "")
            db_dir = Path(db_path).parent
            db_dir.mkdir(parents=True, exist_ok=True)
        self._resolved_storage = storage

        # Create or load study
        study = optuna.create_study(
            study_name=self.tune_cfg.study_name,
            storage=storage,
            load_if_exists=self.tune_cfg.load_if_exists,
            sampler=sampler,
            pruner=pruner,
            direction=direction,
        )

        # Fail orphan RUNNING trials inherited from a previous process (e.g.
        # SLURM TIMEOUT mid-trial). GridSampler treats RUNNING trials as
        # already-taken, so their grid points would be skipped forever unless
        # we release them here.
        if self.tune_cfg.load_if_exists:
            for trial in study.get_trials(
                deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)
            ):
                study._storage.set_trial_state_values(trial._trial_id, optuna.trial.TrialState.FAIL)
                logger.info(
                    "Released orphan RUNNING trial #%d (params=%s) as FAIL so its "
                    "grid point can be re-sampled.",
                    trial.number,
                    trial.params,
                )

        # Seed the first trial with known-good defaults so TPE has a strong
        # baseline from the start instead of wasting early trials on random configs.
        default_params = self._build_default_trial_params()
        if default_params:
            study.enqueue_trial(default_params)
            logger.info("Seeded first trial with default parameters: %s", default_params)

        # Run optimization
        n_trials = self.tune_cfg.n_trials
        timeout = self.tune_cfg.timeout

        metric = self.tune_cfg.optimization.single_objective.metric
        trial_timeout = self._get_trial_timeout_seconds()
        if timeout is not None and trial_timeout is None:
            logger.warning(
                "tune.timeout=%s limits the whole Optuna study, not one trial. "
                "Long WaterZ runs will still block unless tune.trial_timeout is set.",
                timeout,
            )
        logger.info(
            "Starting Optuna optimization: %s | Trials: %s | Metric: %s | "
            "Direction: %s | Trial timeout: %s",
            self.tune_cfg.study_name,
            n_trials,
            metric,
            direction,
            f"{trial_timeout:g}s" if trial_timeout is not None else "disabled",
        )

        study.optimize(
            self._objective,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=self.tune_cfg.logging.show_progress_bar,
        )

        if not np.isfinite(float(study.best_value)):
            raise RuntimeError(
                "Tuning completed without a finite objective value. "
                "Check decoder failures, trial timeouts, and metric inputs before reusing results."
            )

        # Print results
        self._print_results(study)

        # Save results
        self._save_results(study)

        return study

    def _create_sampler(self) -> optuna.samplers.BaseSampler:
        """Create Optuna sampler from config."""
        sampler_cfg = self.tune_cfg.sampler
        sampler_name = sampler_cfg.name
        sampler_kwargs = sampler_cfg.kwargs

        # Convert OmegaConf to dict
        if isinstance(sampler_kwargs, DictConfig):
            sampler_kwargs = OmegaConf.to_container(sampler_kwargs, resolve=True)

        if sampler_name == "TPE":
            return TPESampler(**sampler_kwargs)
        elif sampler_name == "CmaEs":
            return CmaEsSampler(**sampler_kwargs)
        elif sampler_name == "Random":
            return RandomSampler(**sampler_kwargs)
        elif sampler_name == "Grid":
            return GridSampler(**sampler_kwargs)
        else:
            raise ValueError(f"Unknown sampler: {sampler_name}")

    def _create_pruner(self) -> Optional[optuna.pruners.BasePruner]:
        """Create Optuna pruner from config."""
        pruner_cfg = self.tune_cfg.pruner

        if pruner_cfg is None or not pruner_cfg.enabled:
            return None

        pruner_name = pruner_cfg.name
        pruner_kwargs = pruner_cfg.kwargs

        # Convert OmegaConf to dict
        if isinstance(pruner_kwargs, DictConfig):
            pruner_kwargs = OmegaConf.to_container(pruner_kwargs, resolve=True)

        if pruner_name == "Median":
            return MedianPruner(**pruner_kwargs)
        elif pruner_name == "Hyperband":
            return HyperbandPruner(**pruner_kwargs)
        else:
            warnings.warn(f"Unknown pruner: {pruner_name}, using None", stacklevel=2)
            return None

    def _get_optimization_direction(self) -> str:
        """Get optimization direction from config."""
        opt_cfg = self.tune_cfg.optimization

        if opt_cfg.mode == "single":
            return opt_cfg.single_objective.direction
        else:
            raise NotImplementedError("Multi-objective optimization not yet implemented")

    # ------------------------------------------------------------------
    # ABISS batch merge-threshold sweep
    # ------------------------------------------------------------------

    def _abiss_batch_objective(
        self,
        trial: optuna.Trial,
        decoding_params: Dict[str, Any],
        postproc_params: Optional[Dict[str, Any]],
    ) -> float:
        """Inner sweep of merge thresholds for a single ABISS call.

        Runs the C++ binary once with *all* merge threshold candidates
        (watershed + region-graph computed once), evaluates each resulting
        segmentation, and reports the best metric to Optuna.
        """
        metric_name = self.tune_cfg.optimization.single_objective.metric
        direction = self._get_optimization_direction()
        bad_value = _bad_objective_value(direction)

        # Build batch decoding params: replace single merge threshold with list.
        batch_params: Dict[str, Any] = {}
        for k, v in decoding_params.items():
            batch_params[k] = dict(v) if isinstance(v, dict) else v
        batch_cli = dict(batch_params.get("cli_args", {}))
        batch_cli.pop("ws_merge_threshold", None)
        batch_cli["ws_merge_thresholds"] = self._abiss_all_merge_thresholds
        batch_params["cli_args"] = batch_cli

        payload = {
            "decoder_fn_name": self.decoder_fn_name,
            "predictions_list": self.predictions_list,
            "ground_truth_list": self.ground_truth_list,
            "mask_list": self.mask_list,
            "batch_params": batch_params,
            "postproc_params": postproc_params,
            "metric_name": metric_name,
            "nerl_context": self._nerl_context,
            "direction": direction,
            "candidate_values": self._abiss_all_merge_thresholds,
        }
        try:
            result = self._execute_evaluation("abiss_batch", payload)
        except TrialEvaluationTimeoutError:
            return self._handle_timed_out_trial(
                trial,
                evaluation_kind="abiss_batch",
                params=batch_params,
                direction=direction,
            )
        except Exception:
            logger.error(
                "Trial %d ABISS batch failed: params=%s\n%s",
                self.trial_count,
                batch_params,
                traceback.format_exc(),
            )
            return bad_value

        best_mt = float(result["best_candidate"])
        best_avg = float(result["best_metric"])
        avg_prec = float(result["avg_precision"])
        avg_rec = float(result["avg_recall"])

        trial.set_user_attr("precision", avg_prec)
        trial.set_user_attr("recall", avg_rec)
        trial.set_user_attr("best_ws_merge_threshold", best_mt)
        trial.set_user_attr("per_vol_are", result["per_vol_are"])
        trial.set_user_attr("per_vol_precision", result["per_vol_precision"])
        trial.set_user_attr("per_vol_recall", result["per_vol_recall"])

        # Store per-threshold metrics for analysis.
        for mt_val, avg_metric in result["per_candidate_metric"].items():
            trial.set_user_attr(f"are_mt_{mt_val}", float(avg_metric))

        if self.tune_cfg.logging.verbose:
            mt_summary = " | ".join(
                f"mt={mt:.2f}:{float(avg_metric):.4f}"
                for mt, avg_metric in result["per_candidate_metric"].items()
            )
            logger.info(
                "Trial %3d: best ARE=%.4f (mt=%.2f) Prec=%.4f Rec=%.4f | %s",
                self.trial_count,
                best_avg,
                best_mt,
                avg_prec,
                avg_rec,
                mt_summary,
            )

        return best_avg

    # ------------------------------------------------------------------
    # Waterz batch threshold sweep
    # ------------------------------------------------------------------

    def _waterz_batch_objective(
        self,
        trial: optuna.Trial,
        decoding_params: Dict[str, Any],
        postproc_params: Optional[Dict[str, Any]],
    ) -> float:
        """Sweep all threshold candidates in a single waterz call.

        Waterz performs watershed + region-graph extraction once, then
        incrementally merges for each threshold — so N thresholds are
        nearly as fast as one.
        """
        metric_name = self.tune_cfg.optimization.single_objective.metric
        direction = self._get_optimization_direction()
        bad_value = _bad_objective_value(direction)

        # Replace single threshold with full list + return_all_thresholds.
        batch_params = dict(decoding_params)
        batch_params["thresholds"] = self._waterz_all_thresholds
        batch_params["return_all_thresholds"] = True

        payload = {
            "decoder_fn_name": self.decoder_fn_name,
            "predictions_list": self.predictions_list,
            "ground_truth_list": self.ground_truth_list,
            "mask_list": self.mask_list,
            "batch_params": batch_params,
            "postproc_params": postproc_params,
            "metric_name": metric_name,
            "nerl_context": self._nerl_context,
            "direction": direction,
            "candidate_values": self._waterz_all_thresholds,
        }
        try:
            result = self._execute_evaluation("waterz_batch", payload)
        except TrialEvaluationTimeoutError:
            return self._handle_timed_out_trial(
                trial,
                evaluation_kind="waterz_batch",
                params=batch_params,
                direction=direction,
            )
        except Exception:
            logger.error(
                "Trial %d waterz batch failed: params=%s\n%s",
                self.trial_count,
                batch_params,
                traceback.format_exc(),
            )
            return bad_value

        best_thr = float(result["best_candidate"])
        best_avg = float(result["best_metric"])
        avg_prec = float(result["avg_precision"])
        avg_rec = float(result["avg_recall"])

        trial.set_user_attr("precision", avg_prec)
        trial.set_user_attr("recall", avg_rec)
        trial.set_user_attr("best_threshold", best_thr)
        trial.set_user_attr("per_vol_are", result["per_vol_are"])
        trial.set_user_attr("per_vol_precision", result["per_vol_precision"])
        trial.set_user_attr("per_vol_recall", result["per_vol_recall"])

        # Store per-threshold metrics for analysis.
        for thr_val, avg_metric in result["per_candidate_metric"].items():
            trial.set_user_attr(f"are_thr_{thr_val}", float(avg_metric))

        if self.tune_cfg.logging.verbose:
            thr_summary = " | ".join(
                f"t={thr:.2f}:{float(avg_metric):.4f}"
                for thr, avg_metric in result["per_candidate_metric"].items()
            )
            logger.info(
                "Trial %3d: best ARE=%.4f (thr=%.2f) Prec=%.4f Rec=%.4f | %s",
                self.trial_count,
                best_avg,
                best_thr,
                avg_prec,
                avg_rec,
                thr_summary,
            )

        return best_avg

    def _objective(self, trial: optuna.Trial) -> float:
        """
        Objective function for Optuna optimization.

        Evaluates each volume independently to avoid instance ID collisions
        from concatenating unrelated volumes, then averages the metric.

        Args:
            trial: Optuna trial object

        Returns:
            Metric value to optimize (averaged over all volumes)
        """
        self.trial_count += 1

        # Sample parameters (ws_merge_threshold skipped when batch enabled)
        params = self._sample_parameters(trial)

        # Reconstruct decoding parameters from sampled values
        decoding_params = self._reconstruct_decoding_params(params)

        # Reconstruct post-processing parameters if enabled
        postproc_params = None
        if (
            hasattr(self.param_space_cfg, "postprocessing")
            and self.param_space_cfg.postprocessing.enabled
        ):
            postproc_params = self._reconstruct_postproc_params(params)

        # ABISS batch: sweep all merge thresholds in a single binary call.
        if self._abiss_batch_enabled:
            return self._abiss_batch_objective(trial, decoding_params, postproc_params)

        # Waterz batch: sweep all thresholds in a single waterz call
        # (watershed + region-graph computed once, incremental merging).
        if self._waterz_batch_enabled:
            return self._waterz_batch_objective(trial, decoding_params, postproc_params)

        metric_name = self.tune_cfg.optimization.single_objective.metric
        direction = self._get_optimization_direction()
        bad_value = _bad_objective_value(direction)

        payload = {
            "decoder_fn_name": self.decoder_fn_name,
            "predictions_list": self.predictions_list,
            "ground_truth_list": self.ground_truth_list,
            "mask_list": self.mask_list,
            "decoding_params": decoding_params,
            "postproc_params": postproc_params,
            "metric_name": metric_name,
            "nerl_context": self._nerl_context,
        }
        try:
            result = self._execute_evaluation("standard", payload)
        except TrialEvaluationTimeoutError:
            return self._handle_timed_out_trial(
                trial,
                evaluation_kind="standard",
                params=decoding_params,
                direction=direction,
            )
        except Exception:
            logger.error(
                "Trial %d failed during evaluation: params=%s postproc=%s\n%s",
                self.trial_count,
                decoding_params,
                postproc_params,
                traceback.format_exc(),
            )
            return bad_value

        avg_metric = float(result["avg_metric"])
        avg_precision = float(result["avg_precision"])
        avg_recall = float(result["avg_recall"])

        # Log progress with precision and recall
        if self.tune_cfg.logging.verbose:
            per_vol_are = " ".join(f"{v:.3f}" for v in result["per_vol_are"])
            per_vol_prec = " ".join(f"{v:.3f}" for v in result["per_vol_precision"])
            per_vol_rec = " ".join(f"{v:.3f}" for v in result["per_vol_recall"])
            logger.info(
                "Trial %3d: ARE=%.4f Prec=%.4f Rec=%.4f (per-vol ARE: [%s] Prec: [%s] Rec: [%s])",
                self.trial_count,
                avg_metric,
                avg_precision,
                avg_recall,
                per_vol_are,
                per_vol_prec,
                per_vol_rec,
            )

        # Store precision/recall as user attributes for later analysis
        trial.set_user_attr("precision", avg_precision)
        trial.set_user_attr("recall", avg_recall)
        trial.set_user_attr("per_vol_are", result["per_vol_are"])
        trial.set_user_attr("per_vol_precision", result["per_vol_precision"])
        trial.set_user_attr("per_vol_recall", result["per_vol_recall"])

        return avg_metric
