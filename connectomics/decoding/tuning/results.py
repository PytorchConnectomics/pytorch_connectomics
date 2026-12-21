"""Result reporting and best-parameter persistence for ``OptunaDecodingTuner``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omegaconf import OmegaConf

from .search_space import TunerSearchSpaceMixin

if TYPE_CHECKING:
    import optuna

logger = logging.getLogger(__name__)


class TunerResultsMixin(TunerSearchSpaceMixin):
    """Methods of ``OptunaDecodingTuner`` that log and save the best trial."""

    best_params_path: Path | None
    tune_cfg: Any
    decoder_fn_name: str

    def _print_results(self, study: optuna.Study):
        """Log optimization results."""
        best_trial = study.best_trial
        best_prec = best_trial.user_attrs.get("precision", None)
        best_rec = best_trial.user_attrs.get("recall", None)

        lines = [
            f"OPTIMIZATION COMPLETE | {len(study.trials)} trials",
            f"Best trial: #{best_trial.number} | ARE: {study.best_value:.4f}",
        ]
        if best_prec is not None:
            lines.append(f"  Precision: {best_prec:.4f}")
        if best_rec is not None:
            lines.append(f"  Recall:    {best_rec:.4f}")

        per_vol_are = best_trial.user_attrs.get("per_vol_are", None)
        per_vol_prec = best_trial.user_attrs.get("per_vol_precision", None)
        per_vol_rec = best_trial.user_attrs.get("per_vol_recall", None)
        if per_vol_are:
            lines.append(f"  Per-volume ARE:  [{' '.join(f'{v:.3f}' for v in per_vol_are)}]")
        if per_vol_prec:
            lines.append(f"  Per-volume Prec: [{' '.join(f'{v:.3f}' for v in per_vol_prec)}]")
        if per_vol_rec:
            lines.append(f"  Per-volume Rec:  [{' '.join(f'{v:.3f}' for v in per_vol_rec)}]")

        best_decoding_params = self._reconstruct_decoding_params(study.best_params)

        self._inject_batch_best_params(best_decoding_params, best_trial)

        lines.append("  Params:")
        for key, value in best_decoding_params.items():
            lines.append(f"    {key}: {value}")

        if getattr(self.param_space_cfg, "postprocessing", None) and getattr(
            self.param_space_cfg.postprocessing, "enabled", False
        ):
            best_postproc_params = self._reconstruct_postproc_params(study.best_params)
            if best_postproc_params:
                lines.append("  Post-processing params:")
                for key, value in best_postproc_params.items():
                    lines.append(f"    {key}: {value}")

        logger.info("\n".join(lines))

    def _best_params_file(self) -> Path:
        """Return where the best parameters are written; raise when nothing says where."""
        if self.best_params_path is not None:
            return Path(self.best_params_path)
        if not self.tune_cfg.save_path:
            raise ValueError(
                "No output location for tuning results. Set tune.save_path "
                "(or the tuner's best_params_path)."
            )
        return Path(self.tune_cfg.save_path) / "best_params.yaml"

    def _save_results(self, study: optuna.Study):
        """Save optimization results to disk."""
        # Save best parameters
        best_params_file = self._best_params_file()
        best_params_file.parent.mkdir(parents=True, exist_ok=True)
        best_decoding_params = self._reconstruct_decoding_params(study.best_params)
        best_postproc_params = self._reconstruct_postproc_params(study.best_params)

        best_trial = study.best_trial
        self._inject_batch_best_params(best_decoding_params, best_trial)

        # Create YAML content
        params_dict = {
            "best_trial": best_trial.number,
            "best_value": float(study.best_value),
            "best_precision": float(best_trial.user_attrs.get("precision", 0.0)),
            "best_recall": float(best_trial.user_attrs.get("recall", 0.0)),
            "metric": self.tune_cfg.optimization.single_objective.metric,
            "decoding_function": self.decoder_fn_name,
            "decoding_params": best_decoding_params,
        }

        # Add per-volume metrics if available
        per_vol_are = best_trial.user_attrs.get("per_vol_are", None)
        per_vol_prec = best_trial.user_attrs.get("per_vol_precision", None)
        per_vol_rec = best_trial.user_attrs.get("per_vol_recall", None)
        if per_vol_are:
            params_dict["per_volume_are"] = [float(v) for v in per_vol_are]
        if per_vol_prec:
            params_dict["per_volume_precision"] = [float(v) for v in per_vol_prec]
        if per_vol_rec:
            params_dict["per_volume_recall"] = [float(v) for v in per_vol_rec]

        if best_postproc_params:
            params_dict["postprocessing_params"] = best_postproc_params

        # Save as YAML
        with open(best_params_file, "w") as f:
            OmegaConf.save(params_dict, f)

        logger.info("Best parameters saved to: %s", best_params_file)

        # Save study if requested
        if self.tune_cfg.save_study:
            resolved = getattr(self, "_resolved_storage", None)
            if resolved:
                logger.info("Study persisted to database: %s", resolved)
            else:
                logger.warning(
                    "save_study=True but no storage configured and output_dir "
                    "not set — study not persisted to database"
                )
