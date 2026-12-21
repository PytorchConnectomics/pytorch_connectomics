"""Search-space sampling and parameter reconstruction for ``OptunaDecodingTuner``."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    import optuna


class TunerSearchSpaceMixin:
    """Methods of ``OptunaDecodingTuner`` that sample and rebuild parameters."""

    param_space_cfg: Any
    _waterz_batch_enabled: bool
    _abiss_batch_enabled: bool

    @staticmethod
    def _suggest_param(trial: optuna.Trial, name: str, cfg: Any) -> Any:
        """Suggest a single parameter from its config spec."""
        param_type = cfg.type
        if param_type == "float":
            return trial.suggest_float(
                name,
                cfg.range[0],
                cfg.range[1],
                step=cfg.step,
                log=cfg.log,
            )
        elif param_type == "int":
            return trial.suggest_int(
                name,
                cfg.range[0],
                cfg.range[1],
                step=1 if cfg.step is None else int(cfg.step),
                log=cfg.log,
            )
        elif param_type == "categorical":
            return trial.suggest_categorical(name, cfg.choices)
        else:
            raise ValueError(f"Unknown parameter type: {param_type}")

    def _sample_parameters(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Sample parameters from search space."""
        params = {}

        # Sample decoding parameters
        if hasattr(self.param_space_cfg, "decoding") and self.param_space_cfg.decoding.parameters:
            for name, cfg in self.param_space_cfg.decoding.parameters.items():
                # When batch mode is active, the threshold parameter is
                # swept internally (not sampled by Optuna).
                if self._abiss_batch_enabled and name == "ws_merge_threshold":
                    continue
                if self._waterz_batch_enabled and name == "thresholds":
                    continue
                params[name] = self._suggest_param(trial, name, cfg)

        # Sample post-processing parameters
        if (
            hasattr(self.param_space_cfg, "postprocessing")
            and self.param_space_cfg.postprocessing.enabled
        ):
            for name, cfg in self.param_space_cfg.postprocessing.parameters.items():
                params[name] = self._suggest_param(trial, name, cfg)

        return params

    def _build_default_trial_params(self) -> Optional[Dict[str, Any]]:
        """Build a param dict from config defaults to seed the first Optuna trial.

        Maps ``parameter_space.decoding.defaults`` (and postprocessing defaults)
        back to the flat Optuna parameter names used by ``_suggest_param``.
        """
        params: Dict[str, Any] = {}

        # --- decoding defaults ---
        decoding_cfg = getattr(self.param_space_cfg, "decoding", None)
        defaults = getattr(decoding_cfg, "defaults", None) if decoding_cfg else None
        param_defs = getattr(decoding_cfg, "parameters", None) if decoding_cfg else None

        if defaults and param_defs:
            for name, pcfg in param_defs.items():
                if self._abiss_batch_enabled and name == "ws_merge_threshold":
                    continue
                if self._waterz_batch_enabled and name == "thresholds":
                    continue
                val = self._lookup_default(defaults, name, pcfg)
                if val is not None:
                    params[name] = val

        # --- postprocessing defaults ---
        postproc_cfg = getattr(self.param_space_cfg, "postprocessing", None)
        if postproc_cfg and getattr(postproc_cfg, "enabled", False):
            pp_defaults = getattr(postproc_cfg, "defaults", None)
            pp_params = getattr(postproc_cfg, "parameters", None)
            if pp_defaults and pp_params:
                for name, pcfg in pp_params.items():
                    val = self._lookup_default(pp_defaults, name, pcfg)
                    if val is not None:
                        params[name] = val

        return params if params else None

    @staticmethod
    def _lookup_default(defaults: Any, name: str, pcfg: Any) -> Any:
        """Resolve a single default value from the defaults block.

        Handles three layouts:
        - ``nest_under``: ``defaults.<nest_under>.<name>``
        - ``param_group`` + ``tuple_index``: ``defaults.<param_group>[tuple_index]``
        - direct: ``defaults.<name>``
        """
        # nested (e.g. cli_args.ws_high_threshold)
        nest_under = pcfg.nest_under
        if nest_under:
            nested = (
                getattr(defaults, nest_under, None)
                if not isinstance(defaults, dict)
                else defaults.get(nest_under)
            )
            if nested is not None:
                val = (
                    nested.get(name, None)
                    if isinstance(nested, dict)
                    else getattr(nested, name, None)
                )
                if val is not None:
                    return val

        # tuple param (e.g. binary_threshold[0])
        param_group = pcfg.param_group
        tuple_index = pcfg.tuple_index
        if param_group is not None and tuple_index is not None:
            group_val = (
                getattr(defaults, param_group, None)
                if not isinstance(defaults, dict)
                else defaults.get(param_group)
            )
            if isinstance(group_val, (list, tuple)) and int(tuple_index) < len(group_val):
                return group_val[int(tuple_index)]

        # direct
        val = (
            getattr(defaults, name, None) if not isinstance(defaults, dict) else defaults.get(name)
        )
        return val

    def _reconstruct_decoding_params(self, sampled_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Reconstruct decoding function parameters from sampled values.

        Handles:
        - Tuple parameters via ``param_group`` / ``tuple_index`` fields.
        - Nested dict parameters via ``nest_under`` field (e.g. ``cli_args``
          for ``decode_abiss``).

        Args:
            sampled_params: Dictionary of sampled parameter values

        Returns:
            Dictionary of parameters ready for decoding function
        """
        decoding_defaults = self.param_space_cfg.decoding.defaults
        # Deep-copy defaults so nested dicts (like cli_args) are independent.
        decoding_params: Dict[str, Any] = {}
        for k, v in decoding_defaults.items():
            decoding_params[k] = dict(v) if isinstance(v, dict) else v

        # Group tuple parameters
        tuple_params: Dict[str, Dict[int, Any]] = defaultdict(dict)
        scalar_params: Dict[str, Any] = {}
        nested_params: Dict[str, Dict[str, Any]] = defaultdict(dict)

        # Collect postprocessing parameter names to skip them
        postproc_param_names = set()
        if (
            hasattr(self.param_space_cfg, "postprocessing")
            and self.param_space_cfg.postprocessing.enabled
        ):
            postproc_param_names = set(self.param_space_cfg.postprocessing.parameters.keys())

        for param_name, value in sampled_params.items():
            # Skip post-processing parameters
            if param_name in postproc_param_names:
                continue

            # Check parameter config for grouping hints
            param_cfg = self.param_space_cfg.decoding.parameters.get(param_name)

            if param_cfg is not None and param_cfg.param_group is not None:
                # Part of a tuple parameter
                group_name = param_cfg.param_group
                tuple_index = param_cfg.tuple_index
                tuple_params[group_name][tuple_index] = value
            elif param_cfg is not None and param_cfg.nest_under is not None:
                # Nested under a dict key (e.g. cli_args for decode_abiss)
                nest_key = param_cfg.nest_under
                nested_params[nest_key][param_name] = value
            else:
                # Scalar parameter
                scalar_params[param_name] = value

        # Reconstruct tuples
        for group_name, indexed_values in tuple_params.items():
            sorted_items = sorted(indexed_values.items())
            tuple_values = tuple(val for idx, val in sorted_items)
            decoding_params[group_name] = tuple_values

        # Add scalar parameters
        decoding_params.update(scalar_params)

        # Merge nested parameters into their target dicts
        for nest_key, nested_vals in nested_params.items():
            if nest_key in decoding_params and isinstance(decoding_params[nest_key], dict):
                decoding_params[nest_key].update(nested_vals)
            else:
                decoding_params[nest_key] = nested_vals

        return decoding_params

    def _reconstruct_postproc_params(self, sampled_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Reconstruct post-processing parameters from sampled values.

        Args:
            sampled_params: Dictionary of sampled parameter values

        Returns:
            Dictionary of parameters for post-processing
        """
        if (
            not hasattr(self.param_space_cfg, "postprocessing")
            or not self.param_space_cfg.postprocessing.enabled
        ):
            return {}

        postproc_defaults = self.param_space_cfg.postprocessing.defaults
        postproc_params = dict(postproc_defaults)  # Start with defaults

        # Update with sampled parameters
        for param_name in self.param_space_cfg.postprocessing.parameters.keys():
            if param_name in sampled_params:
                postproc_params[param_name] = sampled_params[param_name]

        return postproc_params

    @staticmethod
    def _inject_batch_best_params(
        decoding_params: Dict[str, Any], best_trial: optuna.trial.FrozenTrial
    ) -> None:
        """Restore inner-sweep parameters that are stored as trial attributes."""
        best_ws_mt = best_trial.user_attrs.get("best_ws_merge_threshold", None)
        if best_ws_mt is not None:
            cli = decoding_params.get("cli_args", {})
            cli["ws_merge_threshold"] = best_ws_mt
            decoding_params["cli_args"] = cli

        best_threshold = best_trial.user_attrs.get("best_threshold", None)
        if best_threshold is not None:
            decoding_params["thresholds"] = best_threshold
