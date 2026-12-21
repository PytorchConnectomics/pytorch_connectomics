"""Lightning module base that hosts an attached test runner; it holds no network."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Union

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from pytorch_lightning.utilities.types import STEP_OUTPUT

from ...config import Config
from ...metrics.metrics_seg import (
    AdaptedRandError,
    BinaryOverlap,
    InstanceAccuracy,
    InstanceAccuracySimple,
    VariationOfInformation,
)
from ...utils import resolve_configured_output_head


class RunnerHostModule(pl.LightningModule):
    """Config accessors, test aggregators and test hooks driven by an attached test runner.

    ``ConnectomicsModule`` adds the network, losses and train/val steps. A subclass with
    nothing added runs the test loop over predictions that already exist on disk.
    """

    def __init__(self, cfg: Union[Config, DictConfig]):
        super().__init__()
        self.cfg = cfg

        # Test/decode/evaluate orchestration, attached by connectomics.runtime.test_runner.
        self._test_runner = None

        # Test metrics (initialized lazily during test mode if specified in config)
        self.test_jaccard = None
        self.test_dice = None
        self.test_accuracy = None
        self.test_adapted_rand = None
        self.test_voi = None
        self.test_instance_accuracy = None
        self.test_instance_accuracy_detail = None

    def _get_runtime_inference_config(self):
        """Return merged runtime inference config (resolved before module construction)."""
        inference_cfg = getattr(self.cfg, "inference", None)
        if inference_cfg is None:
            raise ValueError("Missing runtime cfg.inference configuration")
        return inference_cfg

    def _get_test_evaluation_config(self):
        """Return merged runtime evaluation config."""
        return getattr(self.cfg, "evaluation", None)

    def _is_test_evaluation_enabled(self) -> bool:
        """Return whether test-time metric computation is enabled."""
        evaluation_config = self._get_test_evaluation_config()
        if evaluation_config is None:
            return False

        return bool(self._cfg_value(evaluation_config, "enabled", False))

    @staticmethod
    def _cfg_value(cfg_obj: Any, key: str, default: Any = None) -> Any:
        """Unified dict/attribute config accessor (delegates to shared utility)."""
        from ...utils.config_access import cfg_get

        return cfg_get(cfg_obj, key, default)

    @classmethod
    def _cfg_float(cls, cfg_obj: Any, key: str, default: float) -> float:
        """Unified float accessor for dict/attribute config objects."""
        value = cls._cfg_value(cfg_obj, key, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            warnings.warn(
                f"Config key '{key}' value {value!r} cannot be converted to float, "
                f"using default {default}",
                stacklevel=2,
            )
            return float(default)

    def _resolve_named_output_channels(self, *, purpose: str) -> Optional[int]:
        model_heads = getattr(self.cfg.model, "heads", None) or {}
        if not model_heads:
            return None

        selected_head = resolve_configured_output_head(
            self.cfg,
            purpose=purpose,
            allow_none=True,
        )
        if selected_head is None or selected_head not in model_heads:
            return None
        return int(self._cfg_value(model_heads[selected_head], "out_channels", 0))

    def _create_metrics(
        self,
        prefix: str,
        metrics: list,
        num_classes: int,
        use_binary: bool,
        instance_iou_threshold: float = 0.5,
    ):
        """Create and attach the test aggregators (``prefix`` is ``test_``)."""
        # Evaluation binarizes the decoded volume and counts voxels in numpy.
        for name in ("jaccard", "dice", "accuracy"):
            if name in metrics:
                setattr(self, f"{prefix}{name}", BinaryOverlap(name).to(self.device))
        if "adapted_rand" in metrics:
            setattr(self, f"{prefix}adapted_rand", AdaptedRandError().to(self.device))
        if "voi" in metrics:
            setattr(self, f"{prefix}voi", VariationOfInformation().to(self.device))
        if "instance_accuracy" in metrics:
            setattr(
                self,
                f"{prefix}instance_accuracy",
                InstanceAccuracy(
                    thresh=instance_iou_threshold,
                    criterion="iou",
                ).to(self.device),
            )
        if "instance_accuracy_detail" in metrics:
            setattr(
                self,
                f"{prefix}instance_accuracy_detail",
                InstanceAccuracySimple(
                    thresh=instance_iou_threshold,
                    criterion="iou",
                ).to(self.device),
            )

    def _require_test_runner(self):
        if self._test_runner is None:
            raise RuntimeError(
                f"{type(self).__name__} has no test runner: call "
                "connectomics.runtime.test_runner.attach_test_runner(module) before testing."
            )
        return self._test_runner

    def on_test_start(self):
        self._require_test_runner().on_test_start(self)

    def on_test_epoch_end(self) -> None:
        self._require_test_runner().on_test_epoch_end(self)

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> STEP_OUTPUT:
        return self._require_test_runner().test_step(self, batch, batch_idx)


__all__ = ["RunnerHostModule"]
