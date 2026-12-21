"""
PyTorch Lightning module for PyTorch Connectomics.

This module implements the Lightning interface with:
- OmegaConf configuration
- MONAI native models
- Modern loss functions
- Automatic distributed training, mixed precision, checkpointing

The implementation delegates to specialized modules:
- connectomics.training.losses: Loss orchestration and weighting (PyTorch-only)
- connectomics.runtime.test_runner: test/decode/evaluate orchestration, attached to the test hooks
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torchmetrics
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.trainer.states import TrainerFn
from pytorch_lightning.utilities.types import STEP_OUTPUT

from connectomics.utils.monai_compat import MetaTensor

# Import existing components
from ...config import Config
from ...config.schema.monitor import validate_nan_check_interval
from ...models import build_model
from ...models.losses import create_loss, get_loss_metadata_for_module
from ...models.memory_format import apply_channels_last_3d, to_channels_last_3d_if_5d
from ...utils import (
    resolve_channel_range,
    resolve_configured_output_head,
    resolve_head_target_slice,
    select_output_tensor,
)

# Import training/inference components
from ..losses import LossOrchestrator, build_loss_weighter, infer_num_loss_tasks_from_config
from ..model_weights import load_external_weights
from ..optimization import build_lr_scheduler, build_optimizer
from .callbacks import load_ema_state_dict
from .runner_host import RunnerHostModule

logger = logging.getLogger(__name__)


class ConnectomicsModule(RunnerHostModule):
    """
    PyTorch Lightning module for connectomics tasks.

    This module provides automatic training features including:
    - Distributed training
    - Mixed precision
    - Gradient accumulation
    - Checkpointing
    - Logging
    - Learning rate scheduling

    Args:
        cfg: Config object or OmegaConf DictConfig
        model: Optional pre-built model (if None, builds from config)
    """

    def __init__(
        self,
        cfg: Union[Config, DictConfig],
        model: Optional[nn.Module] = None,
        skip_loss: bool = False,
    ):
        super().__init__(cfg)
        self.save_hyperparameters(ignore=["cfg", "model"])

        # Build model
        self.model = model if model is not None else self._build_model(cfg)
        self._model_compiled: bool = False
        self.channels_last_3d = bool(getattr(cfg.model, "channels_last_3d", False))
        logging_cfg = getattr(getattr(cfg, "monitor", None), "logging", None)
        self.detailed_losses = getattr(logging_cfg, "detailed_losses", True)
        self._accum_step_count = 0
        self._deferred_nonfinite: torch.Tensor | None = None

        self.loss_functions: nn.ModuleList
        self.loss_weights: List[float]
        self.loss_metadata: List[Any]
        self.loss_weighter: Optional[nn.Module]
        self.loss_orchestrator: Optional[LossOrchestrator]

        # Prediction does not need training losses, balancing parameters or augmentation.
        if skip_loss:
            self.loss_functions = nn.ModuleList()
            self.loss_weights = []
            self.loss_metadata = []
            self.loss_weighter = None
            self.enable_nan_detection = False
            self.debug_on_nan = False
            self.loss_orchestrator = None
        else:
            self._init_losses(cfg)

        self.val_jaccard = None
        self.val_dice = None
        self.val_accuracy = None
        self._val_metrics_initialized = False

        # Prediction saving state
        self._prediction_save_counter = 0

        # Optional GPU-first native augmentation backend (data.augmentation.backend='native')
        self._native_gpu_augment: Optional[Any] = None
        self._native_aug_rng: Optional[Any] = None
        self._pending_native_aug_ckpt: Optional[Dict[str, Any]] = None
        self._batch_augmented_in_transfer: bool = False
        if not skip_loss:
            from ...data.augmentation.native_adapter import (
                build_native_gpu_pipeline,
                is_native_augmentation_backend,
            )

            if is_native_augmentation_backend(cfg):
                from ...augment import make_rng

                self._native_gpu_augment = build_native_gpu_pipeline(cfg)
                seed = getattr(getattr(cfg, "system", None), "seed", None)
                self._native_aug_rng = make_rng(seed)

    def _init_losses(self, cfg):
        """Initialize loss functions, weights, and orchestrator."""
        # Build loss functions
        self.loss_functions = self._build_losses(cfg)
        self.loss_weights = self._extract_loss_weights(cfg)
        self.loss_metadata = [
            get_loss_metadata_for_module(loss_fn) for loss_fn in self.loss_functions
        ]

        # Build adaptive loss weighter (for multi-task learning)
        num_tasks = infer_num_loss_tasks_from_config(cfg)
        self.loss_weighter = build_loss_weighter(cfg, num_tasks, model=self.model)

        # Enable inline NaN detection
        nan_cfg = getattr(getattr(cfg, "monitor", None), "nan_detection", None)
        self.nan_check_every_n_steps = getattr(nan_cfg, "check_every_n_steps", 1)
        validate_nan_check_interval(self.nan_check_every_n_steps)
        self.enable_nan_detection = getattr(nan_cfg, "enabled", True)
        self.debug_on_nan = getattr(nan_cfg, "debug_on_nan", True)

        # Initialize specialized handlers
        self.loss_orchestrator = LossOrchestrator(
            cfg=cfg,
            loss_functions=self.loss_functions,
            loss_weights=self.loss_weights,
            enable_nan_detection=self.enable_nan_detection,
            debug_on_nan=self.debug_on_nan,
            loss_weighter=self.loss_weighter,
            loss_metadata=self.loss_metadata,
        )

    def _build_model(self, cfg) -> nn.Module:
        """Build model from configuration."""
        model = build_model(cfg)
        external_weights_path = getattr(cfg.model, "external_weights_path", None)
        if external_weights_path:
            logger.info(f"Loading external weights from: {external_weights_path}")
            model = load_external_weights(model, cfg)
        return model

    @staticmethod
    def _get_losses_list(cfg) -> list:
        """Return the unified losses list from config, with defaults."""
        loss_cfg = getattr(cfg.model, "loss", None)
        losses = getattr(loss_cfg, "losses", None)
        if losses is not None:
            return list(losses)
        # Default: DiceLoss + BCEWithLogitsLoss applied to all channels
        return [
            {"function": "DiceLoss", "weight": 1.0},
            {"function": "BCEWithLogitsLoss", "weight": 1.0},
        ]

    def _build_losses(self, cfg) -> nn.ModuleList:
        """Build loss functions from unified losses configuration."""
        losses_list = self._get_losses_list(cfg)
        result = nn.ModuleList()
        for entry in losses_list:
            fn_name = entry["function"]
            kwargs = dict(entry.get("kwargs", {}))
            if fn_name == "WeightedBCEWithLogitsLoss":
                raw_pos_weight = entry.get("pos_weight", None)
                if raw_pos_weight is not None and not isinstance(raw_pos_weight, str):
                    kwargs["pos_weight"] = float(raw_pos_weight)
            result.append(create_loss(fn_name, **kwargs))
        return result

    def _extract_loss_weights(self, cfg) -> list:
        """Extract per-loss weights from unified losses configuration."""
        losses_list = self._get_losses_list(cfg)
        return [float(entry.get("weight", 1.0)) for entry in losses_list]

    def configure_model(self) -> None:
        if self.channels_last_3d:
            apply_channels_last_3d(self.model)
        self._maybe_compile_model()

    def _maybe_compile_model(self) -> None:
        if not self.cfg.model.compile or self._model_compiled:
            return
        from pytorch_lightning.accelerators import CUDAAccelerator

        if self.device.type != "cuda" and not (
            self._trainer is not None and isinstance(self._trainer.accelerator, CUDAAccelerator)
        ):
            if self.cfg.model.mednext_depthwise_impl == "shift_sum":
                raise ValueError("shift_sum requires CUDA compilation")
            logger.warning("model.compile requires CUDA; skipping compilation")
            return
        if not hasattr(nn.Module, "compile"):
            raise RuntimeError("model.compile requires torch.nn.Module.compile")
        kwargs = {}
        if self.cfg.model.compile_mode is not None:
            kwargs["mode"] = self.cfg.model.compile_mode
        self.model.compile(**kwargs)
        self._model_compiled = True

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ) -> None:
        # Lightning's MixedPrecision refuses clipping for fused optimizers even under bf16, where
        # there is no GradScaler and gradients are already unscaled; clip those directly.
        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        if gradient_clip_val and optimizer.defaults.get("fused") and scaler is None:
            params = [p for group in optimizer.param_groups for p in group["params"]]
            if gradient_clip_algorithm == "value":
                torch.nn.utils.clip_grad_value_(params, gradient_clip_val)
            else:
                torch.nn.utils.clip_grad_norm_(params, gradient_clip_val)
            return
        self.clip_gradients(optimizer, gradient_clip_val, gradient_clip_algorithm)

    @staticmethod
    def _plain_batch(batch):
        return {
            key: value.as_tensor() if isinstance(value, MetaTensor) else value
            for key, value in batch.items()
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Lightning forward pass that delegates to the underlying model.

        This is required so Lightning can execute the module during training/inference.
        """
        return self.model(to_channels_last_3d_if_5d(x, self.channels_last_3d))

    @staticmethod
    def _serialize_rng_state(rng: Any) -> Dict[str, Any]:
        """Convert NumPy Generator state to weights_only-safe Python primitives."""

        def _to_prim(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return {"__ndarray__": True, "dtype": str(obj.dtype), "data": obj.tolist()}
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, dict):
                return {str(k): _to_prim(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_to_prim(v) for v in obj]
            return obj

        return _to_prim(rng.bit_generator.state)

    @staticmethod
    def _deserialize_rng_state(prim: Dict[str, Any]) -> Dict[str, Any]:
        """Restore NumPy Generator state from primitive checkpoint payload."""

        def _from_prim(obj: Any) -> Any:
            if isinstance(obj, dict):
                if obj.get("__ndarray__") is True:
                    return np.asarray(obj["data"], dtype=np.dtype(obj["dtype"]))
                return {k: _from_prim(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_from_prim(v) for v in obj]
            return obj

        return _from_prim(prim)

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Persist primitive PyTC metadata without embedding config objects."""
        hyper_parameters = checkpoint.get("hyper_parameters")
        if isinstance(hyper_parameters, dict):
            hyper_parameters.pop("cfg", None)
            hyper_parameters.pop("model", None)

        checkpoint["pytc_metadata"] = self._checkpoint_metadata()
        if self._native_aug_rng is not None:
            # Never run distributed collectives inside on_save_checkpoint (single-rank
            # SLURM SIGUSR1 or save_on_exception checkpoints would deadlock). Persist the
            # saving rank's state and derive distinct streams for other ranks on resume.
            rank = int(getattr(self, "global_rank", 0))
            world_size = int(getattr(self._trainer, "world_size", 1) if self._trainer else 1)
            local_state = self._serialize_rng_state(self._native_aug_rng)
            checkpoint["pytc_native_aug_rng_state"] = {
                "version": 2,
                "world_size": world_size,
                "global_step": int(checkpoint.get("global_step", getattr(self, "global_step", 0))),
                "by_rank": {str(rank): local_state},
            }

    def _restore_native_aug_rng(self, payload: Dict[str, Any]) -> None:
        """Restore this rank's native augmentation RNG stream from a checkpoint payload."""
        if self._native_aug_rng is None:
            return
        from ...augment import make_rng

        base_seed = getattr(getattr(self.cfg, "system", None), "seed", None)
        rank = int(getattr(self, "global_rank", 0))
        by_rank = payload.get("by_rank")
        if isinstance(by_rank, dict) and str(rank) in by_rank:
            self._native_aug_rng.bit_generator.state = self._deserialize_rng_state(
                by_rank[str(rank)]
            )
            return
        if "bit_generator" in payload and rank == 0:
            self._native_aug_rng.bit_generator.state = self._deserialize_rng_state(payload)
            return
        # World size changed or rank not present in checkpoint: derive a deterministic,
        # rank-distinct stream (or fresh entropy when unseeded) rather than duplicating rank 0.
        if base_seed is None:
            self._native_aug_rng = make_rng(None)
            return
        step_salt = int(payload.get("global_step", 0)) + 1
        seed = int(base_seed) + 1009 * rank + 100003 * step_salt
        self._native_aug_rng = make_rng(seed)

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Select inference weights before Lightning restores the model state."""
        if self._native_aug_rng is not None and "pytc_native_aug_rng_state" in checkpoint:
            payload = checkpoint["pytc_native_aug_rng_state"]
            if isinstance(payload, dict):
                self._pending_native_aug_ckpt = payload
                self._restore_native_aug_rng(payload)
        source = self.cfg.inference.checkpoint_weights
        if source not in {"raw", "ema"}:
            raise ValueError("inference.checkpoint_weights must be 'raw' or 'ema'")
        if self._trainer is not None and self._trainer.state.fn == TrainerFn.FITTING:
            source = "raw"
        self._loaded_checkpoint_weights = source
        if source == "raw":
            logger.info("Loading raw checkpoint weights")
            return

        ema_state = load_ema_state_dict(checkpoint)
        if ema_state is None:
            raise ValueError(
                "inference.checkpoint_weights=ema requested, but the checkpoint has no "
                "saved EMA state. Select raw explicitly to evaluate its training weights."
            )
        expected = self.model.state_dict()
        if set(ema_state) != set(expected):
            raise RuntimeError(
                "Checkpoint EMA state does not match the model: "
                f"missing={sorted(set(expected) - set(ema_state))}, "
                f"unexpected={sorted(set(ema_state) - set(expected))}"
            )
        for name, tensor in ema_state.items():
            if not isinstance(tensor, torch.Tensor) or tensor.shape != expected[name].shape:
                raise RuntimeError(f"Checkpoint EMA tensor {name!r} does not match the model shape")

        checkpoint["state_dict"] = {
            **{k: v for k, v in checkpoint["state_dict"].items() if not k.startswith("model.")},
            **{f"model.{name}": tensor for name, tensor in ema_state.items()},
        }
        logger.info("Loading saved EMA checkpoint weights (%d tensors)", len(ema_state))

    def _checkpoint_metadata(self) -> Dict[str, Any]:
        metadata = {
            "format_version": 1,
            "config_embedded": False,
            "config_hash": self._checkpoint_config_hash(self.cfg),
        }

        arch_cfg = getattr(getattr(self.cfg, "model", None), "arch", None)
        arch_type = getattr(arch_cfg, "type", None)
        if isinstance(arch_type, str):
            metadata["model_arch"] = arch_type

        return metadata

    @staticmethod
    def _checkpoint_config_hash(cfg: Union[Config, DictConfig]) -> Optional[str]:
        try:
            if isinstance(cfg, DictConfig):
                yaml_str = OmegaConf.to_yaml(cfg, resolve=True)
            else:
                yaml_str = OmegaConf.to_yaml(OmegaConf.structured(cfg), resolve=True)
            return hashlib.md5(yaml_str.encode()).hexdigest()[:8]
        except Exception:
            logger.debug("Unable to compute checkpoint config hash", exc_info=True)
            return None

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor], strict: bool = True):
        """Load checkpoint state with compatibility filtering for stale loss-function buffers."""
        if strict and isinstance(state_dict, dict):
            current_keys = set(self.state_dict().keys())
            ignored_prefixes: tuple[str, ...] = ("loss_functions.",)
            if self.loss_orchestrator is None:
                # Inference can load checkpoints trained with adaptive loss weighting.
                ignored_prefixes = ("loss_functions.", "loss_weighter.")
            dropped_keys = [
                key
                for key in state_dict.keys()
                if key not in current_keys and key.startswith(ignored_prefixes)
            ]
            if dropped_keys:
                state_dict = {
                    key: value for key, value in state_dict.items() if key not in dropped_keys
                }
                preview = ", ".join(dropped_keys[:3])
                if len(dropped_keys) > 3:
                    preview += f", ... (+{len(dropped_keys) - 3} more)"
                logger.info(f"Ignoring stale loss-function checkpoint key(s): {preview}")

        return super().load_state_dict(state_dict, strict=strict)

    def _require_loss_orchestrator(self) -> LossOrchestrator:
        if self.loss_orchestrator is None:
            raise RuntimeError("Loss orchestration is unavailable when skip_loss=True")
        return self.loss_orchestrator

    def _has_multiple_supervised_loss_tasks(self) -> bool:
        """Infer multi-task supervised setup from compiled explicit loss terms."""
        loss_orchestrator = self._require_loss_orchestrator()
        pred_target_terms = [
            term for term in loss_orchestrator.loss_term_specs if term.call_kind == "pred_target"
        ]
        return len(pred_target_terms) > 1

    @staticmethod
    def _slice_tensor_channels(
        tensor: torch.Tensor,
        channel_selector,
        *,
        context: str,
    ) -> torch.Tensor:
        start_idx, end_idx = resolve_channel_range(
            channel_selector,
            num_channels=int(tensor.shape[1]),
            context=context,
        )
        return tensor[:, start_idx:end_idx, ...]

    def _resolve_validation_target_slice(self, head_name: str):
        """Infer the supervised label slice corresponding to a named output head."""
        explicit_target_slice = resolve_head_target_slice(self.cfg, head_name)
        if explicit_target_slice is not None:
            return explicit_target_slice

        primary_head = getattr(self.cfg.model, "primary_head", None)
        matching_slices = []
        loss_orchestrator = self._require_loss_orchestrator()
        for term in loss_orchestrator.loss_term_specs:
            if term.call_kind != "pred_target":
                continue
            resolved_head = term.pred_head if term.pred_head is not None else primary_head
            if resolved_head == head_name:
                if term.target_slice not in matching_slices:
                    matching_slices.append(term.target_slice)

        if not matching_slices:
            raise ValueError(
                f"Validation metric computation could not find any pred_target loss term for "
                f"head '{head_name}'."
            )
        if len(matching_slices) > 1:
            raise ValueError(
                f"Validation metric computation found multiple target slices for head "
                f"'{head_name}': {matching_slices}. Configure a single supervised label slice "
                "for the evaluated head."
            )
        return matching_slices[0]

    @staticmethod
    def _prepare_metric_predictions(
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        prediction_threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize prediction/target tensors for torchmetrics consumption."""
        if int(prediction.shape[1]) == 1:
            if int(target.shape[1]) != 1:
                raise ValueError(
                    "Binary metric computation expects a single target channel, got "
                    f"{tuple(target.shape)}."
                )
            preds = (torch.sigmoid(prediction.squeeze(1)) > prediction_threshold).long()
            targets = target.squeeze(1).long()
            return preds, targets

        preds = torch.argmax(prediction, dim=1)
        if int(target.shape[1]) == 1:
            targets = target.squeeze(1).long()
        elif int(target.shape[1]) == int(prediction.shape[1]):
            targets = torch.argmax(target, dim=1).long()
        else:
            raise ValueError(
                "Multiclass metric computation requires either a single class-index target "
                "channel or the same number of one-hot channels as the prediction. "
                f"Got prediction.shape={tuple(prediction.shape)} and "
                f"target.shape={tuple(target.shape)}."
            )
        return preds, targets

    def _create_validation_overlap_metrics(
        self, prefix: str, metrics: list, num_classes: int, use_binary: bool
    ) -> None:
        if "jaccard" in metrics:
            setattr(
                self,
                f"{prefix}jaccard",
                (
                    torchmetrics.JaccardIndex(task="binary").to(self.device)
                    if use_binary
                    else torchmetrics.JaccardIndex(task="multiclass", num_classes=num_classes).to(
                        self.device
                    )
                ),
            )
        if "dice" in metrics:
            # torchmetrics removed top-level torchmetrics.Dice in v1.7+.
            # F1Score equals Dice (2*TP / (2*TP + FP + FN)) for binary and multiclass.
            setattr(
                self,
                f"{prefix}dice",
                (
                    torchmetrics.F1Score(task="binary").to(self.device)
                    if use_binary
                    else torchmetrics.F1Score(
                        task="multiclass", num_classes=num_classes, average="macro"
                    ).to(self.device)
                ),
            )
        if "accuracy" in metrics:
            setattr(
                self,
                f"{prefix}accuracy",
                (
                    torchmetrics.Accuracy(task="binary").to(self.device)
                    if use_binary
                    else torchmetrics.Accuracy(task="multiclass", num_classes=num_classes).to(
                        self.device
                    )
                ),
            )

    def _create_metrics(
        self,
        prefix: str,
        metrics: list,
        num_classes: int,
        use_binary: bool,
        instance_iou_threshold: float = 0.5,
    ):
        """Create and attach torchmetrics with the given prefix (test_ or val_)."""
        if prefix == "test_":
            super()._create_metrics(
                prefix, metrics, num_classes, use_binary, instance_iou_threshold
            )
        else:
            self._create_validation_overlap_metrics(prefix, metrics, num_classes, use_binary)

    def _setup_validation_metrics(self):
        """Initialize validation metrics once (avoid lazy init in validation loop)."""
        if self._val_metrics_initialized:
            return

        evaluation_config = self._get_test_evaluation_config()
        if evaluation_config is None:
            self._val_metrics_initialized = True
            return
        if not self._is_test_evaluation_enabled():
            self._val_metrics_initialized = True
            return
        metrics = self._cfg_value(evaluation_config, "metrics", None)
        if metrics is None:
            self._val_metrics_initialized = True
            return

        named_output_channels = self._resolve_named_output_channels(
            purpose="validation metric setup",
        )
        if named_output_channels is not None:
            num_classes = named_output_channels
            use_binary = num_classes == 1
        else:
            is_multi_task = self._has_multiple_supervised_loss_tasks()
            num_classes = (
                self.cfg.model.out_channels if hasattr(self.cfg.model, "out_channels") else 2
            )
            use_binary = is_multi_task or num_classes == 1
        self._create_metrics("val_", metrics, num_classes, use_binary)
        self._val_metrics_initialized = True

    def on_fit_start(self) -> None:
        if self._native_gpu_augment is not None:
            from ...augment import make_rng

            ckpt_payload = self._pending_native_aug_ckpt
            self._pending_native_aug_ckpt = None
            if ckpt_payload is not None and self._native_aug_rng is not None:
                self._restore_native_aug_rng(ckpt_payload)
                return

            base_seed = getattr(getattr(self.cfg, "system", None), "seed", None)
            rank = int(getattr(self, "global_rank", 0))
            seed = None if base_seed is None else int(base_seed) + 1009 * rank
            self._native_aug_rng = make_rng(seed)

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Apply GPU-first native augmentation on training batches before callbacks see them."""
        self._batch_augmented_in_transfer = False
        if (
            self._native_gpu_augment is not None
            and self._trainer is not None
            and bool(getattr(self._trainer, "training", False))
            and isinstance(batch, dict)
            and "image" in batch
        ):
            batch = self._native_gpu_augment.apply_gpu_batch(batch, rng=self._native_aug_rng)
            self._batch_augmented_in_transfer = True
        return batch

    def on_validation_start(self) -> None:
        """Called before validation starts."""
        self._setup_validation_metrics()

    def _compute_loss(
        self,
        outputs,
        labels: torch.Tensor,
        stage: str,
        mask: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        gt_seg: Optional[torch.Tensor] = None,
        sync_scalars: bool = True,
    ):
        """Compute loss handling both standard and deep supervision outputs."""
        loss_orchestrator = self._require_loss_orchestrator()
        is_deep_supervision = isinstance(outputs, dict) and any(
            k.startswith("ds_") for k in outputs.keys()
        )
        compute = (
            loss_orchestrator.compute_deep_supervision_loss
            if is_deep_supervision
            else loss_orchestrator.compute_standard_loss
        )
        deferred = None
        if stage == "train" and sync_scalars and self.enable_nan_detection:
            # Consume the pending flag in the same host transfer as this batch's metrics.
            deferred, self._deferred_nonfinite = self._deferred_nonfinite, None
        return compute(
            outputs,
            labels,
            stage=stage,
            mask=mask,
            target_mask=target_mask,
            gt_seg=gt_seg,
            sync_scalars=sync_scalars,
            deferred_nonfinite=deferred,
        )

    def _trainer_is_last_batch(self) -> bool:
        epoch_loop = getattr(getattr(self._trainer, "fit_loop", None), "epoch_loop", None)
        return bool(getattr(getattr(epoch_loop, "batch_progress", None), "is_last_batch", False))

    def _should_sync_losses(self, batch_idx: int) -> bool:
        accum = max(1, int(getattr(self._trainer, "accumulate_grad_batches", 1)))
        count = getattr(self._trainer, "num_training_batches", None)
        last = self._trainer_is_last_batch() or (
            isinstance(count, int) and count > 0 and batch_idx + 1 >= count
        )
        if not last and (batch_idx + 1) % accum:
            return False
        self._accum_step_count += 1
        return last or self._accum_step_count % self.nan_check_every_n_steps == 0

    def _flush_deferred_nonfinite(self) -> None:
        """Fallback for a late last-batch signal or a truncated epoch."""
        if self.enable_nan_detection and self._deferred_nonfinite is not None:
            pending, self._deferred_nonfinite = self._deferred_nonfinite, None
            if pending.item():
                raise ValueError("NaN/Inf detected during deferred training steps")

    def on_before_optimizer_step(self, optimizer) -> None:
        if self._trainer_is_last_batch():
            self._flush_deferred_nonfinite()

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> STEP_OUTPUT:
        """Training step with deep supervision support."""

        augmented_in_transfer = self._batch_augmented_in_transfer
        self._batch_augmented_in_transfer = False
        if self._native_gpu_augment is not None and not augmented_in_transfer:
            batch = self._native_gpu_augment.apply_gpu_batch(batch, rng=self._native_aug_rng)
        if self.cfg.model.compile:
            batch = self._plain_batch(batch)
        images = batch["image"]
        labels = batch["label"]
        raw_mask = batch.get("mask", None)
        # Binarize mask: (B, 1, D, H, W) float, 1 = valid, 0 = ignore
        mask = (raw_mask > 0).float() if raw_mask is not None else None
        target_mask = batch.get("label_mask", None)
        gt_seg = batch.get("gt_seg", None)

        # Forward pass
        outputs = self(images)

        sync_scalars = self._should_sync_losses(batch_idx)
        try:
            total_loss, loss_dict = self._compute_loss(
                outputs,
                labels,
                stage="train",
                mask=mask,
                target_mask=target_mask,
                gt_seg=gt_seg,
                sync_scalars=sync_scalars,
            )
        except ValueError:
            # The orchestrator's NaN dump sees only pred/target/mask, so an
            # input-borne NaN is indistinguishable from a model-borne one. Report
            # the batch here (costs nothing unless the run is already dying).
            n_nan = int(torch.isnan(images).sum())
            n_inf = int(torch.isinf(images).sum())
            finite = images[torch.isfinite(images)]
            logger.warning(
                f"Input image at step {self.global_step}: {n_nan} NaN + {n_inf} Inf "
                f"of {images.numel()}, finite range "
                + (
                    f"[{finite.min():.4f}, {finite.max():.4f}]"
                    if finite.numel()
                    else "[no finite elements]"
                )
            )
            raise

        if self.enable_nan_detection and not sync_scalars:
            flag = self._require_loss_orchestrator()._last_step_nonfinite
            if flag is not None:
                pending = self._deferred_nonfinite
                self._deferred_nonfinite = flag if pending is None else pending | flag

        if not self.detailed_losses:
            total = loss_dict.pop("train_loss_total")
            self.log(
                "train_loss_total",
                total,
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=False,
            )
            loss_dict = {f"{key}_epoch": value for key, value in loss_dict.items()}
        self.log_dict(
            loss_dict,
            on_step=self.detailed_losses,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=False,
        )

        return total_loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> STEP_OUTPUT:
        """Validation step with deep supervision support."""
        if self.cfg.model.compile:
            batch = self._plain_batch(batch)
        images = batch["image"]
        labels = batch["label"]
        raw_mask = batch.get("mask", None)
        mask = (raw_mask > 0).float() if raw_mask is not None else None
        target_mask = batch.get("label_mask", None)
        gt_seg = batch.get("gt_seg", None)

        # Forward pass
        outputs = self(images)

        # Compute loss using the loss orchestrator
        total_loss, loss_dict = self._compute_loss(
            outputs, labels, stage="val", mask=mask, target_mask=target_mask, gt_seg=gt_seg
        )

        # Compute evaluation metrics if enabled
        evaluation_cfg = self._get_test_evaluation_config()
        evaluation_enabled = bool(self._cfg_value(evaluation_cfg, "enabled", False))
        metrics = self._cfg_value(evaluation_cfg, "metrics", None)

        if evaluation_enabled and metrics is not None:
            requested_head = resolve_configured_output_head(
                self.cfg,
                purpose="validation metric computation",
                allow_none=True,
            )
            main_output, resolved_head = select_output_tensor(
                outputs,
                requested_head=requested_head,
                primary_head=getattr(self.cfg.model, "primary_head", None),
                purpose="validation metric computation",
            )

            is_multi_task = self._has_multiple_supervised_loss_tasks()
            evaluation_defaults = getattr(self.cfg, "evaluation", None)
            prediction_threshold = self._cfg_float(
                evaluation_cfg,
                "prediction_threshold",
                self._cfg_float(evaluation_defaults, "prediction_threshold", 0.5),
            )

            if resolved_head is not None:
                target_slice = self._resolve_validation_target_slice(resolved_head)
                target_tensor = (
                    labels
                    if target_slice is None
                    else self._slice_tensor_channels(
                        labels,
                        target_slice,
                        context=f"validation target slice for head '{resolved_head}'",
                    )
                )
                preds, targets = self._prepare_metric_predictions(
                    main_output,
                    target_tensor,
                    prediction_threshold=prediction_threshold,
                )
            elif is_multi_task:
                binary_output = main_output[:, 0:1, ...]
                binary_target = labels[:, 0:1, ...]
                preds = (torch.sigmoid(binary_output.squeeze(1)) > prediction_threshold).long()
                targets = binary_target.squeeze(1).long()
            elif main_output.shape[1] > 1:
                preds = torch.argmax(main_output, dim=1)
                targets = labels.squeeze(1).long()
            else:
                preds = (torch.sigmoid(main_output.squeeze(1)) > prediction_threshold).long()
                targets = labels.squeeze(1).long()

            if "jaccard" in metrics and self.val_jaccard is not None:
                self.val_jaccard(preds, targets)
                self.log(
                    "val_jaccard",
                    self.val_jaccard,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=True,
                )

            if "dice" in metrics and self.val_dice is not None:
                self.val_dice(preds, targets)
                self.log("val_dice", self.val_dice, on_step=False, on_epoch=True, prog_bar=True)

            if "accuracy" in metrics and self.val_accuracy is not None:
                self.val_accuracy(preds, targets)
                self.log(
                    "val_accuracy",
                    self.val_accuracy,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=True,
                )

        # Show only validation total loss on the progress bar.
        if "val_loss_total" in loss_dict:
            self.log(
                "val_loss",
                loss_dict["val_loss_total"],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                logger=False,
                sync_dist=True,
            )

        # Log full validation losses to logger at epoch granularity.
        self.log_dict(
            loss_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
            sync_dist=True,
        )

        return total_loss

    def transfer_batch_to_device(
        self, batch: Any, device: torch.device, dataloader_idx: int
    ) -> Any:
        """Keep large test/predict input volumes on CPU for MONAI sliding-window inference."""
        trainer = getattr(self, "_trainer", None)
        is_test_or_predict = bool(
            getattr(trainer, "testing", False) or getattr(trainer, "predicting", False)
        )
        inference_cfg = self._get_runtime_inference_config() if is_test_or_predict else None
        window_cfg = getattr(inference_cfg, "window", None)
        keep_input_on_cpu = bool(getattr(window_cfg, "keep_input_on_cpu", False))

        preserve_cpu_input = keep_input_on_cpu and is_test_or_predict and isinstance(batch, dict)

        def _preserve_cpu_value(value: Any) -> Any:
            if torch.is_tensor(value):
                return value
            if isinstance(value, list) and all(v is None or torch.is_tensor(v) for v in value):
                return list(value)
            if isinstance(value, tuple) and all(v is None or torch.is_tensor(v) for v in value):
                return list(value)
            return None

        preserved_cpu_items: Dict[str, Any] = {}
        batch_to_move: Any = batch
        if preserve_cpu_input:
            for key in ("image", "label", "mask"):
                if key in batch:
                    preserved = _preserve_cpu_value(batch[key])
                    if preserved is not None:
                        preserved_cpu_items[key] = preserved
            if preserved_cpu_items:
                batch_to_move = {k: v for k, v in batch.items() if k not in preserved_cpu_items}

        moved_batch = super().transfer_batch_to_device(batch_to_move, device, dataloader_idx)

        if preserved_cpu_items and isinstance(moved_batch, dict):
            moved_batch = dict(moved_batch)
            moved_batch.update(preserved_cpu_items)

        return moved_batch

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers."""
        # Optimize the full Lightning module so trainable auxiliaries such as
        # adaptive loss weighters are included alongside the base network.
        optimizer = build_optimizer(self.cfg, self)

        # Build scheduler if configured (check both cfg.scheduler and cfg.optimization.scheduler)
        has_scheduler = (hasattr(self.cfg, "scheduler") and self.cfg.scheduler is not None) or (
            hasattr(self.cfg, "optimization")
            and hasattr(self.cfg.optimization, "scheduler")
            and self.cfg.optimization.scheduler is not None
        )

        if has_scheduler:
            scheduler = build_lr_scheduler(self.cfg, optimizer)

            # Get scheduler interval from config (default: 'epoch')
            # Can be 'epoch' or 'step' to control when scheduler steps
            scheduler_interval = "epoch"  # default
            scheduler_frequency = 1  # default

            if hasattr(self.cfg, "optimization") and hasattr(self.cfg.optimization, "scheduler"):
                scheduler_interval = getattr(self.cfg.optimization.scheduler, "interval", "epoch")
                scheduler_frequency = getattr(self.cfg.optimization.scheduler, "frequency", 1)
            elif hasattr(self.cfg, "scheduler"):
                scheduler_interval = getattr(self.cfg.scheduler, "interval", "epoch")
                scheduler_frequency = getattr(self.cfg.scheduler, "frequency", 1)

            # Check if this is ReduceLROnPlateau (requires metric monitoring)
            scheduler_config = {
                "scheduler": scheduler,
                "interval": scheduler_interval,  # Now configurable!
                "frequency": scheduler_frequency,
            }

            # Print scheduler configuration for verification
            logger.info(
                f"Scheduler interval: '{scheduler_interval}' (frequency: {scheduler_frequency})"
            )
            if scheduler_interval == "step":
                logger.info(f"Scheduler will step every {scheduler_frequency} training step(s)")
            else:
                logger.info(f"Scheduler will step every {scheduler_frequency} epoch(s)")

            # ReduceLROnPlateau requires the 'monitor' key to pass the metric value
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                # Get monitor metric from scheduler config
                monitor_metric = None
                if hasattr(self.cfg, "optimization") and hasattr(
                    self.cfg.optimization, "scheduler"
                ):
                    monitor_metric = getattr(self.cfg.optimization.scheduler, "monitor", None)
                elif hasattr(self.cfg, "scheduler"):
                    monitor_metric = getattr(self.cfg.scheduler, "monitor", None)

                if monitor_metric:
                    scheduler_config["monitor"] = monitor_metric
                    logger.info(f"ReduceLROnPlateau will monitor: {monitor_metric}")
                else:
                    # Default to validation loss
                    scheduler_config["monitor"] = "val_loss_total"
                    logger.warning(
                        "ReduceLROnPlateau will monitor: val_loss_total "
                        "(default, no monitor specified in config)"
                    )

            return {
                "optimizer": optimizer,
                "lr_scheduler": scheduler_config,
            }
        else:
            return optimizer

    def on_train_epoch_end(self) -> None:
        """Called at the end of training epoch."""
        self._flush_deferred_nonfinite()
        # Log learning rate
        if self.optimizers():
            optimizer = self.optimizers()
            if isinstance(optimizer, list):
                optimizer = optimizer[0]
            lr = optimizer.param_groups[0]["lr"]
            self.log("lr", lr, on_step=False, on_epoch=True, prog_bar=True, logger=True)


def create_lightning_module(
    cfg: Union[Config, DictConfig],
    model: Optional[nn.Module] = None,
) -> ConnectomicsModule:
    """
    Factory function to create ConnectomicsModule.

    Args:
        cfg: Config object or OmegaConf DictConfig
        model: Optional pre-built model

    Returns:
        ConnectomicsModule instance
    """
    return ConnectomicsModule(cfg, model)
