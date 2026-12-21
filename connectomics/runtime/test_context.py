"""Translation of ``ConnectomicsModule`` state into the explicit test-time contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from ..evaluation import EvaluationContext
from ..inference import InferenceManager, resolve_output_filenames
from ..inference.channel_pruning import PrunableModelForward, has_global_forward_hooks
from ..inference.lazy_distributed import distributed_context, is_distributed_window_sharding_enabled
from ..inference.tta_distributed import is_distributed_tta_sharding_requested
from ..training.lightning.model import ConnectomicsModule
from ..training.lightning.runner_host import RunnerHostModule
from ..utils.output_naming import resolve_prediction_cache_suffix

_CANONICAL_CONNECTOMICS_FORWARD = ConnectomicsModule.forward
_CANONICAL_MODULE_CALL = torch.nn.Module.__call__
_CANONICAL_MODULE_CALL_IMPL = torch.nn.Module._call_impl


def _can_prune(module, model) -> bool:
    return (
        type(module) is ConnectomicsModule
        and module.model is model
        and not {"forward", "_call_impl", "__call__"}.intersection(vars(module))
        and getattr(module, "_compiled_call_impl", None) is None
        and type(module).__call__ is _CANONICAL_MODULE_CALL
        and type(module)._call_impl is _CANONICAL_MODULE_CALL_IMPL
        and type(module).forward is _CANONICAL_CONNECTOMICS_FORWARD
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not has_global_forward_hooks()
        and not module._model_compiled
    )


def resolve_runtime_forward_fn(module):
    """Preserve module hooks on every default and fallback path."""
    if not isinstance(module, torch.nn.Module):
        return module.forward
    inference = getattr(getattr(module, "cfg", None), "inference", None)
    policy = getattr(inference, "model", None)
    if not getattr(policy, "prune_output_channels", False):
        return module
    if not _can_prune(module, getattr(module, "model", None)):
        return module
    model = module.model
    return PrunableModelForward(
        model,
        channels_last_3d=module.channels_last_3d,
        original_fn=module,
        is_eligible=_can_prune,
    )


class PredictionReplayModule(RunnerHostModule):
    """Test-loop host with no network: predictions already on disk are decoded and evaluated.

    Used for decode-only runs (``decoding.load_prediction_path``) and for runs whose
    predictions are cached. ``runtime.test_runner.run_prediction_replay`` drives it as a
    plain loop in one CPU process: no Trainer, so no device transfer, DDP or logger. The
    type itself is what tells the test runner that inference cannot run.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.logged_metrics: Dict[str, List[Any]] = {}

    def log(self, name: str, value: Any, **_kwargs: Any) -> None:
        # No Trainer collects these; the replay driver reduces and reports them.
        self.logged_metrics.setdefault(name, []).append(value)


def _has_network(module) -> bool:
    return not isinstance(module, PredictionReplayModule)


def get_inference_manager(module) -> InferenceManager:
    """Lazily build the inference manager on first access.

    Train-only runs never trigger this and therefore never validate
    inference-only knobs (e.g., ``inference.window.blending``).
    """
    if not _has_network(module):
        raise RuntimeError("PredictionReplayModule has no network to run inference with.")
    if getattr(module, "_inference_manager", None) is None:
        module._inference_manager = InferenceManager(
            cfg=module.cfg,
            model=module.model,
            forward_fn=resolve_runtime_forward_fn(module),
        )
    return module._inference_manager


def _setup_test_metrics(module):
    """Initialize test metrics based on test or inference config."""
    evaluation_config = module._get_test_evaluation_config()
    if evaluation_config is None:
        return
    if not module._is_test_evaluation_enabled():
        return
    metrics = module._cfg_value(evaluation_config, "metrics", None)
    if metrics is None:
        return

    evaluation_defaults = getattr(module.cfg, "evaluation", None)
    instance_iou_threshold = float(
        module._cfg_value(
            evaluation_config,
            "instance_iou_threshold",
            module._cfg_value(evaluation_defaults, "instance_iou_threshold", 0.5),
        )
    )
    named_output_channels = module._resolve_named_output_channels(
        purpose="test metric setup",
    )
    if named_output_channels == 1:
        num_classes = 1
    else:
        num_classes = (
            module.cfg.model.out_channels if hasattr(module.cfg.model, "out_channels") else 2
        )
    module._create_metrics("test_", metrics, num_classes, num_classes == 1, instance_iou_threshold)


def _resolve_test_output_config(
    module, batch: Dict[str, Any]
) -> tuple[str, Optional[str], str, List[str]]:
    """Determine output dir/cache suffix from merged runtime inference config."""
    mode = "test"
    inference_cfg = module._get_runtime_inference_config()
    output_dir_value = getattr(inference_cfg, "save_path", None)
    cache_suffix = resolve_prediction_cache_suffix(
        module.cfg,
        mode=mode,
        checkpoint_path=_get_prediction_checkpoint_path(module),
    )

    filenames = resolve_output_filenames(module.cfg, batch, global_step=module.global_step)
    return mode, output_dir_value, cache_suffix, filenames


def _get_prediction_checkpoint_path(module) -> str:
    """Return the checkpoint/weights path whose stem should tag prediction caches."""
    explicit_path = getattr(module, "_prediction_checkpoint_path", None)
    if explicit_path is not None:
        path_value = str(explicit_path).strip()
        if path_value:
            return path_value

    trainer = getattr(module, "_trainer", None)
    trainer_ckpt_path = getattr(trainer, "ckpt_path", None) if trainer is not None else None
    if trainer_ckpt_path is not None:
        path_value = str(trainer_ckpt_path).strip()
        if path_value:
            return path_value

    external_weights_path = getattr(
        getattr(module.cfg, "model", None), "external_weights_path", None
    )
    if isinstance(external_weights_path, str) and external_weights_path.strip():
        return external_weights_path.strip()

    return ""


def _resolve_tta_result_path_override(module) -> str:
    """Return explicit intermediate prediction file from inference.load_tta_path."""
    inference_cfg = module._get_runtime_inference_config()
    value = getattr(inference_cfg, "load_tta_path", "")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return ""


def _test_metric_handles(module) -> dict[str, Any]:
    return {
        "jaccard": getattr(module, "test_jaccard", None),
        "dice": getattr(module, "test_dice", None),
        "accuracy": getattr(module, "test_accuracy", None),
        "adapted_rand": getattr(module, "test_adapted_rand", None),
        "voi": getattr(module, "test_voi", None),
        "instance_accuracy": getattr(module, "test_instance_accuracy", None),
        "instance_accuracy_detail": getattr(module, "test_instance_accuracy_detail", None),
    }


def _evaluation_context_from_module(module) -> EvaluationContext:
    return EvaluationContext(
        cfg=module.cfg,
        evaluation_cfg=module._get_test_evaluation_config(),
        inference_cfg=module._get_runtime_inference_config(),
        device=module.device,
        enabled=module._is_test_evaluation_enabled(),
        checkpoint_path=_get_prediction_checkpoint_path(module),
        metrics=_test_metric_handles(module),
        log_fn=getattr(module, "log", None),
        distributed_single_volume_sharding=_is_distributed_single_volume_sharding_active(module),
    )


@dataclass
class TestContext:
    """Explicit contract between ConnectomicsModule and the test runner functions.

    Bundles the resolved config values, inference manager (``None`` when the module
    has no network), and device reference so the test runner functions don't need to
    call private methods on the module.
    The ``module`` reference is retained only for Lightning-specific operations
    (metric logging via ``module.log()``, metric attribute access).
    """

    cfg: Any
    inference_cfg: Any
    evaluation_cfg: Any
    device: torch.device
    inference_manager: Any
    evaluation_enabled: bool = False
    prediction_threshold: float = 0.5
    instance_iou_threshold: float = 0.5
    filenames: List[str] = field(default_factory=list)
    output_dir_value: Optional[str] = None
    cache_suffix: str = "_x1_prediction.h5"

    @staticmethod
    def from_module(module, batch: Dict[str, Any]) -> TestContext:
        """Build a TestContext from a ConnectomicsModule for a given batch."""
        inference_cfg = module._get_runtime_inference_config()
        evaluation_cfg = module._get_test_evaluation_config()
        evaluation_enabled = module._is_test_evaluation_enabled()

        prediction_threshold = 0.5
        instance_iou_threshold = 0.5
        if evaluation_enabled and evaluation_cfg is not None:
            prediction_threshold = module._cfg_float(
                evaluation_cfg,
                "prediction_threshold",
                0.5,
            )
            instance_iou_threshold = module._cfg_float(
                evaluation_cfg,
                "instance_iou_threshold",
                0.5,
            )

        mode, output_dir_value, cache_suffix, filenames = _resolve_test_output_config(module, batch)

        return TestContext(
            cfg=module.cfg,
            inference_cfg=inference_cfg,
            evaluation_cfg=evaluation_cfg,
            device=module.device,
            inference_manager=get_inference_manager(module) if _has_network(module) else None,
            evaluation_enabled=evaluation_enabled,
            prediction_threshold=prediction_threshold,
            instance_iou_threshold=instance_iou_threshold,
            filenames=filenames,
            output_dir_value=output_dir_value,
            cache_suffix=cache_suffix,
        )


def _is_distributed_tta_sharding_active(module) -> bool:
    if not _has_network(module):
        is_dist, _rank, world_size = distributed_context()
        return bool(
            is_distributed_tta_sharding_requested(module.cfg) and is_dist and world_size > 1
        )
    inference_manager = get_inference_manager(module)
    if inference_manager is None:
        return False
    return bool(inference_manager.is_distributed_tta_sharding_enabled())


def _is_distributed_window_sharding_active(module) -> bool:
    if not _has_network(module):
        return is_distributed_window_sharding_enabled(module.cfg)
    inference_manager = get_inference_manager(module)
    if inference_manager is None:
        return False
    if not hasattr(inference_manager, "is_distributed_window_sharding_enabled"):
        return False
    return bool(inference_manager.is_distributed_window_sharding_enabled())


def _is_distributed_single_volume_sharding_active(module) -> bool:
    return _is_distributed_tta_sharding_active(module) or _is_distributed_window_sharding_active(
        module
    )


def _should_skip_postprocess_on_rank(module) -> bool:
    if not _has_network(module):
        return False
    inference_manager = get_inference_manager(module)
    if inference_manager is None:
        return False
    return bool(inference_manager.should_skip_postprocess_on_rank())


def _distributed_tta_barrier(module) -> None:
    if not _is_distributed_tta_sharding_active(module):
        return
    # Rank 0 may spend a long time in CPU-side decoding/evaluation after the
    # distributed TTA reduction. Holding nonzero ranks in an NCCL barrier here
    # can trip the watchdog during long ABISS runs, so treat this as a no-op.
    return
