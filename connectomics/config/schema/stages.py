from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .data import DataConfig
from .decoding import DecodingConfig, TuningParameterConfig
from .evaluation import EvaluationConfig
from .inference import InferenceConfig
from .model import ModelConfig
from .monitor import MonitorConfig
from .optimization import OptimizationConfig
from .system import SystemConfig


@dataclass
class DefaultConfig:
    """Default stage settings reused across train/test/tune stages."""

    system: SystemConfig = field(default_factory=SystemConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


@dataclass
class TrainConfig:
    """Train-stage profile selectors."""

    system: Optional[SystemConfig] = field(default_factory=SystemConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)


@dataclass
class TestConfig:
    """Test-specific configuration (data paths, decoding, evaluation)."""

    system: SystemConfig = field(default_factory=SystemConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: Optional[DataConfig] = field(default_factory=DataConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


@dataclass
class DecodingParameterSpace:
    """Decoding function parameter space configuration."""

    enabled: bool = False
    function_name: str = "decode_semantic"
    defaults: Dict[str, Any] = field(default_factory=dict)
    parameters: Dict[str, TuningParameterConfig] = field(default_factory=dict)


@dataclass
class PostprocessingParameterSpace:
    """Post-processing function parameter space configuration."""

    enabled: bool = False
    function_name: str = "remove_small_instances"
    defaults: Dict[str, Any] = field(default_factory=dict)
    parameters: Dict[str, TuningParameterConfig] = field(default_factory=dict)


@dataclass
class ParameterSpaceConfig:
    """Parameter space configuration for Optuna optimization."""

    decoding: DecodingParameterSpace = field(default_factory=DecodingParameterSpace)
    postprocessing: PostprocessingParameterSpace = field(
        default_factory=PostprocessingParameterSpace
    )


@dataclass
class TuneLoggingConfig:
    """Tuning log verbosity."""

    verbose: bool = True  # one log line per trial
    show_progress_bar: bool = True


@dataclass
class TuneSamplerConfig:
    """Optuna sampler: ``TPE``, ``CmaEs``, ``Random`` or ``Grid``."""

    name: str = "TPE"
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TunePrunerConfig:
    """Optuna pruner: ``Median`` or ``Hyperband``."""

    enabled: bool = False
    name: str = "Median"
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TuneObjectiveConfig:
    """Metric (``adapted_rand`` or ``nerl``) and its direction."""

    metric: str = "adapted_rand"
    direction: str = "minimize"


@dataclass
class TuneOptimizationConfig:
    """Objective selection; only ``mode: single`` is implemented."""

    mode: str = "single"
    single_objective: TuneObjectiveConfig = field(default_factory=TuneObjectiveConfig)


@dataclass
class TuneConfig:
    """Parameter tuning configuration (Optuna settings)."""

    enabled: bool = False
    system: SystemConfig = field(default_factory=SystemConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)

    inference: InferenceConfig = field(default_factory=InferenceConfig)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: TuneLoggingConfig = field(default_factory=TuneLoggingConfig)
    parameter_space: ParameterSpaceConfig = field(default_factory=ParameterSpaceConfig)

    # Tuning storage policy — flat siblings under the `save_*` action group
    # (replaces former `tune.output:` sub-block).
    save_path: Optional[str] = None  # study/best-params dir
    save_predictions_path: Optional[str] = None  # cached intermediate predictions dir
    save_study: bool = True

    n_trials: int = 100
    timeout: Optional[int] = None
    trial_timeout: Optional[int] = None
    study_name: str = "parameter_optimization"
    storage: Optional[str] = None
    load_if_exists: bool = True
    sampler: TuneSamplerConfig = field(default_factory=TuneSamplerConfig)
    pruner: Optional[TunePrunerConfig] = None
    optimization: TuneOptimizationConfig = field(default_factory=TuneOptimizationConfig)
