from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class InferenceModelConfig:
    """Post-forward model-output policy for inference.

    These fields run after model forward and before save/decode: output-head
    selection, channel activation/selection, output dtype, and context crop.
    Architecture knobs stay under top-level ``model``.
    """

    # Named output head selection for multi-head models. When unset, falls back
    # to model.primary_head or the sole configured head.
    prune_output_channels: bool = False
    head: Optional[str] = None
    # Optional channel selector applied after channel activations and before
    # decoding/saving. Accepts None, int, slice string, or explicit index list.
    select_channel: Optional[Any] = None
    # Optional prediction/accumulator dtype used after model forward. Defaults
    # to float32 in runtime helpers. Storage dtype is configured separately in
    # `inference.save_dtype`.
    output_dtype: Optional[str] = None
    # Activation profile selector expanded by the YAML profile engine.
    activation_profile: Optional[str] = None
    # Optional channel-wise activation overrides applied before aggregation.
    # Each entry is a mapping:
    #   {channels: "start:end" | int | [int, ...], activation: "sigmoid"|"softmax"|"tanh"|"none"}
    # Channel selectors follow Python/NumPy indexing rules:
    #   -1 means the last channel, ":" means all channels, ":-1" excludes the last.
    channel_activations: List[Dict[str, Any]] = field(default_factory=list)
    # Crop context padding before decoding/saving predictions:
    # [D,H,W]/[H,W] symmetric or [Db,Da,Hb,Ha,Wb,Wa] asymmetric.
    crop_pad: Optional[List[int]] = None


def normalize_autocast_dtype(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    if value in ("bf16", "bfloat16"):
        return "bfloat16"
    if value in ("fp16", "float16"):
        return "float16"
    raise ValueError(f"Invalid inference.window.autocast_dtype: {value!r}")


def normalize_tta_activation_mode(value: Optional[str]) -> str:
    if value is None:
        return "before_tta"
    if value in ("before_tta", "after_tta", "none"):
        return str(value)
    raise ValueError(
        f"Invalid inference.test_time_augmentation.activation_mode: {value!r}. "
        "Expected 'before_tta', 'after_tta', or 'none'."
    )


@dataclass
class SlidingWindowConfig:
    """Sliding window inference configuration."""

    enabled: bool = False
    window_size: Optional[List[int]] = None  # None = fallback to data.dataloader.patch_size
    prefetch: bool = True
    # Applies to forward only. Accumulation stays in float32 when enabled.
    autocast_dtype: Optional[str] = None
    sw_batch_size: Optional[int] = None  # If None, falls back to data.dataloader.batch_size
    overlap: float = 0.5
    blending: str = "bump"  # "constant", "bump", or "distance_transform" (lazy only)
    padding_mode: str = "reflect"
    cval: float = 0.0
    keep_input_on_cpu: bool = False  # Move full volume to CPU between sliding-window batches
    distributed_sharding: bool = False  # Split sliding windows across DDP ranks (lazy reader only)
    distributed_reduce_chunk_mb: int = 128  # Chunk size for rank-0 accumulator reductions
    sw_device: Optional[str] = None
    output_device: Optional[str] = None
    # BANIS-style boundary handling (opt-in), honored by the lazy
    # sliding-window path; the eager path ignores both.
    # snap_to_edge: place last window at image_size-roi_size so every window
    # fits inside the volume; no whole-volume padding.
    # target_context: per-axis voxels added on each side of the window before
    # forward; central roi_size of the prediction is accumulated. Per-window
    # context overhang is padded via padding_mode. Requires the model to
    # preserve input spatial shape.
    snap_to_edge: bool = False
    # face_windows: add windows centered on the volume faces (reflect-padded
    # reads) so face voxels get the same multi-window coverage as the interior.
    # Costs (n+2)/n more windows per axis; false keeps the plain grid.
    face_windows: bool = True
    target_context: List[int] = field(default_factory=list)
    # Per-axis voxel count to zero out at each border of the per-window
    # importance map after Gaussian/constant construction. Discards window
    # border predictions from the weighted average. Honored by the lazy
    # sliding-window path; ignored by the eager engine.
    border_mask: List[int] = field(default_factory=list)


@dataclass
class InferenceExecutionConfig:
    """Inference execution mode independent of model-output/storage details."""

    strategy: str = "whole_volume"  # "whole_volume" or "chunked"
    # If True, switch model to eval() during test/predict. Set False to keep
    # train() mode (useful for BatchNorm recalibration or MC-Dropout workflows).
    do_eval: bool = True


@dataclass
class ChunkStitchingConfig:
    """Boundary stitching configuration for chunked decoded outputs."""

    method: str = "affinity_cc_boundary_union"
    threshold: Optional[float] = None
    edge_offset: Optional[int] = None
    # Must stay 1: a higher value makes the partition depend on where chunk faces fall,
    # so chunked decode raises on it.
    min_contact: int = 1


@dataclass
class ChunkingConfig:
    """Chunked inference for volumes too large to materialize at once.

    Chunking is an inference execution strategy: data sections still describe
    whole volumes, while this section controls how each volume is partitioned
    and written/decoded.
    """

    enabled: bool = False
    output_mode: str = "decoded"  # "decoded" or "raw_prediction"
    chunk_size: Optional[List[int]] = None  # ZYX after test-time val_transpose.
    halo: List[int] = field(default_factory=lambda: [0, 0, 0])
    axes: str = "all"  # "all" or "z"; "z" keeps full YX in each chunk.
    # Image geometry / ROI in INPUT voxel coords (ZYX) restricting the chunk grid.
    # 3 ints = size [Z, Y, X] from origin 0; 6 ints = [z0, y0, x0, z1, y1, x1].
    # When set, chunks whose core lies entirely outside the ROI (pure zero-padding
    # in an over-sized/padded volume, e.g. a zarr rounded out to 12288^2) are
    # skipped instead of inferred. None = infer the whole grid (previous behavior).
    roi: Optional[List[int]] = None
    # Write each chunk straight into a CloudVolume *precomputed* layer at the output path
    # instead of per-chunk HDF5 + a stitch pass. Chunks are disjoint and storage-chunk
    # aligned, so ranks can write the shared layer concurrently without locking. This is
    # what downstream CloudVolume consumers (ABISS) read, so it removes the
    # separate "mirror the h5 chunks into precomputed" conversion step entirely.
    precomputed: bool = False
    # Dedicated bucket prefix for leased affinity CC workers (gs:// or file://).
    # The revision identifies immutable input, mask, and evaluation label snapshots.
    store_uri: str = ""
    source_revision: str = ""
    # XYZ nm. Required when `precomputed` is set (a precomputed layer must declare it).
    precomputed_resolution: Optional[List[int]] = None
    # XYZ storage chunk of the output layer. Must divide the inference chunk_size on
    # every axis, otherwise concurrent chunk writes would straddle a storage chunk.
    precomputed_chunk_size: List[int] = field(default_factory=lambda: [128, 128, 64])
    # Affinity convention written into the precomputed layer.
    #   "none"  - write the model's channels as-is.
    #   "abiss" - convert BANIS/source-stored affinity to what ABISS reads:
    #             (1) edge shift v -> v-1 (dst[c, v] = src[c, v-1] along spatial axis c),
    #                 applied BEFORE the halo is cropped so the low face pulls the true
    #                 neighbour voxel; only a real volume boundary is zero-filled, and
    #             (2) channel reversal [z, y, x] -> [x, y, z], since ABISS expects
    #                 channel 0 = x-affinity while the model emits channel 0 = z.
    # Only valid for 3-channel affinity output.
    precomputed_affinity_convention: str = "none"
    shard_id: Optional[int] = None  # External naive chunk shard index; set by CLI.
    num_shards: Optional[int] = None  # External naive chunk shard count; set by CLI.
    temp_dir: str = ""
    save_intermediate: bool = False
    # How the per-chunk raw predictions become the one canonical CZYX h5.
    #   "virtual" - an HDF5 virtual dataset over the chunk files: written in seconds, no
    #               second copy on disk. The chunk directory must stay where it is.
    #   "copy"    - a self-contained h5 (reads and recompresses every voxel; 43 min for a
    #               3000x3000x1350 3-channel float16 volume).
    stitch: str = "virtual"
    stitching: ChunkStitchingConfig = field(default_factory=ChunkStitchingConfig)


@dataclass
class TestTimeAugmentationConfig:
    """Test-time augmentation (TTA) configuration."""

    enabled: bool = False
    distributed_sharding: bool = True  # Split TTA variants across DDP ranks for one-volume tests
    distributed_reduce_chunk_mb: int = 128  # Chunk size for rank reduction of large volumes
    flip_axes: Any = "all"  # "all" | "none" | list[int] (0-indexed spatial: 0=z, 1=y, 2=x)
    rotation90_axes: Any = None  # "all" | None | [[int, int], ...] spatial plane pairs
    rotate90_k: Optional[List[int]] = None  # subset of quarter-turns, defaults to [0,1,2,3]
    patch_first_local: bool = True  # slide once, apply local TTA inside each ROI batch
    apply_mask: bool = True
    # When to apply inference.model.channel_activations during TTA:
    #   "before_tta" - activate each view before ensembling (default)
    #   "after_tta"  - ensemble raw outputs across views, then activate once
    #   "none"       - skip channel_activations (e.g. model already outputs probabilities)
    activation_mode: str = "before_tta"

    # Aggregation — single mode or per-channel list.
    # Single string: "mean", "min", "max" applied to all channels.
    # Per-channel list: [["0:3", "min"], ["3:", "mean"]] where each entry is
    # [channel_selector, mode].  Channel selectors use the same syntax as
    # loss pred_slice / target_slice (e.g. "0:3", "-1:", "3").
    ensemble_mode: Any = "mean"
    # CUDA cache cleanup cadence during TTA loop (0 disables cleanup).
    empty_cache_interval: int = 4


@dataclass
class PredictionTransformConfig:
    """Semantic prediction transforms applied before decoding/evaluation.

    Unlike ``inference.save_results`` / ``inference.save_dtype``, these
    transforms affect the in-memory prediction array used by downstream
    decoding even when intermediate predictions are not saved. Keep disabled
    unless decoder thresholds are configured for the transformed value range.
    """

    enabled: bool = False
    # -1 keeps native prediction values. >0 scales prediction values.
    intensity_scale: float = -1.0
    # Optional in-memory dtype conversion. Prefer float16/float32 here; integer
    # dtypes change threshold semantics and are mainly for storage casts.
    intensity_dtype: Optional[str] = None


@dataclass
class InferenceMemoryCleanupConfig:
    """Memory cleanup policy for large-volume inference."""

    enabled: bool = True
    gc_collect: bool = True
    empty_accelerator_cache: bool = True
    # Opt-in only: safe for one-volume test jobs, but it prevents additional
    # forward passes in the same test epoch unless Lightning moves the module
    # back to the accelerator.
    release_model_after_inference: bool = False


@dataclass
class InferenceConfig:
    """Inference configuration.

    Shared inference settings for sliding window and test-time augmentation.
    Data paths are resolved in merged runtime `cfg.data`.

    Key Features:
    - Sliding window inference for large volumes
    - Test-time augmentation (TTA) support
    - Saving intermediate predictions
    - Optional postprocessing for prediction outputs

    Note: stage-specific overrides are merged before runtime; consumers should read `cfg.inference`.
    """

    model: InferenceModelConfig = field(default_factory=InferenceModelConfig)
    execution: InferenceExecutionConfig = field(default_factory=InferenceExecutionConfig)
    window: SlidingWindowConfig = field(default_factory=SlidingWindowConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    # Checkpoint tensors used for inference. Training resumption always restores raw weights.
    checkpoint_weights: str = "raw"  # "raw" or "ema"; EMA must exist in the checkpoint.

    # Physical storage for raw prediction artifacts. Off by default because
    # raw probability/affinity volumes are large; opt in for cached decode flows.
    # All `save_*` siblings group together under one prefix per the v3 naming rule.
    save_results: bool = False
    save_path: str = ""
    save_cache_suffix: str = (
        "_x1_prediction.h5"  # Includes extension; keep aligned with save_backend.
    )
    save_all_heads: bool = False
    # Storage-only dtype conversion applied when persisting raw intermediate
    # predictions to disk (e.g. "float16", "uint8"). Cold decoding/evaluation
    # still consumes the in-memory prediction dtype (inference.model.output_dtype
    # / prediction_transform); leave unset or lossless for bit-exact parity
    # between cold runs and intermediate-cache replay.
    save_dtype: Optional[str] = None
    save_backend: str = "h5"  # "h5", "tiff", "nii.gz", or "png"; chunked inference needs "h5".
    save_compression: Optional[str] = "gzip"

    test_time_augmentation: TestTimeAugmentationConfig = field(
        default_factory=TestTimeAugmentationConfig
    )
    # Optional explicit pre-aggregated TTA prediction file (.h5). If set in
    # test mode, pipeline loads this file directly and proceeds to top-level
    # decoding without running inference.
    load_tta_path: str = ""
    prediction_transform: PredictionTransformConfig = field(
        default_factory=PredictionTransformConfig
    )
    memory_cleanup: InferenceMemoryCleanupConfig = field(
        default_factory=InferenceMemoryCleanupConfig
    )
