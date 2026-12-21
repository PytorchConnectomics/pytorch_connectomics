"""Chunked map-over-volume workflows.

Public surface (intentionally small):

- :class:`ChunkRef` and :func:`build_chunk_grid` — chunk-grid primitives.
- :func:`resolve_halo_region` — read/core coordinate helper.
- :func:`run_blockwise`, :func:`select_shard`, :class:`DoneMarkers` — the one
  execution rule for chunked work: shard by grid index, a block is done when
  its marker file exists (safe for pool workers, DDP ranks and Slurm arrays).
- :class:`ChunkedProcessor` and :class:`ChunkedProcessorConfig` — parent
  class for chunked processing pipelines (ProcessPool workers +
  per-chunk locked writes + done markers).
- :class:`SkeletonVolumeProcessor` and :class:`SkeletonVolumeConfig` —
  kimimaro skeleton-volume precompute.
"""

from __future__ import annotations

from .chunk_grid import ChunkRef, build_chunk_grid
from .halo import resolve_halo_region
from .processor import ChunkedProcessor, ChunkedProcessorConfig
from .run import (
    BlockRunConfigMismatch,
    BlockRunSummary,
    DoneMarkers,
    run_blockwise,
    select_shard,
)
from .skeleton import SkeletonVolumeConfig, SkeletonVolumeProcessor

__all__ = [
    "ChunkRef",
    "build_chunk_grid",
    "resolve_halo_region",
    "BlockRunConfigMismatch",
    "BlockRunSummary",
    "DoneMarkers",
    "run_blockwise",
    "select_shard",
    "ChunkedProcessor",
    "ChunkedProcessorConfig",
    "SkeletonVolumeConfig",
    "SkeletonVolumeProcessor",
]
