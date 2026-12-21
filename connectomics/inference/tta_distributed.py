"""Distributed (DDP) sharding and rank-zero reduction for test-time augmentation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

import torch

from ..utils.tta_combinations import _resolve_ensemble_mode_map
from .tta_ensemble import TTAEnsembleAccumulator

logger = logging.getLogger(__name__)


def is_distributed_tta_sharding_requested(cfg) -> bool:
    """Return whether ``cfg`` enables TTA with distributed sharding (rank count aside)."""
    tta_cfg = getattr(getattr(cfg, "inference", None), "test_time_augmentation", None)
    return bool(
        tta_cfg is not None
        and getattr(tta_cfg, "enabled", False)
        and getattr(tta_cfg, "distributed_sharding", False)
    )


class TTADistributedMixin:
    """``TTAPredictor`` methods that shard TTA views across ranks and reduce them."""

    if TYPE_CHECKING:
        # Host members (cfg, forward path, sibling mixin) live on ``TTAPredictor``.
        def __getattr__(self, name: str) -> Any: ...

    @staticmethod
    def _distributed_context() -> tuple[bool, int, int]:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return False, 0, 1
        return True, torch.distributed.get_rank(), torch.distributed.get_world_size()

    def is_distributed_sharding_enabled(self) -> bool:
        """Return whether distributed TTA sharding is active for the current process."""
        is_dist, _rank, world_size = self._distributed_context()
        return bool(is_distributed_tta_sharding_requested(self.cfg) and is_dist and world_size > 1)

    def should_skip_postprocess_on_rank(self) -> bool:
        """Return True on nonzero DDP ranks after distributed TTA reduction."""
        return self._last_distributed_sharding_active and self._last_skip_postprocess_on_rank

    def _reduce_cpu_tensor_to_rank_zero(
        self,
        tensor: torch.Tensor,
        *,
        op,
        reduction_device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Reduce a large CPU tensor to rank 0 in manageable GPU chunks."""
        is_dist, rank, _world_size = self._distributed_context()
        if not is_dist:
            return tensor

        tta_cfg = self._get_tta_cfg()
        chunk_mb = int(getattr(tta_cfg, "distributed_reduce_chunk_mb", 128) or 128)
        chunk_bytes = max(1, chunk_mb) * 1024 * 1024

        flat_tensor = tensor.contiguous().view(-1)
        elems_per_chunk = max(1, chunk_bytes // max(1, flat_tensor.element_size()))
        reduced_flat = torch.empty_like(flat_tensor) if rank == 0 else None

        for start in range(0, flat_tensor.numel(), elems_per_chunk):
            end = min(start + elems_per_chunk, flat_tensor.numel())
            reduced_chunk = flat_tensor[start:end].to(device=reduction_device, non_blocking=False)
            torch.distributed.reduce(reduced_chunk, dst=0, op=op)
            if rank == 0:
                assert reduced_flat is not None
                reduced_flat[start:end].copy_(reduced_chunk.cpu())

        if rank == 0:
            assert reduced_flat is not None
            return reduced_flat.view_as(tensor)
        return None

    def _reduce_prediction_count_to_rank_zero(
        self,
        count: int,
        *,
        reduction_device: torch.device,
    ) -> int:
        """Reduce local TTA prediction counts to rank 0."""
        is_dist, rank, _world_size = self._distributed_context()
        if not is_dist:
            return int(count)

        count_tensor = torch.tensor([int(count)], device=reduction_device, dtype=torch.int64)
        torch.distributed.reduce(count_tensor, dst=0, op=torch.distributed.ReduceOp.SUM)
        if rank == 0:
            return int(count_tensor.item())
        return 0

    def _resolve_local_augmentation_indices(
        self,
        augmentation_combinations: list,
        *,
        distributed_sharding: bool,
    ) -> list[int]:
        is_dist, rank, world_size = self._distributed_context()
        local_indices = list(range(len(augmentation_combinations)))
        if distributed_sharding:
            local_indices = local_indices[rank::world_size]
            if not local_indices:
                raise RuntimeError(
                    "Distributed TTA sharding produced an empty augmentation shard for "
                    f"rank {rank}. Reduce the GPU count or increase TTA variants."
                )
            if rank == 0:
                logger.info(
                    "Distributed TTA sharding active: "
                    f"{len(augmentation_combinations)} total pass(es), "
                    f"world_size={world_size}, passes/rank~={len(local_indices)}"
                )
        return local_indices

    def _resolve_local_augmentation_combinations(
        self,
        augmentation_combinations: list,
        *,
        distributed_sharding: bool,
    ) -> list:
        indices = self._resolve_local_augmentation_indices(
            augmentation_combinations,
            distributed_sharding=distributed_sharding,
        )
        return [augmentation_combinations[index] for index in indices]

    def _apply_distributed_accumulator_reduction(
        self,
        accumulator: TTAEnsembleAccumulator,
        ensemble_mode: Any,
        reduction_device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Reduce legacy channels plus partial statistics/counts across DDP ranks."""
        legacy_result = self._apply_distributed_reduction(
            accumulator.legacy_result,
            accumulator.num_predictions,
            ensemble_mode,
            reduction_device,
        )
        if not accumulator.has_partial_channels:
            return legacy_result

        _is_dist, rank, _world_size = self._distributed_context()
        unique_modes = {accumulator.mode_map[channel] for channel in accumulator.partial_channels}
        op_map = {
            "mean": torch.distributed.ReduceOp.SUM,
            "min": torch.distributed.ReduceOp.MIN,
            "max": torch.distributed.ReduceOp.MAX,
        }
        reduced_by_mode: dict[str, Optional[torch.Tensor]] = {}
        for mode in sorted(unique_modes):
            reduced_by_mode[mode] = self._reduce_cpu_tensor_to_rank_zero(
                accumulator.partial_statistics,
                op=op_map[mode],
                reduction_device=reduction_device,
            )
        reduced_counts = self._reduce_cpu_tensor_to_rank_zero(
            accumulator.partial_counts.to(torch.int32),
            op=torch.distributed.ReduceOp.SUM,
            reduction_device=reduction_device,
        )

        if rank != 0:
            return None
        if legacy_result is None or reduced_counts is None:
            raise RuntimeError("Distributed TTA reduction returned no rank-zero result.")
        reduced_statistics = accumulator.partial_statistics.clone()
        for partial_index, channel in enumerate(accumulator.partial_channels):
            mode = accumulator.mode_map[channel]
            mode_result = reduced_by_mode[mode]
            if mode_result is None:
                raise RuntimeError(
                    f"Distributed TTA reduction returned no {mode!r} statistics on rank zero."
                )
            reduced_statistics[:, partial_index, ...] = mode_result[:, partial_index, ...]
        return accumulator.finalize(
            legacy_result=legacy_result,
            partial_statistics=reduced_statistics,
            partial_counts=reduced_counts,
        )

    def _apply_distributed_reduction(
        self,
        ensemble_result: torch.Tensor,
        num_predictions: int,
        ensemble_mode: Any,
        reduction_device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Reduce ensemble results across DDP ranks. Returns None on non-zero ranks."""
        _is_dist, rank, _world_size = self._distributed_context()
        self._validate_distributed_reduction_shape(
            ensemble_result,
            reduction_device=reduction_device,
        )

        num_channels = ensemble_result.shape[1]
        mode_map = _resolve_ensemble_mode_map(ensemble_mode, num_channels)
        unique_modes = set(mode_map)

        # Fast path: all channels share the same mode.
        if len(unique_modes) == 1:
            return self._apply_distributed_reduction_single_mode(
                ensemble_result,
                num_predictions,
                mode_map[0],
                reduction_device,
            )

        # Per-channel-group reduction: reduce once per unique mode via the
        # appropriate op, then stitch the channel slices back together.
        # We need SUM for mean channels, MIN for min channels, MAX for max.
        op_map = {
            "mean": torch.distributed.ReduceOp.SUM,
            "min": torch.distributed.ReduceOp.MIN,
            "max": torch.distributed.ReduceOp.MAX,
        }
        reduced_by_op: dict[str, torch.Tensor | None] = {}
        for mode in sorted(unique_modes):
            reduced_by_op[mode] = self._reduce_cpu_tensor_to_rank_zero(
                ensemble_result,
                op=op_map[mode],
                reduction_device=reduction_device,
            )

        total_predictions = None
        if "mean" in unique_modes:
            total_predictions = self._reduce_prediction_count_to_rank_zero(
                num_predictions,
                reduction_device=reduction_device,
            )

        if rank == 0:
            result = ensemble_result.clone()
            i = 0
            while i < num_channels:
                mode = mode_map[i]
                j = i + 1
                while j < num_channels and mode_map[j] == mode:
                    j += 1
                ch = slice(i, j)
                if mode == "mean":
                    if total_predictions is None or total_predictions <= 0:
                        raise RuntimeError(
                            "Distributed TTA sharding reduced zero predictions on rank 0."
                        )
                    reduced_mean = reduced_by_op["mean"]
                    if reduced_mean is None:
                        raise RuntimeError("Distributed mean TTA reduction returned no result.")
                    result[:, ch] = reduced_mean[:, ch] / float(total_predictions)
                else:
                    reduced_mode = reduced_by_op[mode]
                    if reduced_mode is None:
                        raise RuntimeError(f"Distributed {mode} TTA reduction returned no result.")
                    result[:, ch] = reduced_mode[:, ch]
                i = j
            return result

        return None  # non-zero ranks

    def _apply_distributed_reduction_single_mode(
        self,
        ensemble_result: torch.Tensor,
        num_predictions: int,
        ensemble_mode: str,
        reduction_device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Reduce with a single mode for all channels (original fast path)."""
        _is_dist, rank, _world_size = self._distributed_context()

        if ensemble_mode == "mean":
            reduced_sum = self._reduce_cpu_tensor_to_rank_zero(
                ensemble_result,
                op=torch.distributed.ReduceOp.SUM,
                reduction_device=reduction_device,
            )
            total_predictions = self._reduce_prediction_count_to_rank_zero(
                num_predictions,
                reduction_device=reduction_device,
            )
            if rank == 0:
                if total_predictions <= 0:
                    raise RuntimeError(
                        "Distributed TTA sharding reduced zero predictions on rank 0."
                    )
                if reduced_sum is None:
                    raise RuntimeError("Distributed mean TTA reduction returned no result.")
                return reduced_sum / float(total_predictions)
        elif ensemble_mode == "min":
            result = self._reduce_cpu_tensor_to_rank_zero(
                ensemble_result,
                op=torch.distributed.ReduceOp.MIN,
                reduction_device=reduction_device,
            )
            if rank == 0:
                return result
        elif ensemble_mode == "max":
            result = self._reduce_cpu_tensor_to_rank_zero(
                ensemble_result,
                op=torch.distributed.ReduceOp.MAX,
                reduction_device=reduction_device,
            )
            if rank == 0:
                return result

        return None  # non-zero ranks

    def _validate_distributed_reduction_shape(
        self,
        ensemble_result: torch.Tensor,
        *,
        reduction_device: torch.device,
    ) -> None:
        """Fail fast when DDP ranks try to reduce different TTA prediction shapes."""
        is_dist, _rank, world_size = self._distributed_context()
        if not is_dist or world_size <= 1:
            return

        max_dims = 6
        if ensemble_result.ndim > max_dims:
            raise RuntimeError(
                "Distributed TTA shape validation only supports tensors with up to "
                f"{max_dims} dimensions, got shape {tuple(ensemble_result.shape)}."
            )

        shape_info = torch.zeros(max_dims + 1, device=reduction_device, dtype=torch.int64)
        shape_info[0] = int(ensemble_result.ndim)
        if ensemble_result.ndim:
            shape_info[1 : 1 + ensemble_result.ndim] = torch.tensor(
                tuple(int(v) for v in ensemble_result.shape),
                device=reduction_device,
                dtype=torch.int64,
            )

        gathered = [torch.empty_like(shape_info) for _ in range(world_size)]
        torch.distributed.all_gather(gathered, shape_info)

        shapes: list[tuple[int, ...]] = []
        for gathered_shape in gathered:
            ndim = int(gathered_shape[0].item())
            shapes.append(tuple(int(v.item()) for v in gathered_shape[1 : 1 + ndim]))

        if any(shape != shapes[0] for shape in shapes[1:]):
            shape_summary = ", ".join(
                f"rank {rank_idx}: {shape}" for rank_idx, shape in enumerate(shapes)
            )
            raise RuntimeError(
                "Distributed TTA sharding requires every DDP rank to reduce predictions "
                f"with the same shape, got {shape_summary}. This usually means multiple "
                "test volumes were sharded across ranks; disable "
                "`inference.test_time_augmentation.distributed_sharding` for multi-volume "
                "tests."
            )
