"""Chunk grid types and builder shared across chunked workflows."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Sequence, overload

__all__ = ["ChunkRef", "build_chunk_grid"]


@dataclass(frozen=True)
class ChunkRef:
    index: tuple[int, int, int]
    start: tuple[int, int, int]
    stop: tuple[int, int, int]

    @property
    def key(self) -> str:
        z, y, x = self.index
        return f"z{z}_y{y}_x{x}"

    @property
    def shape(self) -> tuple[int, int, int]:
        return (
            self.stop[0] - self.start[0],
            self.stop[1] - self.start[1],
            self.stop[2] - self.start[2],
        )

    @property
    def slices(self) -> tuple[slice, slice, slice]:
        return (
            slice(self.start[0], self.stop[0]),
            slice(self.start[1], self.stop[1]),
            slice(self.start[2], self.stop[2]),
        )


class _ChunkGrid(Sequence[ChunkRef]):
    """Compute a block from its row-major ordinal without walking earlier blocks."""

    def __init__(self, volume_shape: Sequence[int], chunk_shape: Sequence[int]):
        self.volume = tuple(map(int, volume_shape))
        self.chunk = tuple(map(int, chunk_shape))
        if len(self.volume) != 3 or len(self.chunk) != 3:
            raise ValueError("volume_shape and chunk_shape must both be length-3 tuples.")
        if min(self.volume) < 0 or min(self.chunk) <= 0:
            raise ValueError("Volume dimensions must be nonnegative and chunks positive.")
        self.counts = tuple((v + c - 1) // c for v, c in zip(self.volume, self.chunk))
        self.ordinals = range(prod(self.counts))

    def __len__(self) -> int:
        return len(self.ordinals)

    @overload
    def __getitem__(self, key: int) -> ChunkRef: ...

    @overload
    def __getitem__(self, key: slice) -> list[ChunkRef]: ...

    def __getitem__(self, key: int | slice) -> ChunkRef | list[ChunkRef]:
        if isinstance(key, slice):
            return [self[i] for i in self.ordinals[key]]
        row, x = divmod(self.ordinals[key], self.counts[2])
        z, y = divmod(row, self.counts[1])
        dz, dy, dx = self.chunk
        start = z * dz, y * dy, x * dx
        stop = (
            min(start[0] + dz, self.volume[0]),
            min(start[1] + dy, self.volume[1]),
            min(start[2] + dx, self.volume[2]),
        )
        return ChunkRef((z, y, x), start, stop)


def build_chunk_grid(volume_shape: Sequence[int], chunk_shape: Sequence[int]) -> Sequence[ChunkRef]:
    """Return an indexable lazy ZYX grid. Explicit slices materialize only that slice."""
    return _ChunkGrid(volume_shape, chunk_shape)
