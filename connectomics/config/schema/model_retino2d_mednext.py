from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Retino2DMedNeXtConfig:
    """Per-section contrast normalization ahead of the MedNeXt trunk.

    ``ldn_kernels`` are the in-plane windows of the local divisive normalization.
    ``init_tau`` and ``min_tau`` set its learned noise floor.
    """

    ldn_kernels: List[int] = field(default_factory=lambda: [5, 13])
    init_tau: float = 0.75
    min_tau: float = 0.1
    norm_eps: float = 1e-5
