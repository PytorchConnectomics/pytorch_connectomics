from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SystemConfig:
    """System configuration for hardware, workers, and reproducibility."""

    profile: Optional[str] = None
    accelerator: str = "auto"
    num_gpus: int = 1
    device_ids: Optional[List[int]] = None
    num_workers: int = 8
    seed: int = 42
