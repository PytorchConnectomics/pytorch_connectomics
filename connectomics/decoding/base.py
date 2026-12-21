"""Core decoding type definitions."""

from __future__ import annotations

from typing import Any, List, Protocol

import numpy as np


class DecodeFunction(Protocol):
    """Callable decoder signature used by the registry."""

    def __call__(self, predictions: np.ndarray, **kwargs: Any) -> np.ndarray: ...


class GraphOp(Protocol):
    """Callable decoder-graph operation signature used by the registry."""

    def __call__(self, inputs: List[np.ndarray], **kwargs: Any) -> np.ndarray: ...
