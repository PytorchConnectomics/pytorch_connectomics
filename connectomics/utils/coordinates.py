"""Fixed-size coordinate tuples shared by volume readers and region operations."""

from collections.abc import Iterable
from typing import TypeVar

_T = TypeVar("_T")


def triple(values: Iterable[_T]) -> tuple[_T, _T, _T]:
    """Require exactly three coordinates and preserve their order and type."""
    first, second, third = values
    return first, second, third
