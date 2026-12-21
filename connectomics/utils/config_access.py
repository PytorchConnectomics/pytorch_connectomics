"""Read configuration values without depending on the schema or its loader."""

from collections.abc import Mapping
from typing import Any


def cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a key from dict-like or attribute-like config objects.

    Handles plain dicts, OmegaConf DictConfig, and dataclass-style objects.
    """
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
    return getattr(obj, key, default)
