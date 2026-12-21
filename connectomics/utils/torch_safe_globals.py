"""PyTorch checkpoint safe-global registration."""

from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil
from dataclasses import is_dataclass
from typing import Iterable

logger = logging.getLogger(__name__)


def _discover_schema_modules() -> tuple[str, ...]:
    """Auto-discover all submodules under ``connectomics.config.schema``."""
    schema_pkg = importlib.import_module("connectomics.config.schema")
    module_names = [
        module_info.name
        for module_info in pkgutil.iter_modules(
            schema_pkg.__path__,
            prefix=f"{schema_pkg.__name__}.",
        )
    ]
    return tuple(sorted(module_names))


def iter_config_dataclasses() -> list[type]:
    """Return all dataclass config classes that may appear in checkpoints."""
    safe_dataclasses: list[type] = []
    for module_name in _discover_schema_modules():
        module = importlib.import_module(module_name)
        safe_dataclasses.extend(
            obj for obj in module.__dict__.values() if inspect.isclass(obj) and is_dataclass(obj)
        )
    return list(dict.fromkeys(safe_dataclasses))


def register_torch_safe_globals(extra_classes: Iterable[type] = ()) -> None:
    """Register config dataclasses for torch 2.6+ weights-only checkpoint loading."""
    try:
        import torch

        if not (
            hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals")
        ):
            return
        torch.serialization.add_safe_globals(
            list(dict.fromkeys([*iter_config_dataclasses(), *extra_classes]))
        )
    except Exception as exc:
        logger.warning("Failed to register torch safe globals: %s", exc, exc_info=True)


__all__ = ["iter_config_dataclasses", "register_torch_safe_globals"]
