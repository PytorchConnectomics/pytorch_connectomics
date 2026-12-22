"""Built-in architecture registration and discovery."""

import logging

from . import (  # noqa: F401
    dual_view_mednext,
    mednext_models,
    nnunet_models,
    retino2d_mednext,
)
from .base import ConnectomicsModel

# Import registry functions
from .registry import (
    get_architecture_builder,
    get_architecture_info,
    is_architecture_available,
    list_architectures,
    register_architecture,
    unregister_architecture,
)


def get_available_architectures() -> dict:
    names = list_architectures()
    return {
        "all": names,
        "mednext": [name for name in names if "mednext" in name],
        "nnunet": [name for name in names if name.startswith("nnunet")],
    }


def print_available_architectures():
    logging.getLogger(__name__).info("Available architectures: %s", ", ".join(list_architectures()))


__all__ = [
    # Registry
    "register_architecture",
    "get_architecture_builder",
    "list_architectures",
    "is_architecture_available",
    "unregister_architecture",
    "get_architecture_info",
    # Base model
    "ConnectomicsModel",
    # Utilities
    "get_available_architectures",
    "print_available_architectures",
]
