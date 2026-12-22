"""Check optional packages without importing them."""

import importlib.util
from collections.abc import Sequence


def is_package_available(package_name: str) -> bool:
    """Only an absent spec signals absence. Let broken finders propagate."""
    return importlib.util.find_spec(package_name) is not None


def require_optional_packages(feature: str, packages: Sequence[tuple[str, str]]) -> None:
    missing = [pip for module, pip in packages if not is_package_available(module)]
    if missing:
        raise ImportError(
            f"{feature} requires {', '.join(missing)}. Install with: pip install {' '.join(missing)}"
        )
