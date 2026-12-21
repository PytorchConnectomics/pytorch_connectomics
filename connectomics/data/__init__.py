"""Data package for PyTorch Connectomics.

This package provides:
- Dataset classes (datasets/)
- Data augmentation (augmentation/)
- Data processing transforms (processing/)
- I/O utilities (io/)
- Image intensity normalization (normalization/)
- DataModules for PyTorch Lightning (see training/lightning/data.py)

Recommended imports:
    from connectomics.data.datasets import CachedVolumeDataset
    from connectomics.data.augmentation import RandMisAlignmentd, build_train_transforms
    from connectomics.data.processing import MultiTaskLabelTransformd, create_label_transform_pipeline
"""

from importlib import import_module

# Subpackages load on first access: io/ and parts of processing/ are torch-free and are
# imported by decoding, which must not pull in the augmentation/dataset stack.
_SUBPACKAGES = ("augmentation", "datasets", "io", "normalization", "processing")


def __getattr__(name: str):
    if name not in _SUBPACKAGES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return import_module(f"{__name__}.{name}")


__all__ = [
    "augmentation",
    "datasets",
    "io",
    "normalization",
    "processing",
]
