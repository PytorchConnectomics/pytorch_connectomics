"""
I/O utilities for PyTorch Connectomics.

Organization:
    io.py              - Format-specific I/O (HDF5, TIFF, PNG, ND2, NIfTI)
    transforms.py      - MONAI-compatible data loading transforms
    tiles.py           - Tile-based operations for large datasets
    utils.py           - RGB/seg conversion, mask splitting
"""

from importlib import import_module

from .affinity import read_hdf5_affinity_threshold
from .io import (
    get_vol_shape,
    read_hdf5,
    read_images,
    read_volume,
    save_volume,
    volume_exists,
    write_hdf5,
)
from .utils import (
    rgb_to_seg,
)

# LoadVolumed is a MONAI transform; everything else here is plain numpy/h5py I/O.
_LAZY_EXPORTS = {"LoadVolumed": "connectomics.data.io.transforms"}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    "read_hdf5",
    "read_hdf5_affinity_threshold",
    "write_hdf5",
    "read_images",
    "read_volume",
    "save_volume",
    "get_vol_shape",
    "volume_exists",
    "LoadVolumed",
    "rgb_to_seg",
]
