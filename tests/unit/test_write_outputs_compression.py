"""``write_outputs`` honors ``inference.save_compression`` for HDF5 artifacts."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from connectomics.config import Config
from connectomics.config.schema import TestConfig as HydraTestConfig
from connectomics.inference.output import write_outputs


@pytest.mark.parametrize(
    "setting,expected", [("gzip", "gzip"), ("lzf", "lzf"), (None, None), ("none", None)]
)
def test_write_outputs_uses_configured_compression(tmp_path, setting, expected):
    cfg = Config()
    cfg.test = HydraTestConfig()
    cfg.inference.save_path = str(tmp_path)
    cfg.inference.save_compression = setting
    predictions = np.arange(2 * 4 * 6 * 8, dtype=np.float32).reshape(1, 2, 4, 6, 8)

    write_outputs(cfg, predictions, ["vol"], suffix="prediction", mode="test")

    with h5py.File(tmp_path / "vol" / "prediction.h5", "r") as fh:
        assert fh["main"].compression == expected
        # Byte-shuffle goes with compression: smaller and faster on float predictions.
        assert fh["main"].shuffle is (expected is not None)
        np.testing.assert_array_equal(fh["main"][:], predictions[0])
