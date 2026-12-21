"""Smoke benchmark for chunked raw-prediction writes.

Uses the pytest-benchmark ``benchmark`` fixture (with a lightweight fallback in
``tests/conftest.py`` when ``pytest-benchmark`` is not installed) rather than a
flaky wall-clock timeout assertion.
"""

from __future__ import annotations

import h5py
import numpy as np
import torch

from connectomics.config import Config
from connectomics.data.io import write_hdf5
from connectomics.inference.chunked import run_chunked_prediction_inference


def _identity_forward(x: torch.Tensor) -> torch.Tensor:
    return x


def test_chunked_prediction_inference_smoke_throughput(tmp_path, benchmark):
    cfg = Config()
    cfg.data.image_transform.normalize = "none"
    cfg.data.dataloader.patch_size = [3, 3, 3]
    cfg.data.dataloader.batch_size = 1
    cfg.model.output_size = [3, 3, 3]
    cfg.inference.execution.strategy = "chunked"
    cfg.inference.window.window_size = [3, 3, 3]
    cfg.inference.window.overlap = 0.0
    cfg.inference.window.blending = "constant"
    cfg.inference.window.snap_to_edge = True
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.inference.chunking.chunk_size = [2, 4, 4]
    cfg.inference.chunking.halo = [0, 0, 0]
    # Benchmark the materialized stitch; the default writes a virtual dataset.
    cfg.inference.chunking.stitch = "copy"

    image_path = tmp_path / "input.h5"
    output_path = tmp_path / "prediction.h5"
    volume = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    write_hdf5(str(image_path), volume, dataset="main")

    benchmark(
        run_chunked_prediction_inference,
        cfg,
        _identity_forward,
        str(image_path),
        output_path=output_path,
        device="cpu",
    )

    with h5py.File(output_path, "r") as handle:
        assert handle["main"].shape == (1, 4, 5, 6)
        assert handle["main"].chunks == (1, 4, 5, 6)
        assert handle["main"].compression == "gzip"
