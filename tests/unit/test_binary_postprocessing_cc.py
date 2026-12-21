"""Connected-component filtering in ``apply_binary_postprocessing``."""

from __future__ import annotations

import cc3d
import numpy as np
import pytest

from connectomics.config.schema.decoding import (
    BinaryPostprocessingConfig,
    ConnectedComponentsConfig,
)
from connectomics.decoding.postprocess import apply_binary_postprocessing


def _reference(binary: np.ndarray, min_size: int, top_k: int | None) -> np.ndarray:
    """Per-component scans: the definition the lookup-table version must match."""
    labels = cc3d.connected_components(binary, connectivity=6)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    kept = [i for i in range(1, len(sizes)) if min_size <= 0 or sizes[i] >= min_size]
    if top_k is not None and 0 < top_k < len(sizes) - 1:
        largest = set((np.argsort(sizes[1:])[-top_k:] + 1).tolist())
        kept = [i for i in kept if i in largest]
    out = np.zeros(binary.shape, dtype=np.uint8)
    for i in kept:
        out[labels == i] = 1
    return out


@pytest.mark.parametrize(
    "min_size,top_k",
    [(0, None), (20, None), (0, 3), (20, 3), (10**6, None), (0, 10**6), (40, 50)],
)
def test_cc_filter_matches_per_component_reference(min_size, top_k):
    rng = np.random.default_rng(0)
    pred = (rng.random((24, 48, 48)) > 0.72).astype(np.float32)
    config = BinaryPostprocessingConfig(
        enabled=True,
        connected_components=ConnectedComponentsConfig(
            enabled=True, min_size=min_size, top_k=top_k, connectivity=6
        ),
    )
    result = apply_binary_postprocessing(pred, config)
    expected = _reference((pred > 0.5).astype(np.uint8), min_size, top_k)
    assert result.dtype == np.uint8
    assert 0 < expected.sum() < expected.size or min_size == 10**6
    np.testing.assert_array_equal(result, expected)
