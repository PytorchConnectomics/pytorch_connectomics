"""Check the PyTC import paths for metrics shared with pytc-bench."""

import numpy as np
import pytest
from pytc_bench.metrics import nerl as bench_nerl
from pytc_bench.metrics.rand import adapted_rand

from connectomics import metrics
from connectomics.metrics import metrics_seg, nerl, segmentation_numpy


def test_adapted_rand_reexports():
    assert segmentation_numpy.adapted_rand is adapted_rand
    assert metrics_seg.adapted_rand is adapted_rand
    assert metrics.adapted_rand is adapted_rand


def test_adapted_rand_all_stats():
    seg = np.array([[0, 1, 1, 2], [0, 1, 3, 3]])
    gt = np.array([[0, 1, 1, 1], [2, 2, 3, 3]])
    assert metrics.adapted_rand(seg, gt, all_stats=True) == (
        0.3493975903614458,
        0.7168141592920354,
        0.5955882352941176,
    )


def test_adapted_rand_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        metrics.adapted_rand(np.ones((1, 2), np.int32), np.ones(2, np.int32))


@pytest.mark.parametrize(("dtype", "max_label"), [(np.uint8, 255), (np.uint16, 65535)])
def test_adapted_rand_at_max_label(dtype, max_label):
    labels = np.array([1, max_label, max_label, 1], dtype=dtype)
    assert metrics.adapted_rand(labels, labels.copy()) == 0.0


def test_nerl_reexports():
    assert nerl.__all__ == [
        "NerlGraphOptions",
        "NerlScoreResult",
        "compute_nerl_score",
        "compute_nerl_score_details",
        "extract_nerl_score_outputs",
        "import_em_erl",
        "load_nerl_graph",
        "networkx_skeleton_to_erl_graph",
        "prepare_nerl_segmentation",
        "reorder_coordinate_axes",
        "skeleton_voi",
    ]
    for name in nerl.__all__:
        assert getattr(nerl, name) is getattr(bench_nerl, name), name
