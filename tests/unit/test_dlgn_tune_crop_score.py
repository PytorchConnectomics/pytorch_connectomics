import runpy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("em_erl")
nx = pytest.importorskip("networkx")

from connectomics.metrics.nerl import networkx_skeleton_to_erl_graph  # noqa: E402

TUTORIAL = Path(__file__).resolve().parents[2] / "tutorials" / "neuron_dlgn" / "score_tune_crops.py"
cell_nerl = runpy.run_path(str(TUTORIAL))["cell_nerl"]


def test_cell_merge_threshold_with_disconnected_pieces():
    graph = nx.Graph()
    for i in range(6):
        graph.add_node(i, id=i // 3 + 1, index_position=[i, 0, 0])
    graph.add_edges_from([(0, 1), (1, 2), (3, 4), (4, 5)], edge_length=8)
    reference = networkx_skeleton_to_erl_graph(graph, resolution=[8, 8, 30])
    prediction = np.full(6, 41, dtype=np.uint64)
    assert cell_nerl(reference, [13] * 6, prediction, 3) == pytest.approx(1)
    assert cell_nerl(reference, [13] * 3 + [11] * 3, prediction, 3) == pytest.approx(0)
    assert cell_nerl(reference, [13] * 3 + [11] * 3, prediction, 4) == pytest.approx(1)
