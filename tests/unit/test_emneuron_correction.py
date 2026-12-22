"""Exercise the automatic EMNeuron tutorial with a small in-memory ABISS result."""

from pathlib import Path

import numpy as np
import pytest

from connectomics.config import load_config, resolve_default_profiles
from connectomics.decoding.pipeline import apply_decode_pipeline
from connectomics.decoding.registry import DecoderRegistry, get_decoder
from connectomics.utils.decode_spec import resolve_decode_modes_from_cfg

CONFIG = Path(__file__).resolve().parents[2] / "tutorials/neuron_segneuron/neuron_segneuron.yaml"


def test_tutorial_reconnects_only_dominant_interior_contacts():
    cfg = resolve_default_profiles(load_config(CONFIG), mode="test")
    assert not cfg.evaluation.enabled
    assert cfg.inference.window.padding_mode == cfg.data.data_transform.pad_mode == "reflect"
    steps = resolve_decode_modes_from_cfg(cfg)
    assert [s.name for s in steps] == [
        "decode_abiss",
        "reconnect_snemi",
        "reconnect_orphans",
        "agglomerate_guarded",
    ]
    assert steps[0].kwargs["cli_args"]["ws_merge_threshold"] == 0.6
    # Sparse segment IDs must stay intact, including background and border fragments.
    parent = 2**34 + 1
    labels = np.full((24, 64, 64), parent, dtype=np.uint64)
    labels[4:10, 20:30, 10:20] = 13
    labels[:6, 20:30, 35:45] = 27
    labels[0, 0, 0] = 0
    raw = np.zeros((3, *labels.shape), dtype=np.float32)
    raw[0, 4:10, 20:30, 10] = 0.9
    raw[0, :6, 20:30, 35] = 0.9
    original = labels.copy()
    registry = DecoderRegistry()
    registry.register("decode_abiss", lambda data, **kwargs: labels)
    for step in steps[1:]:
        registry.register_graph_op(step.name, get_decoder(step.name))
    saved = []
    result = apply_decode_pipeline(
        raw, steps, registry, on_step_complete=lambda _, step, a: saved.append(a.copy())
    )
    # R6 attaches the interior fragment. Later steps also attach the border one.
    np.testing.assert_array_equal(saved[0], original)
    np.testing.assert_array_equal(saved[1].squeeze(), np.where(original == 13, parent, original))
    np.testing.assert_array_equal(result.squeeze(), np.where(original > 0, parent, 0))
    np.testing.assert_array_equal(labels, original)
    assert result.dtype == labels.dtype
    np.testing.assert_array_equal(
        apply_decode_pipeline(raw * 0, steps, registry).squeeze(), original
    )


@pytest.mark.parametrize("bad", [-1, np.nan, 1.1])
def test_invalid_affinities_fail_before_correction(bad):
    op = get_decoder("reconnect_snemi")
    seg = np.ones((2, 3, 4), dtype=np.uint16)
    with pytest.raises(ValueError):
        op([seg], affinities=np.full((3, *seg.shape), bad))
