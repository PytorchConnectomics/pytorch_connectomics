"""Check the XY E1 recipe without downloading data, checkpoints or labels."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from connectomics.config import load_config
from connectomics.config.pipeline.stage_resolver import resolve_default_profiles
from connectomics.data.processing.affinity import resolve_affinity_channel_groups_from_cfg
from connectomics.decoding.snemi import _compact, _reconnect, decode_snemi
from connectomics.inference.snemi import _normalize_windows, predict_snemi

CONFIG = Path(__file__).resolve().parents[2] / "tutorials/neuron_snemi/neuron_snemi.yaml"


def test_snemi_training_recipe():
    cfg = resolve_default_profiles(load_config(CONFIG), mode="train")
    assert cfg.model.mednext.xy_levels == 2 and not cfg.model.loss.deep_supervision
    assert cfg.optimization.ema.enabled and cfg.optimization.ema.warmup_steps == 500
    assert cfg.optimization.max_epochs * cfg.optimization.n_steps_per_epoch == 16_000
    assert cfg.data.dataloader.batch_size == 20 and not cfg.data.split_enabled
    assert cfg.data.data_transform.pad_size == [0, 0, 0]


def test_normalize_each_window_with_constant_fallback():
    windows = torch.tensor([[2, 4], [5, 5], [40, 80]], dtype=torch.float32).view(3, 1, 1, 1, 2)
    assert _normalize_windows(windows).flatten().tolist() == [0, 1, 0, 0, 0, 1]


def test_tta_recovers_edges_at_window_seams_and_flips():
    cfg = resolve_default_profiles(load_config(CONFIG), mode="test")
    assert not cfg.data.test.label and not cfg.evaluation.enabled
    assert cfg.inference.checkpoint_weights == "ema"
    assert cfg.data.data_transform.pad_size == [16, 80, 80]
    cfg.inference.window.window_size = [8, 32, 32]
    cfg.inference.window.sw_device = "cpu"
    cfg.inference.window.output_device = "cpu"
    cfg.data.data_transform.pad_size = [4, 16, 16]
    offsets = resolve_affinity_channel_groups_from_cfg(cfg)[0][1]

    class EdgeNet(torch.nn.Module):
        def forward(self, x):
            # The sum is invariant to exchanging the two endpoints. Invalid
            # endpoints get a large sentinel to detect incorrect stitching.
            v = x[:, 0]
            out = x.new_full((len(x), len(offsets), *v.shape[1:]), -40)
            for i, (z, y, w) in enumerate(offsets):
                a = v[:, z:, y:, w:]
                b = v[:, : v.size(1) - z, : v.size(2) - y, : v.size(3) - w]
                out[:, i, z:, y:, w:] = a + b
            return out

    bits = np.random.default_rng(17).integers(0, 2, (11, 31, 34), dtype=np.uint8)
    result = predict_snemi(cfg, EdgeNet(), 42 + 80 * bits)
    expected = np.zeros_like(result)
    for i, axis in enumerate((2, 1, 0, 2, 1, 0)):
        step = 1 if i < 3 else 3
        logits = bits.astype(np.float32) + np.roll(bits, step, axis=axis)
        region = [slice(None)] * 3
        region[axis] = slice(step, None)
        expected[i][tuple(region)] = torch.from_numpy(logits[tuple(region)]).sigmoid().numpy()
    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=0)

    # Single-view and after_tta match exact analytic targets; activation_mode="none"
    # skips sigmoid when the network already outputs probabilities.
    cfg_1v = resolve_default_profiles(load_config(CONFIG), mode="test")
    cfg_1v.inference.window.window_size = [8, 32, 32]
    cfg_1v.inference.window.sw_device = "cpu"
    cfg_1v.inference.window.output_device = "cpu"
    cfg_1v.data.data_transform.pad_size = [4, 16, 16]
    cfg_1v.inference.test_time_augmentation.enabled = False
    np.testing.assert_allclose(
        predict_snemi(cfg_1v, EdgeNet(), 42 + 80 * bits), expected, atol=1e-6
    )

    cfg.inference.test_time_augmentation.activation_mode = "after_tta"
    np.testing.assert_allclose(predict_snemi(cfg, EdgeNet(), 42 + 80 * bits), expected, atol=1e-6)

    class SigmoidEdgeNet(EdgeNet):
        def forward(self, x):
            return torch.sigmoid(super().forward(x))

    cfg.inference.test_time_augmentation.activation_mode = "none"
    np.testing.assert_allclose(
        predict_snemi(cfg, SigmoidEdgeNet(), 42 + 80 * bits), expected, atol=1e-6
    )


def test_r6_two_pass_chain_and_border_protection():
    seg = np.ones((32, 80, 80), dtype=np.uint32)
    seg[8:18, 20:30, 20:30] = 2
    seg[8:18, 20:30, 30:40] = 3
    seg[:10, 50:60, 50:60] = 4
    aff = np.zeros((3, *seg.shape), dtype=np.float32)
    aff[0, 8:18, 20:30, 20] = 0.9
    aff[0, 8:18, 20:30, 30] = 0.6
    aff[0, :10, 50:60, 50] = 1.0
    # Flux 90 vs 60 does not meet 2x dominance. A second face raises it to 180.
    np.testing.assert_array_equal(_reconnect(seg, aff), seg)
    aff[1, 8:18, 20, 20:30] = 0.9
    joined = _reconnect(seg, aff)
    # 3 can join 1 only after 2 has joined 1. Segment 4 touches the border.
    np.testing.assert_array_equal(joined, np.where(seg == 4, 4, 1))


def test_abiss_transitive_remap_and_size_order():
    labels = np.array([0, 9, 5, 5, 4, 3, 3], dtype=np.uint64)
    pairs = np.array([[9, 4], [4, 5]], dtype=np.uint64)
    np.testing.assert_array_equal(_compact(labels, pairs), [0, 1, 1, 1, 1, 2, 2])
    with pytest.raises(ValueError, match="Cycle"):
        _compact(labels, np.array([[9, 4], [4, 9]], dtype=np.uint64))


@pytest.mark.skipif("ABISS_BUILD" not in os.environ, reason="requires ws, acme and agg")
def test_abiss_three_executables_on_synthetic_zyx(tmp_path):
    aff = np.full((3, 16, 48, 64), 0.999, dtype=np.float32)
    aff[0, :, :, 0] = aff[1, :, 0, :] = aff[2, 0, :, :] = 0
    aff[0, :, :, 16] = 0.6
    aff[0, :, :, 32] = 0.04
    labels = decode_snemi(aff, Path(os.environ["ABISS_BUILD"]), scratch=tmp_path)
    np.testing.assert_array_equal(labels[:, :, :32], 1)
    np.testing.assert_array_equal(labels[:, :, 32:], 2)
