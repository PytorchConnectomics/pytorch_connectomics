"""Tiled affinity inference: views, seams, storage form, resume and shards."""

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from connectomics.chunked.run import BlockRunConfigMismatch
from connectomics.config import load_config
from connectomics.config.pipeline.stage_resolver import resolve_default_profiles
from connectomics.data.processing.affinity import resolve_affinity_channel_groups_from_cfg
from connectomics.error_correction.affinity import banis_to_abiss, restore_sigmoid
from connectomics.inference.affinity_tiles import predict_affinity_tiles

CONFIG = Path(__file__).resolve().parents[2] / "tutorials/neuron_snemi/neuron_snemi.yaml"


@pytest.fixture
def cfg():
    cfg = resolve_default_profiles(load_config(CONFIG), mode="test")
    cfg.inference.window.overlap = 0.25
    cfg.inference.window.window_size = [8, 32, 32]
    cfg.data.data_transform.pad_size = [4, 16, 16]
    return cfg


def edge_net(cfg):
    offsets = resolve_affinity_channel_groups_from_cfg(cfg)[0][1]

    def network(x):
        v = x[:, 0]
        out = x.new_full((len(x), len(offsets), *v.shape[1:]), -40)
        for i, (z, y, w) in enumerate(offsets):
            a = v[:, z:, y:, w:]
            b = v[:, : v.size(1) - z, : v.size(2) - y, : v.size(3) - w]
            # Axis-dependent values expose a channel swapped under rotation.
            out[:, i, z:, y:, w:] = a + b + (1 if z else 0)
        return out

    return network


def join(folder, shape):
    out = np.full((3, *shape), np.nan, dtype=np.float32)
    for path in folder.glob("chunk_*.h5"):
        z, y, x = (int(p[1:]) for p in path.stem.split("_")[1:])
        with h5py.File(path) as f:
            data = f["main"][:]
            assert f["main"].attrs["affinity_convention"] == "banis" and data.dtype == np.float16
        d, h, w = data.shape[1:]
        out[:, z * 7 :, y * 20 :, x * 20 :][:, :d, :h, :w] = data
    return out


def test_edges_across_views_windows_and_tiles_match_the_volume(cfg, tmp_path):
    bits = np.random.default_rng(17).integers(0, 2, (11, 31, 34), dtype=np.uint8)
    args = (cfg, edge_net(cfg), 42 + 80 * bits)
    kwargs = {"tile": (7, 20, 20), "device": "cpu", "run_id": "a"}
    assert predict_affinity_tiles(*args, tmp_path / "aff", shard=(0, 2), **kwargs) == 4
    assert predict_affinity_tiles(*args, tmp_path / "aff", shard=(1, 2), **kwargs) == 4
    assert predict_affinity_tiles(*args, tmp_path / "aff", **kwargs) == 0
    (tmp_path / "aff.chunks.done/z1_y0_x1.done").unlink()
    assert predict_affinity_tiles(*args, tmp_path / "aff", **kwargs) == 1
    # Read back through the converter used by error correction and ABISS.
    result = banis_to_abiss(restore_sigmoid(join(tmp_path / "aff", bits.shape)))
    expected = np.zeros_like(result)
    for i, axis in enumerate((2, 1, 0)):
        logits = bits.astype(np.float32) + np.roll(bits, 1, axis=axis) + (axis == 0)
        region = [slice(None)] * 3
        region[axis] = slice(1, None)
        expected[i][tuple(region)] = 1 / (1 + np.exp(-logits[tuple(region)]))
    np.testing.assert_allclose(result, expected, atol=2e-3, rtol=0)  # float16 storage
    with pytest.raises(BlockRunConfigMismatch):
        predict_affinity_tiles(*args, tmp_path / "aff", **{**kwargs, "run_id": "b"})


def test_tile_size_does_not_change_probabilities(cfg, tmp_path):
    image = np.random.default_rng(3).integers(0, 255, (11, 31, 34), dtype=np.uint8)
    conv = torch.nn.Conv3d(1, 12, 3, padding=1)

    def run(name, tile):
        predict_affinity_tiles(cfg, conv, image, tmp_path / name, tile=tile, device="cpu")
        return tmp_path / name

    whole = h5py.File(run("whole", (11, 31, 34)) / "chunk_z0_y0_x0.h5")["main"][:]
    np.testing.assert_allclose(join(run("tiles", (7, 20, 20)), image.shape), whole, atol=1e-3)


def test_nonfinite_output_leaves_no_marker(cfg, tmp_path):
    with pytest.raises(ValueError, match="Non-finite"):
        predict_affinity_tiles(
            cfg,
            lambda x: x.new_full((len(x), 12, *x.shape[2:]), float("nan")),
            np.zeros((11, 31, 34), dtype=np.uint8),
            tmp_path / "aff",
            device="cpu",
        )
    assert not list((tmp_path / "aff.chunks.done").glob("*.done"))


def test_views_match_the_reference_predictor_on_an_asymmetric_grid(cfg, tmp_path):
    from connectomics.inference.snemi import predict_snemi

    torch.manual_seed(0)
    conv = torch.nn.Conv3d(1, 12, 3, padding=1)
    image = np.random.default_rng(5).integers(0, 255, (11, 39, 45), dtype=np.uint8)
    cfg.inference.window.sw_device = cfg.inference.window.output_device = "cpu"
    reference = predict_snemi(cfg, conv, image)[:3]
    predict_affinity_tiles(cfg, conv, image, tmp_path / "aff", device="cpu")
    with h5py.File(tmp_path / "aff/chunk_z0_y0_x0.h5") as f:
        result = banis_to_abiss(restore_sigmoid(f["main"][:]))
    # Blend weights are applied before or after the edge shift, so views agree closely, not exactly.
    assert np.abs(result - reference).mean() < 3e-3


@pytest.mark.parametrize("mode", ["after_tta", "none"])
def test_affinity_tiles_activation_modes(cfg, tmp_path, mode):
    bits = np.random.default_rng(17).integers(0, 2, (11, 31, 34), dtype=np.uint8)
    base_net = edge_net(cfg)
    net = (lambda x: torch.sigmoid(base_net(x))) if mode == "none" else base_net
    cfg.inference.test_time_augmentation.activation_mode = mode
    predict_affinity_tiles(cfg, net, 42 + 80 * bits, tmp_path / mode, device="cpu")
    with h5py.File(tmp_path / mode / "chunk_z0_y0_x0.h5") as f:
        result = banis_to_abiss(restore_sigmoid(f["main"][:]))
    expected = np.zeros_like(result)
    for i, axis in enumerate((2, 1, 0)):
        logits = bits.astype(np.float32) + np.roll(bits, 1, axis=axis) + (axis == 0)
        region = [slice(None)] * 3
        region[axis] = slice(1, None)
        expected[i][tuple(region)] = 1 / (1 + np.exp(-logits[tuple(region)]))
    np.testing.assert_allclose(result, expected, atol=2e-3, rtol=0)
