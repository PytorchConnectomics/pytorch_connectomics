"""The released EMNeuron architecture ignores the contrast and brightness of each section."""

from pathlib import Path

import pytest
import torch

from connectomics.config import load_config, resolve_default_profiles
from connectomics.models import build_model

CONFIG = Path(__file__).resolve().parents[2] / "tutorials/neuron_segneuron/neuron_segneuron.yaml"


def _cfg(size="S"):
    cfg = resolve_default_profiles(load_config(CONFIG), mode="train")
    assert cfg.model.arch.type == "retino2d_mednext" and cfg.model.mednext.size == "L"
    assert cfg.optimization.max_steps == 200_000 and cfg.data.dataloader.batch_size == 8
    cfg.model.mednext.size = size
    cfg.model.compile = False
    cfg.model.mednext_depthwise_impl = "native"
    return cfg


def test_sections_can_differ_in_contrast_and_brightness():
    torch.manual_seed(0)
    model = build_model(_cfg()).eval()
    x = torch.rand(1, 1, 16, 32, 32)
    gain = torch.linspace(0.5, 2, 16).view(1, 1, 16, 1, 1)
    offset = torch.linspace(-0.3, 0.3, 16).view(1, 1, 16, 1, 1)
    with torch.no_grad():
        y = model(x)
        assert y.shape == (1, 6, 16, 32, 32)
        torch.testing.assert_close(model(x * gain + offset), y, atol=1e-3, rtol=1e-3)


def test_every_trained_parameter_gets_a_gradient():
    model = build_model(_cfg()).train()
    model(torch.rand(1, 1, 16, 32, 32)).square().mean().backward()
    trained = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert trained and all(p.grad is not None for p in trained.values())


def test_unsupported_trunks_fail_early():
    cfg = _cfg()
    cfg.model.mednext.xy_levels = 2
    with pytest.raises(ValueError, match="single-head 3D"):
        build_model(cfg)
