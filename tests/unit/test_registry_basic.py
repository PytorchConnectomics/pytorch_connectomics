"""The default builds a real MedNeXt-S, including the trainable output head."""

import torch

from connectomics.config import Config
from connectomics.models.architectures import get_available_architectures
from connectomics.models.architectures.mednext_models import MedNeXtWrapper
from connectomics.models.build import build_model


def test_default_model():
    cfg = Config()
    assert cfg.model.arch.type == "mednext"
    assert cfg.model.mednext.size == "S" and cfg.model.mednext.kernel_size == 3
    assert "mednext" in get_available_architectures()["mednext"]
    model = build_model(cfg)
    assert isinstance(model, MedNeXtWrapper)
    x = torch.randn(1, cfg.model.in_channels, 16, 16, 32)
    out = model(x)
    assert out.shape == (1, cfg.model.out_channels, 16, 16, 32)
    out.mean().backward()
    assert model.model.out_0.conv_out.weight.grad is not None
