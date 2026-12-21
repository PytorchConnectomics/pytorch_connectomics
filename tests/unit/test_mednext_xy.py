"""XY levels use genuine 2D blocks within a 3D MedNeXt preset."""

import pytest
import torch
from torch import nn

from connectomics.config.pipeline import from_dict
from connectomics.models.architectures.dual_view_mednext import build_dual_view_mednext
from connectomics.models.architectures.mednext_models import build_mednext, build_mednext_custom

pytest.importorskip("nnunet_mednext")


def test_default_mednext_keeps_3d_checkpoint_layout():
    cfg = from_dict({"model": {"mednext": {"size": "S"}}})
    assert cfg.model.mednext.xy_levels == 0
    net = build_mednext(cfg)
    assert isinstance(net.model.enc_block_0[0].conv1, nn.Conv3d)
    assert "model.down_0.conv1.weight" in net.state_dict()


def test_xy_matches_separate_sections_and_keeps_coarse_3d_blocks():
    cfg = from_dict({"model": {"mednext": {"xy_levels": 2}, "out_channels": 12}})
    net = build_mednext(cfg)
    trunk = net.model
    assert "model.down_0.block.conv1.weight" in net.state_dict()
    assert isinstance(trunk.down_2.conv1, nn.Conv3d)
    assert isinstance(trunk.up_2.conv1, nn.ConvTranspose3d)
    with torch.no_grad():
        x = trunk.stem(torch.randn(2, 1, 4, 16, 16))
        # Independent forwards check normalization as well as the convolution.
        expected = torch.stack(
            [trunk.enc_block_0(x[:, :, z : z + 1]).squeeze(2) for z in range(4)], dim=2
        )
        torch.testing.assert_close(trunk.enc_block_0(x), expected)
        for i in (0, 1):
            for kind in ("enc_block", "dec_block"):
                for block in getattr(trunk, f"{kind}_{i}"):
                    assert isinstance(block.block.conv1, nn.Conv2d)
            down = getattr(trunk, f"down_{i}")(x)
            assert down.shape[2:] == (4, 8 >> i, 8 >> i)
            assert getattr(trunk, f"up_{i}")(down).shape == x.shape
            x = down

    cfg.model.mednext.checkpoint_style = "outside_block"
    checkpointed = build_mednext(cfg)
    checkpointed.load_state_dict(net.state_dict(), strict=True)
    image = torch.randn(1, 1, 8, 32, 32)
    logits = checkpointed(image)
    assert logits.shape == (1, 12, 8, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(logits, net(image))
    logits.square().mean().backward()
    grad = checkpointed.model.enc_block_0[0].block.conv1.weight.grad
    assert grad is not None and torch.isfinite(grad).all()


@pytest.mark.parametrize(
    "options",
    [
        {"mednext": {"xy_levels": 1}},
        {"mednext": {"xy_levels": 2, "dim": "2d"}},
        {"mednext": {"xy_levels": 2}, "loss": {"deep_supervision": True}},
        {"mednext": {"xy_levels": 2}, "heads": {"affinity": {"out_channels": 3}}},
    ],
)
def test_xy_rejects_incompatible_presets(options):
    with pytest.raises(ValueError, match="xy_levels"):
        build_mednext(from_dict({"model": options}))


@pytest.mark.parametrize("builder", [build_mednext_custom, build_dual_view_mednext])
def test_other_mednext_builders_do_not_silently_ignore_xy_levels(builder):
    cfg = from_dict({"model": {"mednext": {"xy_levels": 2}}})
    with pytest.raises(ValueError, match="xy_levels"):
        builder(cfg)
