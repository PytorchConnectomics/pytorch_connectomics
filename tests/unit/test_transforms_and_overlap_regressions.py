"""Regression tests for transforms and overlap losses across unsigned integer dtypes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from connectomics.models.losses.overlap import DiceLoss
from connectomics.utils.transforms import (
    BorderPadd,
    CacheDataset,
    Compose,
    RandSpatialCropd,
    Resized,
    SpatialPadd,
)


@pytest.mark.parametrize(
    "dtype",
    [torch.bool, torch.uint8, torch.uint16, torch.uint32, torch.uint64],
)
@pytest.mark.parametrize("mode", ["reflect", "replicate", "constant"])
def test_spatial_and_border_pad_support_unsigned_and_bool_tensors(dtype, mode):
    x = torch.arange(24, dtype=torch.int64).reshape(1, 2, 3, 4)
    if dtype == torch.bool:
        x = (x % 2).bool()
    else:
        x = x.to(dtype)

    padded = SpatialPadd("label", (4, 5, 6), mode=mode)({"label": x})["label"]
    assert padded.dtype == dtype
    assert padded.shape == (1, 4, 5, 6)
    torch.testing.assert_close(padded[:, 1:3, 1:4, 1:5], x)

    bordered = BorderPadd("label", (1, 1, 1), mode=mode)({"label": x})["label"]
    assert bordered.dtype == dtype
    assert bordered.shape == (1, 4, 5, 6)
    torch.testing.assert_close(bordered[:, 1:3, 1:4, 1:5], x)


@pytest.mark.parametrize("mode", ["area", "nearest"])
def test_resized_ignores_align_corners_for_non_linear_modes(mode):
    x = np.arange(1 * 4 * 4 * 4, dtype=np.float32).reshape(1, 4, 4, 4)
    out = Resized("image", (2, 2, 2), mode=mode, align_corners=False)({"image": x})["image"]
    assert out.shape == (1, 2, 2, 2)
    assert out.dtype == np.float32


@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64])
def test_dice_loss_masked_target_supports_unsigned_integers(dtype):
    pred = torch.randn(1, 2, 4, 4, 4, requires_grad=True)
    target = torch.ones(1, 1, 4, 4, 4, dtype=dtype)
    valid_t = torch.ones(1, 1, 4, 4, 4, dtype=torch.bool)
    valid_t[0, 0, 0, 0, 0] = False

    loss = DiceLoss(to_onehot_y=True, softmax=True)(pred, target, valid_for_target=valid_t)
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_cache_dataset_crop_isolates_cache_without_full_volume_copy():
    vol = np.arange(1 * 8 * 8 * 8, dtype=np.int32).reshape(1, 8, 8, 8)
    ds = CacheDataset(
        [{"image": vol}],
        transform=Compose([RandSpatialCropd("image", (4, 4, 4))]),
    )
    ds.transform.set_random_state(seed=0)
    sample = ds[0]
    assert sample["image"].shape == (1, 4, 4, 4)
    # In-place mutation on returned patch must never corrupt the cached volume.
    sample["image"][...] = -999
    assert int(ds._cache[0]["image"].min()) == 0


def test_deploy_train_optimizer_and_warmup_cosine_match_master():
    import importlib.util
    from pathlib import Path

    from connectomics.config import load_config, resolve_default_profiles
    from connectomics.training.optimization.build import build_lr_scheduler, build_optimizer

    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "deploy_train_parity", repo / "deploy" / "train" / "train.py"
    )
    assert spec is not None and spec.loader is not None
    dtrain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dtrain)

    recipe_path = repo / "deploy" / "train" / "affinity.yaml"
    dcfg = dtrain.load_recipe(recipe_path)
    dcfg.model.arch.type = "mednext_custom"
    dcfg.model.mednext.base_channels = 4
    dcfg.model.mednext.exp_r = 1
    dcfg.model.mednext.block_counts = [1] * 9
    dcfg.model.compile = False
    dcfg.model.mednext_depthwise_impl = "native"
    dcfg.optimization.optimizer.fused = False

    torch.manual_seed(0)
    m_deploy = dtrain._build_model(dcfg)
    m_master = dtrain._build_model(dcfg)
    m_master.load_state_dict(m_deploy.state_dict())

    mcfg = resolve_default_profiles(load_config(recipe_path), mode="train")
    mcfg.optimization.optimizer.fused = False
    opt_deploy = dtrain._build_optimizer(dcfg, m_deploy)
    opt_master = build_optimizer(mcfg, m_master)
    assert [g["weight_decay"] for g in opt_deploy.param_groups] == [
        g["weight_decay"] for g in opt_master.param_groups
    ]

    # Exact every-epoch LR trajectory parity across all 80 epochs of WarmupCosineLR.
    sch_deploy = dtrain._build_scheduler(dcfg, opt_deploy)
    sch_master = build_lr_scheduler(mcfg, opt_master)
    for epoch in range(int(dcfg.optimization.max_epochs)):
        assert sch_deploy.get_last_lr() == pytest.approx(sch_master.get_last_lr(), rel=1e-12), epoch
        opt_deploy.step()
        opt_master.step()
        sch_deploy.step()
        sch_master.step()

    # Exact 1-step optimizer update parity with identical weights and gradients.
    opt_d2 = dtrain._build_optimizer(dcfg, m_deploy)
    opt_m2 = build_optimizer(mcfg, m_master)
    x = torch.randn(2, 1, 16, 16, 16)
    m_deploy(x).square().mean().backward()
    m_master(x).square().mean().backward()
    opt_d2.step()
    opt_m2.step()
    for (k, p_d), (_, p_m) in zip(m_deploy.named_parameters(), m_master.named_parameters()):
        torch.testing.assert_close(p_d, p_m, msg=f"parameter mismatch: {k}")
