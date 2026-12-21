"""Equivalence, determinism, and fork-safety tests for profiling speedups."""

from __future__ import annotations

import math
import multiprocessing
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.data import MetaTensor
from monai.networks.layers import GaussianFilter
from monai.transforms import (
    RandAdjustContrastd as MonaiRandAdjustContrastd,
)
from monai.transforms import (
    RandAffined as MonaiRandAffined,
)
from monai.transforms import (
    RandFlipd as MonaiRandFlipd,
)
from monai.transforms import (
    RandGaussianNoised as MonaiRandGaussianNoised,
)
from monai.transforms import (
    Resample,
)
from scipy.ndimage import maximum_filter, minimum_filter

from connectomics.config import Config, load_config, resolve_default_profiles
from connectomics.data.augmentation._fast_transforms import (
    RandAdjustContrastd,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
)
from connectomics.data.augmentation.spatial import RandElasticd
from connectomics.data.processing.affinity import seg_to_affinity
from connectomics.data.processing.segment import seg_erosion_instance
from connectomics.inference.manager import InferenceManager
from connectomics.training.losses import LossOrchestrator


def _ref_seg_erosion(seg: np.ndarray, tsz_h) -> np.ndarray:
    size: tuple[int, ...]
    if isinstance(tsz_h, (int, np.integer)):
        tsz = 2 * int(tsz_h) + 1
        size = (1, tsz, tsz) if seg.ndim == 3 else (tsz, tsz)
    else:
        size = tuple(2 * int(t) + 1 for t in tsz_h)
    big = np.iinfo(seg.dtype).max if np.issubdtype(seg.dtype, np.integer) else np.inf
    wmax = maximum_filter(seg, size=size, mode="reflect")
    wmin = minimum_filter(np.where(seg > 0, seg, big), size=size, mode="reflect")
    keep = (wmax == wmin) | (seg < 0)
    return (seg * keep).astype(seg.dtype, copy=False)


@pytest.mark.parametrize(
    "dtype,low,high",
    [
        (np.int16, -1, 40),
        (np.uint16, 0, 40000),
        (np.int32, -1, 500),
        (np.int32, 0, 100000),
        (np.int64, -1, 1 << 35),
        (np.float32, -1, 500),
        (np.float64, -1, 500),
    ],
)
@pytest.mark.parametrize("shape", [(16, 16), (4, 16, 16)])
@pytest.mark.parametrize("tsz_h", [0, 1, 2])
def test_seg_erosion_instance_bit_exact_against_scipy(dtype, low, high, shape, tsz_h):
    rng = np.random.default_rng(123)
    if np.issubdtype(dtype, np.integer):
        seg = rng.integers(low, min(high, low + 20), size=shape, dtype=dtype)
        if high > 40000:
            # Place large ID in the interior so border assignment below does not overwrite it.
            seg[(0,) * (seg.ndim - 2) + (2, 2)] = dtype(high - 1)
    else:
        seg = rng.integers(low, 20, size=shape).astype(dtype)
    # Include boundaries and background
    seg[..., 0] = 0
    seg[..., -1] = 3
    ref = _ref_seg_erosion(seg, tsz_h)
    got = seg_erosion_instance(seg, tsz_h=tsz_h)
    assert got.dtype == ref.dtype
    np.testing.assert_array_equal(got, ref)


def test_seg_erosion_instance_anisotropic_tuple_matches_scipy():
    rng = np.random.default_rng(9)
    seg = rng.integers(-1, 6, size=(6, 12, 12), dtype=np.int32)
    ref = _ref_seg_erosion(seg, (1, 2, 2))
    got = seg_erosion_instance(seg, tsz_h=(1, 2, 2))
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("with_ignore", [False, True])
@pytest.mark.parametrize("mode", ["deepem", "banis"])
def test_seg_to_affinity_fast_paths_bit_exact(dtype, with_ignore, mode):
    if with_ignore and np.issubdtype(dtype, np.unsignedinteger):
        pytest.skip("unsigned dtype cannot hold -1 ignore sentinel")
    rng = np.random.default_rng(7)
    seg = rng.integers(0, 12, size=(8, 16, 16), dtype=dtype)
    if with_ignore:
        seg[0, :3, :3] = -1
        seg[-1, -2:, -2:] = -1
    if dtype == np.int64:
        seg[2, 2, 2] = 1 << 33

    offsets = [
        "1-0-0",
        "0-1-0",
        "0-0-1",
        "2-0-0",
        "0-3-0",
        "0-0-3",
        "3-0-0",
        "0-5-0",
        "0-0-5",
    ]
    got = seg_to_affinity(seg, offsets=offsets, affinity_mode=mode)

    # Independent reference computation
    ref_vals = np.zeros_like(got.values)
    ref_mask = np.zeros_like(got.mask)
    labeled = seg != -1
    for i, off_s in enumerate(offsets):
        dz, dy, dx = (int(v) for v in off_s.split("-"))
        src = (
            slice(None, -dz if dz else None),
            slice(None, -dy if dy else None),
            slice(None, -dx if dx else None),
        )
        dst = (slice(dz, None), slice(dy, None), slice(dx, None))
        store = dst if mode == "deepem" else src
        ref_vals[i][store] = (seg[src] == seg[dst]) & (seg[store] > 0)
        ref_mask[i][store] = labeled[src] & labeled[dst]

    np.testing.assert_array_equal(got.values, ref_vals)
    np.testing.assert_array_equal(got.mask, ref_mask)


def test_rand_elastic_smooth_field_matches_monai_gaussian_filter():
    sigma = 5.5
    magnitude = 12.0
    sp_size = (12, 32, 32)
    el = RandElasticd(keys=["image", "label"], prob=1.0, sigma_range=(sigma, sigma))
    el.set_random_state(seed=17)

    # Capture the exact same noise stream used by _smooth_displacement_3d
    el.set_random_state(seed=17)
    off = el._fast_rng.random((3, *sp_size), dtype=np.float32) * 2.0 - 1.0
    # Reset so _smooth_displacement_3d draws the exact same sequence
    el.set_random_state(seed=17)
    got = el._smooth_displacement_3d(sp_size, sigma, magnitude)

    gf = GaussianFilter(3, sigma, 3.0)
    ref = gf(torch.from_numpy(off).unsqueeze(0))[0].numpy() * magnitude
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=3e-3)


@pytest.mark.parametrize("mag", [12.0, 120.0])
def test_rand_elastic_3d_cv2_matches_torch_grid_sample(mag):
    rng = np.random.default_rng(5)
    sp_size = (10, 28, 28)
    D, H, W = sp_size
    img = rng.random((1, D, H, W), dtype=np.float32)
    lbl = rng.integers(-1, 300, size=(1, D, H, W), dtype=np.int32)

    el = RandElasticd(keys=["image", "label"], prob=1.0, mode=["bilinear", "nearest"])
    el.set_random_state(seed=3)
    disp = el._smooth_displacement_3d(sp_size, sigma=4.5, magnitude=mag)

    # Reference via PyTorch F.grid_sample(padding_mode="reflection")
    grid = el._base_norm_grid(sp_size, torch.device("cpu")).clone()
    disp_t = torch.from_numpy(disp)
    grid[0, ..., 0].add_(disp_t[2], alpha=2.0 / max(2, W))
    grid[0, ..., 1].add_(disp_t[1], alpha=2.0 / max(2, H))
    grid[0, ..., 2].add_(disp_t[0], alpha=2.0 / max(2, D))
    ref_im = F.grid_sample(
        torch.from_numpy(img).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )[0].numpy()
    ref_lb = (
        F.grid_sample(
            torch.from_numpy(lbl.astype(np.float32)).unsqueeze(0),
            grid,
            mode="nearest",
            padding_mode="reflection",
            align_corners=False,
        )[0]
        .numpy()
        .astype(np.int32)
    )

    coords = el._prepare_cv2_coords(disp.copy())
    got_im = el._resample_3d_cv2(img, coords, "bilinear")
    got_lb = el._resample_3d_cv2(lbl, coords, "nearest")

    np.testing.assert_allclose(got_im, ref_im, atol=2e-5)
    assert got_lb.dtype == np.int32
    # Allow at most tiny tie-breaking differences at exact 0.5 boundaries
    mismatch_rate = float((got_lb != ref_lb).mean())
    assert mismatch_rate < 1e-3, f"nearest mismatch rate {mismatch_rate}"


def test_rand_elastic_preserves_large_int64_ids_and_determinism():
    sp_size = (8, 16, 16)
    img = torch.rand(1, *sp_size, dtype=torch.float32)
    big_id = (1 << 40) + 12345
    lbl = torch.full((1, *sp_size), big_id, dtype=torch.int64)
    lbl[:, :, :8, :] = 0

    t1 = RandElasticd(keys=["image", "label"], prob=1.0, mode=["bilinear", "nearest"])
    t2 = RandElasticd(keys=["image", "label"], prob=1.0, mode=["bilinear", "nearest"])
    t1.set_random_state(seed=99)
    t2.set_random_state(seed=99)

    out1 = t1({"image": img.clone(), "label": lbl.clone()})
    out2 = t2({"image": img.clone(), "label": lbl.clone()})
    assert torch.equal(out1["image"], out2["image"])
    assert torch.equal(out1["label"], out2["label"])
    assert out1["label"].dtype == torch.int64
    assert set(out1["label"].unique().tolist()) <= {0, big_id}


def test_fast_rand_affined_matches_monai_float32():
    keys = ("image", "label")
    ref = MonaiRandAffined(
        keys=keys,
        prob=1.0,
        rotate_range=(math.pi,) * 3,
        scale_range=(0.2,) * 3,
        shear_range=(0.5,) * 3,
        mode=("bilinear", "nearest"),
        padding_mode="reflection",
    )
    ref.rand_affine.resampler = Resample(dtype=torch.float32)

    fast = RandAffined(
        keys=keys,
        prob=1.0,
        rotate_range=(math.pi,) * 3,
        scale_range=(0.2,) * 3,
        shear_range=(0.5,) * 3,
        mode=("bilinear", "nearest"),
        padding_mode="reflection",
    )
    assert isinstance(fast, MonaiRandAffined)
    assert type(fast.rand_affine.resampler) is Resample

    g = torch.Generator().manual_seed(0)
    data = {
        "image": torch.rand(1, 20, 24, 22, generator=g),
        "label": torch.randint(0, 5000, (1, 20, 24, 22), generator=g, dtype=torch.int32),
    }
    for seed in range(6):
        ref.set_random_state(seed=seed)
        fast.set_random_state(seed=seed)
        a = ref(dict(data))
        b = fast(dict(data))
        torch.testing.assert_close(b["image"], a["image"].as_tensor(), atol=1e-5, rtol=1e-5)
        assert torch.equal(b["label"], a["label"].as_tensor())


def test_fast_contrast_noise_and_flip_contracts():
    img = torch.rand(1, 8, 16, 16, dtype=torch.float32)
    img[0, 0, 0, 0] = 0.0  # test exact zero boundary in log/exp path

    # Contrast matches MONAI RandAdjustContrastd
    ref_c = MonaiRandAdjustContrastd(keys=["image"], prob=1.0, gamma=(0.5, 1.5))
    fast_c = RandAdjustContrastd(keys=["image"], prob=1.0, gamma=(0.5, 1.5))
    assert isinstance(fast_c, MonaiRandAdjustContrastd)
    for seed in range(4):
        ref_c.set_random_state(seed=seed)
        fast_c.set_random_state(seed=seed)
        out_r = ref_c({"image": img.clone()})["image"].as_tensor()
        out_f = fast_c({"image": img.clone()})["image"]
        torch.testing.assert_close(out_f, out_r, atol=1e-5, rtol=1e-5)

    # Gaussian noise determinism & prob=0 no-op
    n1 = RandGaussianNoised(keys=["image"], prob=1.0, std=0.1, sample_std=True)
    n2 = RandGaussianNoised(keys=["image"], prob=1.0, std=0.1, sample_std=True)
    assert isinstance(n1, MonaiRandGaussianNoised)
    n1.set_random_state(seed=11)
    n2.set_random_state(seed=11)
    o1 = n1({"image": MetaTensor(img.clone())})["image"]
    o2 = n2({"image": MetaTensor(img.clone())})["image"]
    assert isinstance(o1, MetaTensor)
    assert torch.equal(o1.as_tensor(), o2.as_tensor())
    assert not torch.equal(o1.as_tensor(), img)

    n0 = RandGaussianNoised(keys=["image"], prob=0.0, std=0.1)
    assert torch.equal(n0({"image": img.clone()})["image"], img)

    # Fused multi-axis flip
    fl = RandFlipd(keys=["image"], prob=1.0, spatial_axis=0, independent_axes=[0, 1, 2])
    assert isinstance(fl, MonaiRandFlipd)
    flipped = fl({"image": img.clone()})["image"]
    assert torch.equal(flipped, torch.flip(img, dims=[1, 2, 3]))


def _fork_worker_probe(q):
    el = RandElasticd(keys=["image", "label"], prob=1.0, mode=["bilinear", "nearest"])
    el.set_random_state(seed=0)
    sample = {
        "image": np.random.default_rng(0).random((1, 8, 16, 16), dtype=np.float32),
        "label": np.random.default_rng(1).integers(0, 10, (1, 8, 16, 16), dtype=np.int32),
    }
    out = el(sample)
    eroded = seg_erosion_instance(out["label"][0], tsz_h=1)
    q.put(int(eroded.sum()))


def test_elastic_and_erosion_are_fork_safe():
    # Calling both transforms in the parent process must not leave an OpenCV/BLAS
    # thread pool that deadlocks after fork().
    q = multiprocessing.get_context("fork").Queue()
    _fork_worker_probe(q)
    _ = q.get()

    ctx = multiprocessing.get_context("fork")
    procs = [ctx.Process(target=_fork_worker_probe, args=(q,)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=15)
        if p.is_alive():
            p.kill()
            p.join()
            pytest.fail("Forked worker deadlocked after parent elastic/erosion call")
        assert p.exitcode == 0
    results = [q.get(timeout=2) for _ in range(2)]
    assert len(results) == 2


class _Linear12ChModel(nn.Module):
    """Deterministic lightweight 12-channel model sensitive to spatial layout."""

    def __init__(self) -> None:
        super().__init__()
        weights = torch.linspace(-0.5, 0.7, 12).view(1, 12, 1, 1, 1)
        bias = torch.linspace(-0.3, 0.4, 12).view(1, 12, 1, 1, 1)
        self.register_buffer("w", weights)
        self.register_buffer("b", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.w + self.b


@pytest.mark.parametrize("tta_enabled,patch_first", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("channels", [[0, 1, 2], [0, 1, 2, 6, 9, 4]])
def test_inference_early_channel_selection_matches_full_channel_reference(
    monkeypatch, tta_enabled, patch_first, channels
):
    cfg = resolve_default_profiles(
        load_config("tutorials/neuron_snemi/neuron_snemi.yaml"), mode="test"
    )
    cfg.inference.model.select_channel = channels
    cfg.inference.window.window_size = [8, 16, 16]
    cfg.inference.window.sw_batch_size = 4
    cfg.inference.window.keep_input_on_cpu = True
    cfg.inference.window.sw_device = "cpu"
    cfg.inference.window.output_device = "cpu"
    cfg.inference.test_time_augmentation.enabled = tta_enabled
    cfg.inference.test_time_augmentation.patch_first_local = patch_first

    vol = torch.rand(1, 1, 12, 24, 24, generator=torch.Generator().manual_seed(7))
    model = _Linear12ChModel()

    fast_mgr = InferenceManager(cfg, model, model)
    fast_out = fast_mgr.predict_with_tta(vol)

    ref_mgr = InferenceManager(cfg, model, model)
    monkeypatch.setattr(ref_mgr.tta, "_resolve_early_channel_selection", lambda _n: None)
    ref_out = ref_mgr.predict_with_tta(vol)

    assert fast_out.shape == ref_out.shape == (1, len(channels), 12, 24, 24)
    torch.testing.assert_close(fast_out, ref_out, atol=1e-5, rtol=1e-5)
    assert fast_mgr.tta.channel_activation_types == ref_mgr.tta.channel_activation_types


def test_inference_early_channel_selection_disabled_for_softmax():
    cfg = Config()
    cfg.model.out_channels = 4
    cfg.inference.model.select_channel = [0, 1]
    cfg.inference.model.channel_activations = [{"channels": ":", "activation": "softmax"}]
    mgr = InferenceManager(cfg, nn.Identity(), nn.Identity())
    assert mgr.tta._resolve_early_channel_selection(4) is None


def test_sync_free_pos_weight_tensor_matches_reference():
    loss_cfg = SimpleNamespace(
        deep_supervision_clamp_min=-20.0,
        deep_supervision_clamp_max=20.0,
        deep_supervision_weights=None,
        losses=[{"weight": 1.0}],
    )
    cfg = SimpleNamespace(
        model=SimpleNamespace(loss=loss_cfg, heads={}, primary_head=None),
        data=SimpleNamespace(label_transform=SimpleNamespace(targets=[], stack_outputs=True)),
    )
    orch = LossOrchestrator(
        cfg=cfg,
        loss_functions=nn.ModuleList([nn.BCEWithLogitsLoss()]),
        loss_weights=[1.0],
        enable_nan_detection=False,
        debug_on_nan=False,
    )

    g = torch.Generator().manual_seed(42)
    target = (torch.rand(2, 4, 4, 8, 8, generator=g) > 0.7).float()
    mask = torch.rand(2, 4, 4, 8, 8, generator=g) > 0.2

    for valid_mask in (None, mask, mask.float(), torch.zeros_like(mask)):
        got = orch._build_pos_weight_tensor(target, pos_weight="auto", valid_mask=valid_mask)
        # Reference calculation
        v = torch.ones_like(target, dtype=torch.bool) if valid_mask is None else (valid_mask > 0)
        pc = int(torch.count_nonzero((target > 0) & v).item())
        nc = int(torch.count_nonzero((target <= 0) & v).item())
        ref = torch.ones_like(target)
        if pc > 0 and nc > 0:
            vc = float(pc + nc)
            ref.fill_(min(vc / (2.0 * float(nc)), 10.0))
            ref[target > 0] = min(vc / (2.0 * float(pc)), 10.0)
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)

    # Scalar 1.0 and non-1.0
    assert torch.equal(
        orch._build_pos_weight_tensor(target, pos_weight=1.0),
        torch.ones_like(target),
    )
    got_3 = orch._build_pos_weight_tensor(target, pos_weight=3.5)
    ref_3 = torch.where(target > 0, torch.tensor(3.5), torch.tensor(1.0))
    assert torch.equal(got_3, ref_3)


def test_seg_erosion_instance_bool_and_rand_flip_negative_axis():
    """Regressions for PR #22 P1: bool erosion and negative-axis fused RandFlipd."""
    b_np = np.zeros((4, 8, 8), dtype=bool)
    b_np[:, 2:6, 2:6] = True
    got_np = seg_erosion_instance(b_np, tsz_h=1)
    assert got_np.dtype == np.bool_
    np.testing.assert_array_equal(got_np, b_np)
    got_t = seg_erosion_instance(torch.from_numpy(b_np), tsz_h=1)
    assert got_t.dtype == torch.bool and torch.equal(got_t, torch.from_numpy(b_np))

    # Negative spatial axis -1 must flip X (dim 3), never channels (dim 0)
    x = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    flip_neg = RandFlipd(keys=["image"], prob=1.0, independent_axes=(-1,))
    out = flip_neg({"image": x.clone()})["image"]
    assert torch.equal(out, torch.flip(x, dims=[3]))
    assert not torch.equal(out, torch.flip(x, dims=[0]))


def test_rand_adjust_contrast_fallback_does_not_double_randomize():
    """Regression for PR #22 P2: non-floating fallback must preserve prob=0.5 rate."""
    x = torch.randint(0, 100, (1, 4, 8, 8), dtype=torch.int32)
    t = RandAdjustContrastd(keys=["image"], prob=0.5, gamma=(0.5, 1.5))
    applied = 0
    for seed in range(100):
        t.set_random_state(seed=seed)
        t({"image": x.clone()})
        if t._do_transform:
            applied += 1
    assert 35 <= applied <= 65, f"Expected ~50 applications at prob=0.5, got {applied}"


def test_elastic_fallback_and_affine_preserve_large_int64_ids():
    """Regression for PR #22 P1: int64 IDs > 2^24 survive elastic fallback and affine."""
    big_a = (1 << 40) + 12345
    big_b = (1 << 40) + 12346
    img = torch.rand(1, 8, 16, 16, dtype=torch.float32)
    lbl = torch.full((1, 8, 16, 16), big_a, dtype=torch.int64)
    lbl[:, :, :, 8:] = big_b

    # Force grid_sample fallback via padding_mode="border"
    el = RandElasticd(
        keys=["image", "label"],
        prob=1.0,
        sigma_range=(4.0, 4.0),
        magnitude_range=(150.0, 150.0),
        mode=["bilinear", "nearest"],
        padding_mode="border",
    )
    el.set_random_state(seed=3)
    out_el = el({"image": img.clone(), "label": lbl.clone()})
    assert out_el["label"].dtype == torch.int64
    assert set(out_el["label"].unique().tolist()) <= {big_a, big_b}

    # RandAffined both when applied (prob=1) and skipped (prob=0)
    for prob in (0.0, 1.0):
        aff = RandAffined(
            keys=["image", "label"],
            prob=prob,
            rotate_range=(0.2, 0.2, 0.2),
            scale_range=(0.1, 0.1, 0.1),
            mode=("bilinear", "nearest"),
            padding_mode="reflection",
        )
        aff.set_random_state(seed=5)
        out_aff = aff({"image": img.clone(), "label": lbl.clone()})
        assert out_aff["label"].dtype == torch.int64
        assert set(out_aff["label"].unique().tolist()) <= {big_a, big_b}


def test_sliding_window_no_singleton_aliasing_and_list_overlap():
    """Regressions for PR #22 P1/P2: singleton patch must not alias source; list overlap hashable."""
    from connectomics.inference.window import EagerSlidingWindowEngine

    src = torch.zeros(1, 1, 8, 8, 8, dtype=torch.float32)

    def mutating_net(x: torch.Tensor) -> torch.Tensor:
        x.add_(1.0)
        return x.clone()

    engine = EagerSlidingWindowEngine(
        roi_size=(8, 8, 8),
        sw_batch_size=1,
        overlap=[0.5, 0.5, 0.5],
        mode="constant",
        padding_mode="constant",
        cval=0.0,
        sw_device="cpu",
        output_device="cpu",
    )
    ws: dict = {}
    out1 = engine(inputs=src, network=mutating_net, _workspace=ws)
    out2 = engine(inputs=src, network=mutating_net, _workspace=ws)
    assert torch.equal(src, torch.zeros_like(src))
    assert torch.equal(out1, torch.ones_like(out1))
    assert torch.equal(out2, torch.ones_like(out2))


def test_early_channel_selection_validates_runtime_channel_width():
    """Regression for PR #22 P1: select_channel=[-1] must use actual runtime channel count."""
    from connectomics.inference.tta import TTAPredictor
    from connectomics.inference.window import EagerSlidingWindowEngine

    cfg = SimpleNamespace(
        model=SimpleNamespace(out_channels=3, heads={}, primary_head=None),
        data=SimpleNamespace(label_transform=SimpleNamespace(targets=[])),
        inference=SimpleNamespace(
            model=SimpleNamespace(
                select_channel=[-1],
                channel_activations=None,
                output_dtype="float32",
                output_head=None,
            ),
            window=SimpleNamespace(keep_input_on_cpu=False),
            test_time_augmentation=SimpleNamespace(
                enabled=True,
                flip_axes=[0],
                select_channel=[-1],
                ensemble_mode="mean",
                apply_mask=False,
                distributed_sharding=False,
                empty_cache_interval=0,
            ),
        ),
    )

    def four_channel_net(x: torch.Tensor) -> torch.Tensor:
        # Actual runtime model outputs 4 distinct channels despite cfg.model.out_channels=3.
        return torch.cat([torch.full_like(x, float(c)) for c in range(4)], dim=1)

    engine = EagerSlidingWindowEngine(
        roi_size=(4, 4, 4),
        sw_batch_size=1,
        overlap=0.0,
        mode="constant",
        padding_mode="constant",
        cval=0.0,
        sw_device="cpu",
        output_device="cpu",
    )
    vol = torch.zeros(1, 1, 4, 4, 4)

    # TTA enabled
    pred_tta = TTAPredictor(cfg, engine, four_channel_net).predict(vol)
    assert pred_tta.shape == (1, 1, 4, 4, 4)
    assert torch.allclose(pred_tta, torch.full_like(pred_tta, 3.0))

    # TTA disabled
    cfg.inference.test_time_augmentation.enabled = False
    pred_no_tta = TTAPredictor(cfg, engine, four_channel_net).predict(vol)
    assert pred_no_tta.shape == (1, 1, 4, 4, 4)
    assert torch.allclose(pred_no_tta, torch.full_like(pred_no_tta, 3.0))


def test_uint16_nearest_zero_pad_mixed_bf16_elastic_and_voxel_reflection():
    """Regressions for PR #24 P1 #10 & P3: uint16 fill, mixed int64+bf16 elastic, voxel reflection."""
    from connectomics.data.augmentation._fast_transforms import _sample_nearest_int_3d
    from connectomics.data.augmentation.spatial import ResizeByFactord

    # 1) uint16 nearest sampling with zero padding must not raise NotImplementedError on CPU
    if hasattr(torch, "uint16"):
        src_u16 = torch.arange(1, 28, dtype=torch.int32).to(torch.uint16).reshape(1, 3, 3, 3)
        grid_oob = torch.zeros(1, 3, 3, 3, 3, dtype=torch.float32)
        grid_oob[0, 0, 0, 0, 0] = 2.5  # out of bounds
        out_u16 = _sample_nearest_int_3d(src_u16, grid_oob, "zeros")
        assert out_u16.dtype == torch.uint16
        assert int(out_u16[0, 0, 0, 0]) == 0

    # 2) Reflection parity at width=3, norm_coord=1.666666746 (voxel-space reflection before round)
    src_ref = torch.tensor([[[[1, 2, 3]]]], dtype=torch.int64)  # (C=1, D=1, H=1, W=3)
    grid_ref = torch.tensor([[[[[1.666666746, 0.0, 0.0]]]]], dtype=torch.float32)
    out_int = _sample_nearest_int_3d(src_ref, grid_ref, "reflection")
    out_pt = torch.nn.functional.grid_sample(
        src_ref.float().unsqueeze(0),
        grid_ref,
        mode="nearest",
        padding_mode="reflection",
        align_corners=False,
    )[0].to(torch.int64)
    assert int(out_int[0, 0, 0, 0]) == int(out_pt[0, 0, 0, 0]) == 3

    # 3) Zero-magnitude elastic with mixed int64 + bfloat16 must not mutate disp across keys
    img_bf16 = torch.arange(256, dtype=torch.float32).reshape(1, 4, 8, 8).to(torch.bfloat16)
    lbl_i64 = torch.full((1, 4, 8, 8), (1 << 35) + 7, dtype=torch.int64)
    for keys, modes in (
        (["label", "image"], ["nearest", "bilinear"]),
        (["image", "label"], ["bilinear", "nearest"]),
    ):
        el = RandElasticd(
            keys=keys,
            prob=1.0,
            sigma_range=(4.0, 4.0),
            magnitude_range=(0.0, 0.0),
            mode=modes,
        )
        el.set_random_state(seed=1)
        out_el = el({"label": lbl_i64.clone(), "image": img_bf16.clone()})
        assert torch.equal(out_el["image"], img_bf16)
        assert torch.equal(out_el["label"], lbl_i64)

    # 4) ResizeByFactord nearest must preserve int64 IDs > 2^24 AND match F.interpolate alignment
    big_id = 16_777_217
    rs = ResizeByFactord(keys=["label"], scale_factors=[0.5, 0.5, 0.5], mode="nearest")
    out_rs = rs({"label": torch.full((1, 4, 4, 4), big_id, dtype=torch.int64)})
    assert out_rs["label"].dtype == torch.int64
    assert torch.all(out_rs["label"] == big_id)

    # N5: non-integer scale_factor alignment matches float F.interpolate(scale_factor=...) bit-for-bit
    ramp = torch.arange(9 * 10 * 11, dtype=torch.int64).reshape(1, 9, 10, 11)
    rs_mix = ResizeByFactord(
        keys=["label", "image"], scale_factors=[0.3, 0.75, 1.4], mode="nearest"
    )
    out_mix = rs_mix({"label": ramp, "image": ramp.float()})
    assert torch.equal(out_mix["label"], out_mix["image"].to(torch.int64))


def test_tta_predictor_rejects_inconsistent_channel_width_across_windows():
    """Regression for PR #24 P2: runtime channel width must be checked on every sliding window."""
    from connectomics.inference.tta import TTAPredictor
    from connectomics.inference.window import EagerSlidingWindowEngine

    cfg = SimpleNamespace(
        model=SimpleNamespace(out_channels=3, heads={}, primary_head=None),
        data=SimpleNamespace(label_transform=SimpleNamespace(targets=[])),
        inference=SimpleNamespace(
            model=SimpleNamespace(
                select_channel=[-1],
                channel_activations=None,
                output_dtype="float32",
                output_head=None,
            ),
            window=SimpleNamespace(keep_input_on_cpu=False),
            test_time_augmentation=SimpleNamespace(
                enabled=False,
                flip_axes=[],
                select_channel=[-1],
                ensemble_mode="mean",
                apply_mask=False,
                distributed_sharding=False,
                empty_cache_interval=0,
            ),
        ),
    )

    calls = {"n": 0}

    def unstable_net(x: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        ch = 3 if calls["n"] == 1 else 4
        return torch.zeros((x.shape[0], ch, *x.shape[2:]), dtype=x.dtype, device=x.device)

    engine = EagerSlidingWindowEngine(
        roi_size=(4, 4, 4),
        sw_batch_size=1,
        overlap=0.0,
        mode="constant",
        padding_mode="constant",
        cval=0.0,
        sw_device="cpu",
        output_device="cpu",
    )
    vol = torch.zeros(1, 1, 4, 4, 8)  # 2 non-overlapping windows
    with pytest.raises(RuntimeError, match="Inconsistent runtime model output channels"):
        TTAPredictor(cfg, engine, unstable_net).predict(vol)


@pytest.mark.parametrize("windows,sizes", [(4, [2, 2]), (5, [2, 2, 1]), (1, [1])])
def test_eager_probe_and_channels_last(windows, sizes):
    cfg = Config()
    cfg.model.channels_last_3d = True
    cfg.inference.window.window_size = [2, 2, 2]
    cfg.inference.window.sw_batch_size = 2
    cfg.inference.window.overlap = 0.0
    cfg.inference.window.blending = "constant"
    model = nn.Conv3d(2, 3, 3, padding=1)
    seen = []

    def forward(x):
        assert torch.is_inference_mode_enabled()
        assert x.is_contiguous(memory_format=torch.channels_last_3d)
        assert model.weight.is_contiguous(memory_format=torch.channels_last_3d)
        seen.append(len(x))
        return x

    manager = InferenceManager(cfg, model, forward)
    x = torch.randn(1, 2, 2, 2, windows * 2)
    assert torch.equal(manager.predict_with_tta(x), x)
    assert seen == sizes


def test_channels_last_3d_training_and_mixed_models():
    from connectomics.models.architectures.rsunet import RSUNet
    from connectomics.models.memory_format import apply_channels_last_3d, to_channels_last_3d_if_5d
    from connectomics.training.lightning.model import ConnectomicsModule

    cfg = Config()
    cfg.model.channels_last_3d = True
    x = torch.rand(1, 2, 4, 8, 8)
    for model in (nn.Conv3d(2, 3, 3), nn.ConvTranspose3d(2, 3, 3), RSUNet(2, 3, width=[4, 8])):
        model.eval()
        expected = model(x)
        module = ConnectomicsModule(cfg, model=model, skip_loss=True)
        module.configure_model()
        seen = []
        model.register_forward_pre_hook(
            lambda _, args, seen=seen: seen.append(
                args[0].is_contiguous(memory_format=torch.channels_last_3d)
            )
        )
        torch.testing.assert_close(module(x), expected, atol=1e-5, rtol=1e-5)
        assert seen == [True]
        for layer in model.modules():
            if isinstance(layer, (nn.Conv3d, nn.ConvTranspose3d)):
                assert layer.weight.is_contiguous(memory_format=torch.channels_last_3d)
    conv = nn.Conv2d(2, 4, 3)
    image = x[:, :, 0]
    expected = conv(image)
    stride = conv.weight.stride()
    assert to_channels_last_3d_if_5d(image, True) is image
    apply_channels_last_3d(conv)
    mixed = apply_channels_last_3d(nn.ModuleList([conv, nn.Conv3d(2, 4, 3)]))
    assert conv.weight.stride() == stride
    torch.testing.assert_close(mixed[0](image), expected)
    assert mixed[1](x).shape == (1, 4, 2, 6, 6)


def _pruning_cfg():
    cfg = Config()
    cfg.model.out_channels = 6
    cfg.inference.model.select_channel = [5, 1, 3]
    cfg.inference.model.channel_activations = [
        {"channels": "0:3", "activation": "sigmoid"},
        {"channels": "3:6", "activation": "none"},
    ]
    cfg.inference.model.prune_output_channels = True
    return cfg


def _pruning_model(kind):
    from monai.networks.nets import BasicUNet

    from connectomics.models.architectures.mednext_models import MedNeXtWrapper
    from connectomics.models.architectures.monai_models import MONAIModelWrapper
    from connectomics.models.architectures.rsunet import RSUNet

    if kind == "mednext":
        mednext = pytest.importorskip("nnunet_mednext")
        base = mednext.MedNeXt(1, 2, 6, kernel_size=3, block_counts=[1] * 9, deep_supervision=True)
        return MedNeXtWrapper(base, deep_supervision=True), (16, 16, 32)
    if kind == "monai":
        return MONAIModelWrapper(
            BasicUNet(spatial_dims=2, in_channels=1, out_channels=6, features=(2, 2, 4, 4, 8, 2))
        ), (1, 32, 32)
    if kind in ("rsunet", "runtime"):
        return RSUNet(1, 6, width=[4, 8]), (4, 8, 8)
    return nn.Conv3d(1, 6, 1), (4, 8, 8)


@pytest.mark.parametrize("kind", ["conv", "rsunet", "mednext", "monai", "runtime"])
@pytest.mark.parametrize("selection", [[1, 2], [0, 2, 4], [5, 1, 3]])
def test_output_pruning_executes_compact_conv_and_restores(monkeypatch, kind, selection):
    from connectomics.inference.channel_pruning import resolve_prunable_forward
    from connectomics.inference.tta import TTAPredictor
    from connectomics.runtime.test_context import resolve_runtime_forward_fn
    from connectomics.training.lightning.model import ConnectomicsModule

    cfg = _pruning_cfg()
    cfg.inference.model.select_channel = selection
    model, size = _pruning_model(kind)
    model.eval()
    fn = (
        resolve_runtime_forward_fn(ConnectomicsModule(cfg, model, skip_loss=True))
        if kind == "runtime"
        else model
    )
    target = resolve_prunable_forward(fn)
    assert target is not None
    orig = target.conv
    saved = {k: v.clone() for k, v in orig.state_dict().items()}
    x = torch.rand(1, 1, *size)
    predictor = TTAPredictor(cfg, None, fn)
    cfg.inference.model.prune_output_channels = False
    expected = predictor.predict(x)
    cfg.inference.model.prune_output_channels = True
    calls = []
    op = {nn.Conv3d: "conv3d", nn.ConvTranspose3d: "conv_transpose3d", nn.Conv2d: "conv2d"}[
        type(orig)
    ]
    kernel = getattr(F, op)
    kept = saved["weight"].index_select(target.weight_out_dim, torch.tensor(sorted(selection)))

    def observe(inputs, weight, *args, **kwargs):
        if torch.equal(weight, kept):
            active = (
                getattr(target.parent, target.attr)
                if target.parent is not None
                else predictor.forward_fn
            )
            assert active is not orig and active.weight is weight
            calls.append(active.out_channels)
            assert torch.is_inference_mode_enabled()
            if fail:
                raise RuntimeError("terminal failure")
        return kernel(inputs, weight, *args, **kwargs)

    monkeypatch.setattr(F, op, observe)
    for fail in [False, True]:
        if fail:
            with pytest.raises(RuntimeError, match="terminal failure"):
                predictor.predict(x)
        else:
            torch.testing.assert_close(predictor.predict(x), expected, atol=1e-5, rtol=1e-5)
        assert calls.pop() == len(selection)
        assert predictor.forward_fn is fn and resolve_prunable_forward(fn).conv is orig
        assert all(torch.equal(value, saved[key]) for key, value in orig.state_dict().items())


@pytest.mark.parametrize("patch_first", [True, False])
def test_pruning_affinity_union_remaps_views(monkeypatch, patch_first):
    cfg = _pruning_cfg()
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2]],
                "affinity_mode": "banis",
            },
        }
    ]
    cfg.inference.model.select_channel = [5, 1, 3]
    cfg.inference.window.window_size = [4, 8, 8]
    cfg.inference.window.sw_batch_size = 2
    tta = cfg.inference.test_time_augmentation
    tta.enabled = True
    tta.flip_axes = [1]
    tta.rotation90_axes = [[1, 2]]
    tta.patch_first_local = patch_first
    model = nn.Conv3d(1, 6, 1)
    x = torch.rand(1, 1, 4, 12, 12)
    cfg.inference.model.prune_output_channels = False
    expected = InferenceManager(cfg, model, model).predict_with_tta(x)
    cfg.inference.model.prune_output_channels = True
    widths = []
    original = F.conv3d

    def observe(inputs, weight, *args, **kwargs):
        widths.append(weight.shape[0])
        return original(inputs, weight, *args, **kwargs)

    monkeypatch.setattr(F, "conv3d", observe)
    actual = InferenceManager(cfg, model, model.forward).predict_with_tta(x)
    assert widths and set(widths) == {5}
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("enabled", [True, False])
def test_runtime_module_hook_is_preserved(enabled):
    from connectomics.runtime.test_context import resolve_runtime_forward_fn
    from connectomics.training.lightning.model import ConnectomicsModule

    cfg = _pruning_cfg()
    cfg.inference.model.prune_output_channels = enabled
    model = nn.Conv3d(1, 6, 1)
    module = ConnectomicsModule(cfg, model, skip_loss=True)
    module.register_forward_hook(lambda mod, inputs, output: output + 9)
    fn = resolve_runtime_forward_fn(module)
    assert fn is module
    x = torch.rand(1, 1, 2, 2, 2)
    torch.testing.assert_close(fn(x), model(x) + 9)


@pytest.mark.parametrize("unsupported", [True, False])
def test_runtime_fallback_invokes_original_module(unsupported):
    import sys

    from connectomics.inference.tta import TTAPredictor
    from connectomics.runtime.test_context import resolve_runtime_forward_fn
    from connectomics.training.lightning.model import ConnectomicsModule

    cfg = _pruning_cfg()
    model = nn.Conv3d(1, 6, 1)
    if unsupported:
        model = nn.Sequential(model)
    else:
        cfg.inference.model.channel_activations = [{"channels": ":", "activation": "softmax"}]
    module = ConnectomicsModule(cfg, model, skip_loss=True)
    fn = resolve_runtime_forward_fn(module)
    x = torch.rand(1, 1, 3, 3, 3)
    calls = []

    def record(frame, event, arg):
        if event == "call" and frame.f_code is ConnectomicsModule.forward.__code__:
            calls.append(frame.f_locals["self"])

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        fn(x)
        output = TTAPredictor(cfg, None, fn).predict(x)
    finally:
        sys.setprofile(previous)
    assert calls == [module, module]
    torch.testing.assert_close(output, TTAPredictor(cfg, None, module).predict(x))


def test_pruning_rejects_opaque_or_modified_callables(monkeypatch):
    from functools import partial

    from connectomics.inference.channel_pruning import (
        PrunableModelForward,
        resolve_prunable_forward,
    )
    from connectomics.models.architectures.mednext_models import MedNeXtMultiHeadWrapper
    from connectomics.models.architectures.rsunet import RSUNet
    from connectomics.runtime.test_context import resolve_runtime_forward_fn
    from connectomics.training.lightning.model import ConnectomicsModule

    class CustomConv(nn.Conv3d):
        def _conv_forward(self, *args):
            return super()._conv_forward(*args).softmax(1)

    class CustomRSUNet(RSUNet):
        def forward(self, x):
            return super().forward(x).softmax(1)

    class CustomCall(nn.Conv3d):
        def __call__(self, x):
            return super().__call__(x) + 1

    model = RSUNet(1, 6, width=[4, 8])
    conv = model.output_head
    multi = MedNeXtMultiHeadWrapper.__new__(MedNeXtMultiHeadWrapper)
    nn.Module.__init__(multi)
    for fn in (
        lambda x: model(x).softmax(1),
        partial(model),
        nn.Sequential(model),
        multi,
        CustomRSUNet(1, 6, width=[4, 8]),
        CustomConv(1, 6, 1),
        CustomCall(1, 6, 1),
        nn.Conv3d(2, 6, 1, groups=2),
        nn.Identity(),
    ):
        assert resolve_prunable_forward(fn) is None

    module = ConnectomicsModule(_pruning_cfg(), model, skip_loss=True)
    bound = resolve_runtime_forward_fn(module)
    assert isinstance(bound, PrunableModelForward)
    for obj, name in (
        (RSUNet, "forward"),
        (nn.Conv3d, "_conv_forward"),
        (model, "forward"),
        (conv, "_conv_forward"),
        (conv, "_compiled_call_impl"),
        (model, "_call_impl"),
        (PrunableModelForward, "__call__"),
        (ConnectomicsModule, "forward"),
        (module, "_model_compiled"),
        (module, "forward"),
        (module, "_call_impl"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, name, lambda *args: None)
            assert resolve_prunable_forward(bound) is None
        assert resolve_prunable_forward(bound).conv is conv
    for register in (
        model.register_forward_hook,
        conv.register_forward_pre_hook,
        module.register_forward_hook,
        nn.modules.module.register_module_forward_hook,
        nn.modules.module.register_module_forward_pre_hook,
    ):
        handle = register(lambda *args: None)
        try:
            assert resolve_prunable_forward(bound) is None
        finally:
            handle.remove()


@pytest.mark.parametrize("layer", [nn.Conv2d, nn.ConvTranspose2d, nn.Conv3d, nn.ConvTranspose3d])
def test_pruned_standalone_bound_and_runtime_convs(layer):
    from connectomics.inference.channel_pruning import (
        PrunableModelForward,
        pruned_output_conv_context,
        resolve_prunable_forward,
    )
    from connectomics.runtime.test_context import resolve_runtime_forward_fn
    from connectomics.training.lightning.model import ConnectomicsModule

    conv = layer(2, 6, 3, padding=1, bias=False)
    cfg = _pruning_cfg()
    cfg.model.channels_last_3d = True
    module = ConnectomicsModule(cfg, conv, skip_loss=True)
    module.configure_model()
    x = torch.randn(1, 2, *([4] * (conv.weight.ndim - 2)))
    expected = conv(x)[:, [1, 3, 5]]
    for fn in (conv.forward, resolve_runtime_forward_fn(module)):
        assert resolve_prunable_forward(fn).conv is conv
        with pruned_output_conv_context(fn, [1, 3, 5]) as active:
            clone = active.model if isinstance(active, PrunableModelForward) else active
            assert clone is not conv and clone.out_channels == 3
            torch.testing.assert_close(active(x), expected, atol=1e-5, rtol=1e-5)
        assert conv.out_channels == 6 and module.model is conv


def test_autocast_and_pruning_preserve_float32_activations(monkeypatch):
    from connectomics.inference.tta import TTAPredictor

    cfg = _pruning_cfg()
    cfg.inference.window.autocast_dtype = "bfloat16"
    model = nn.Conv3d(1, 6, 1)
    x = torch.rand(1, 1, 4, 4, 4)
    reference = TTAPredictor(cfg, None, lambda t: model(t)).predict(x)
    kernel = F.conv3d
    seen = []

    def record(inputs, weight, *args, **kwargs):
        result = kernel(inputs, weight, *args, **kwargs)
        seen.append((weight.shape[0], result.dtype))
        return result

    monkeypatch.setattr(F, "conv3d", record)
    result = TTAPredictor(cfg, None, model).predict(x)
    assert seen == [(3, torch.bfloat16)]
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, reference)
