"""Unit, guardrail, equivalence, and characterization tests for connectomics.augment."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from connectomics.augment import (
    ANISO_16_SYMMETRIES,
    ISO_48_SYMMETRIES,
    BoxOcclusion,
    BrightnessContrastGamma,
    Compose,
    CropMargin,
    FIBSEMDegradation,
    FusedSpatialWarp,
    GaussianNoise,
    LostSection,
    OneOf,
    OutOfFocusBlur,
    SectionGap,
    SliceDropAll,
    SliceDropZ,
    SliceShiftAll,
    SliceShiftZ,
    center_crop_5d,
    make_rng,
    normalize_image_gpu,
    relabel_patch_local,
    seg_erosion_instance_gpu,
    seg_to_affinity_gpu,
)
from connectomics.augment.geometry import _apply_exact_symmetry_sample, _symmetry_to_matrix
from connectomics.config import load_config, resolve_default_profiles
from connectomics.data.augmentation.native_adapter import (
    NativeCPUSamplePrep,
    build_native_gpu_pipeline,
    is_native_augmentation_backend,
)
from connectomics.data.processing.affinity import seg_to_affinity
from connectomics.data.processing.segment import seg_erosion_instance
from connectomics.training.lightning.model import ConnectomicsModule

REPO_ROOT = Path(__file__).resolve().parents[2]
AUGMENT_DIR = REPO_ROOT / "connectomics" / "augment"


def test_augment_package_is_strictly_isolated_from_monai_and_pytc():
    """Guardrail: connectomics/augment/ may only import stdlib, numpy, torch, or itself."""
    forbidden_roots = {
        "monai",
        "lightning",
        "pytorch_lightning",
        "omegaconf",
        "cv2",
        "scipy",
        "skimage",
        "imgaug",
        "numba",
    }
    py_files = sorted(AUGMENT_DIR.rglob("*.py"))
    assert len(py_files) >= 6

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, (
                        f"{path.name} imports forbidden {alias.name}"
                    )
                    assert root != "connectomics" or alias.name.startswith("connectomics.augment")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    # Relative imports within connectomics.augment are allowed (level == 1)
                    assert node.level == 1, (
                        f"{path.name} escapes connectomics/augment via level={node.level}"
                    )
                elif node.module is not None:
                    root = node.module.split(".")[0]
                    assert root not in forbidden_roots, (
                        f"{path.name} imports forbidden {node.module}"
                    )
                    assert root != "connectomics" or node.module.startswith("connectomics.augment")


def test_aniso_16_and_iso_48_symmetries_are_unique_orthogonal_and_match_grid_sample():
    # Verify group sizes and uniqueness
    aniso_mats = {
        tuple(_symmetry_to_matrix(p, s).astype(int).ravel()) for p, s in ANISO_16_SYMMETRIES
    }
    iso_mats = {tuple(_symmetry_to_matrix(p, s).astype(int).ravel()) for p, s in ISO_48_SYMMETRIES}
    assert len(aniso_mats) == 16
    assert len(iso_mats) == 48

    # Verify every matrix is orthogonal and matches zero-resample fast path bit-exactly
    cube = torch.arange(1 * 1 * 6 * 6 * 6, dtype=torch.float32).reshape(1, 1, 6, 6, 6)
    warp = FusedSpatialWarp(symmetry="iso3d")
    for perm, signs in ISO_48_SYMMETRIES:
        mat = _symmetry_to_matrix(perm, signs)
        assert np.allclose(mat.T @ mat, np.eye(3))
        assert abs(abs(np.linalg.det(mat)) - 1.0) < 1e-6

        fast_out = _apply_exact_symmetry_sample(cube[0], perm, signs).unsqueeze(0)
        params = {
            "in_shape": (6, 6, 6),
            "out_shape": (6, 6, 6),
            "perms": [perm],
            "signs": [signs],
            "matrices": mat[None, ...],
            "any_continuous": True,
            "any_elastic": False,
            "elastic_active": np.array([False]),
            "elastic_mags": np.array([0.0], dtype=np.float32),
            "elastic_seed": 0,
        }
        grid_out = warp.apply({"image": cube}, params)["image"]
        assert torch.allclose(grid_out, fast_out, atol=1e-5), f"Mismatch for {perm}, {signs}"


def test_overcrop_identity_and_misalignment_use_real_border_pixels():
    # Expanded source (10, 20, 20) -> output (6, 12, 12) (margin = (2, 4, 4))
    img = torch.arange(2 * 1 * 10 * 20 * 20, dtype=torch.float32).reshape(2, 1, 10, 20, 20)
    lbl = torch.arange(1, 1 + 2 * 1 * 10 * 20 * 20, dtype=torch.int32).reshape(2, 1, 10, 20, 20)

    # Identity grid_sample on expanded tensor must equal exact center crop (zero shift/blur)
    warp = FusedSpatialWarp(symmetry="none")
    mat_id = np.repeat(np.eye(3, dtype=np.float32)[None, ...], 2, axis=0)
    params = {
        "in_shape": (10, 20, 20),
        "out_shape": (6, 12, 12),
        "perms": [(0, 1, 2), (0, 1, 2)],
        "signs": [(1, 1, 1), (1, 1, 1)],
        "matrices": mat_id,
        "any_continuous": True,
        "any_elastic": False,
        "elastic_active": np.array([False, False]),
        "elastic_mags": np.array([0.0, 0.0], dtype=np.float32),
        "elastic_seed": 0,
    }
    out = warp.apply({"image": img, "label": lbl}, params)
    assert torch.allclose(out["image"], center_crop_5d(img, (6, 12, 12)), atol=1e-3)
    assert torch.equal(out["label"], center_crop_5d(lbl, (6, 12, 12)))

    # SliceShiftZ inside Compose with over-cropped halo fills shifted border from real halo
    pipe = Compose(
        [
            FusedSpatialWarp(symmetry="none"),
            SliceShiftZ(prob=1.0, displacement=3, slip_prob=1.0),
        ]
    )
    margin = pipe.required_margin((6, 12, 12))
    assert margin == CropMargin(0, 3, 3)
    exp = margin.expand_shape((6, 12, 12))
    ones = torch.ones((2, 1, *exp), dtype=torch.float32)
    res = pipe(
        {"image": ones, "label": ones.to(torch.int32)}, out_shape=(6, 12, 12), rng=make_rng(7)
    )
    # Because the halo has real 1s extending >= displacement beyond out_shape,
    # the cropped output has ZERO black border strips!
    assert tuple(res["image"].shape) == (2, 1, 6, 12, 12)
    assert torch.equal(res["image"], torch.ones((2, 1, 6, 12, 12)))


def test_relabel_patch_local_preserves_large_int64_and_ignore_sentinel():
    seg = np.array(
        [
            [[-1, 0, 10**12 + 1], [10**12 + 2, 10**12 + 1, 0]],
            [[10**12 + 3, -1, 0], [0, 10**12 + 2, 10**12 + 3]],
        ],
        dtype=np.int64,
    )
    relabeled = relabel_patch_local(seg)
    assert relabeled.dtype == np.int32
    assert np.array_equal(relabeled == -1, seg == -1)
    assert np.array_equal(relabeled == 0, seg == 0)
    # Every positive pair of voxels has identical equality relation
    for a in np.ndindex(seg.shape):
        for b in np.ndindex(seg.shape):
            assert (seg[a] == seg[b]) == (relabeled[a] == relabeled[b])

    # Small IDs take fast-path without changing values
    small = np.array([[[0, -1, 42, 999]]], dtype=np.int64)
    small_r = relabel_patch_local(small)
    assert small_r.dtype == np.int32
    assert np.array_equal(small_r, small.astype(np.int32))


def test_relabel_unsigned_ids_and_negative_only_patches():
    seg = np.array([2**64 - 1, 0, 2**63, 2**64 - 1], dtype=np.uint64)
    np.testing.assert_array_equal(relabel_patch_local(seg), [2, 0, 1, 2])
    np.testing.assert_array_equal(relabel_patch_local(np.array([-7, -1, 0])), [-1, -1, 0])


def _exact_kisuk_erosion_ref(seg_3d: np.ndarray, tsz_h) -> np.ndarray:
    """Independent brute-force Kisuk erosion reference (exact for int64 > 2^53)."""
    if isinstance(tsz_h, int):
        half: tuple[int, ...] = (0, tsz_h, tsz_h)
    else:
        half = tuple(int(v) for v in tsz_h)
    padded = np.pad(seg_3d, [(r, r) for r in half], mode="symmetric")
    d, h, w = seg_3d.shape
    out = np.zeros_like(seg_3d)
    for z in range(d):
        for y in range(h):
            for x in range(w):
                val = seg_3d[z, y, x]
                if val < 0:
                    out[z, y, x] = val
                    continue
                if val == 0:
                    continue
                patch = padded[
                    z : z + 2 * half[0] + 1,
                    y : y + 2 * half[1] + 1,
                    x : x + 2 * half[2] + 1,
                ]
                pos = patch[patch > 0]
                if pos.size > 0 and pos.min() == pos.max() == patch.max():
                    out[z, y, x] = val
    return out


@pytest.mark.parametrize("tsz_h", [1, 2, (1, 1, 1)])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_seg_erosion_instance_gpu_matches_cpu_bit_exact(tsz_h, dtype):
    rng = np.random.default_rng(42)
    seg = rng.integers(0, 6, size=(2, 1, 6, 10, 10), dtype=dtype)
    # Inject ignore voxels (-1) and large int64 IDs (> 2^40)
    seg[:, :, 0, :3, :3] = -1
    if dtype == np.int64:
        seg = np.where(seg > 0, seg + (1 << 40), seg)

    gpu_out = seg_erosion_instance_gpu(torch.from_numpy(seg), tsz_h=tsz_h).numpy()
    for b in range(seg.shape[0]):
        ref = _exact_kisuk_erosion_ref(seg[b, 0], tsz_h=tsz_h)
        assert np.array_equal(gpu_out[b, 0], ref), f"Mismatch vs exact ref for {tsz_h}, {dtype}"
        if dtype == np.int32:
            # Also verify bit-exact match with PyTC's SciPy implementation on int32
            # (note: SciPy 1.17 overflows int64.max -> int64.min on border pixels via double).
            cpu_ref = seg_erosion_instance(seg[b, 0], tsz_h=tsz_h)
            assert np.array_equal(gpu_out[b, 0], cpu_ref), f"Mismatch vs CPU for {tsz_h}, {dtype}"


@pytest.mark.parametrize("mode", ["deepem", "banis"])
@pytest.mark.parametrize("has_ignore", [False, True])
def test_seg_to_affinity_gpu_matches_cpu_bit_exact(mode, has_ignore):
    rng = np.random.default_rng(123)
    seg = rng.integers(0, 5, size=(2, 1, 8, 16, 16), dtype=np.int32)
    if has_ignore:
        seg[0, 0, 2:4, :4, :] = -1
        seg[1, 0, :, -2:, -2:] = -1

    offsets = [
        "0-0-1",
        "0-1-0",
        "1-0-0",
        "0-0-3",
        "0-3-0",
        "2-0-0",
        "0-0-9",
        "0-9-0",
        "3-0-0",
    ]
    gpu_vals, gpu_mask = seg_to_affinity_gpu(
        torch.from_numpy(seg), offsets, affinity_mode=mode, output_dtype=torch.bool
    )
    for b in range(seg.shape[0]):
        cpu_aff = seg_to_affinity(seg[b, 0], offsets=offsets, affinity_mode=mode)
        assert np.array_equal(gpu_vals[b].numpy(), cpu_aff.values)
        assert np.array_equal(gpu_mask[b].numpy(), cpu_aff.mask)


def test_all_transforms_oneof_and_seeded_characterization():
    torch.manual_seed(0)
    img = torch.rand(4, 1, 12, 24, 24, dtype=torch.float32)
    lbl = torch.randint(0, 8, (4, 1, 12, 24, 24), dtype=torch.int32)
    lbl[:, :, 0, 0, :4] = -1

    for elastic_mode in ("coarse", "simplex"):
        pipe = Compose(
            [
                FusedSpatialWarp(
                    symmetry="aniso2d",
                    affine_prob=0.75,
                    rotate_range=(0.2, 0.0, 0.0),
                    scale_range=(0.0, 0.1, 0.1),
                    shear_range=(0.0, 0.0, 0.0),
                    elastic_prob=0.75,
                    elastic_mode=elastic_mode,
                    elastic_grid_size=(3, 4, 4),
                    elastic_magnitude_range=(2.0, 4.0),
                ),
                OneOf(
                    [
                        SliceShiftZ(prob=1.0, displacement=3),
                        SliceDropZ(prob=1.0, num_sections=(1, 2)),
                        LostSection(prob=1.0, num_sections=1),
                        OutOfFocusBlur(prob=1.0, sections=(1, 2), kernel_size=5),
                        SectionGap(prob=1.0, num_sections=2),
                    ],
                    prob=1.0,
                ),
                SliceShiftAll(prob=0.5, slice_prob=0.2, shift_magnitude=2),
                SliceDropAll(prob=0.5, slice_prob=0.2),
                BoxOcclusion(prob=0.5, hole_ratio_range=(0.1, 0.2), mode="noise"),
                BrightnessContrastGamma(
                    shift_prob=0.8,
                    shift_offset=0.15,
                    contrast_prob=0.8,
                    contrast_range=(0.7, 1.3),
                    per_slice_2d_prob=0.5,
                ),
                GaussianNoise(prob=0.8, std=0.05, clip_range=(0.0, 1.0)),
                FIBSEMDegradation(prob=0.5),
            ]
        )
        out1 = pipe(
            {"image": img.clone(), "label": lbl.clone()}, out_shape=(8, 16, 16), rng=make_rng(99)
        )
        out2 = pipe(
            {"image": img.clone(), "label": lbl.clone()}, out_shape=(8, 16, 16), rng=make_rng(99)
        )
        out3 = pipe(
            {"image": img.clone(), "label": lbl.clone()}, out_shape=(8, 16, 16), rng=make_rng(100)
        )

        assert tuple(out1["image"].shape) == (4, 1, 8, 16, 16)
        assert tuple(out1["label"].shape) == (4, 1, 8, 16, 16)
        assert out1["label"].dtype == torch.int32
        assert torch.isfinite(out1["image"]).all()
        # Deterministic with same seed, distinct across different seeds
        assert torch.equal(out1["image"], out2["image"])
        assert torch.equal(out1["label"], out2["label"])
        assert not torch.equal(out1["image"], out3["image"])


def test_normalize_image_gpu_modes():
    u8 = torch.tensor([[[[[0, 128, 255]]]]], dtype=torch.uint8)
    n01 = normalize_image_gpu(u8, mode="0-1")
    assert n01.dtype == torch.float32
    assert torch.allclose(n01, torch.tensor([[[[[0.0, 128.0 / 255.0, 1.0]]]]]))

    nz = normalize_image_gpu(u8, mode="normal")
    assert torch.isclose(nz.mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(nz.std(unbiased=False), torch.tensor(1.0), atol=1e-5)

    au8 = normalize_image_gpu(u8, mode="aligned-u8")
    assert torch.isclose(au8[0, 0, 0, 0, -1], torch.tensor(1.0))


@pytest.mark.parametrize(
    ("rel_cfg", "small_patch"),
    [
        ("tutorials/neuron_snemi/neuron_snemi.yaml", [16, 64, 64]),
        ("tutorials/banis.yaml", [32, 32, 32]),
    ],
)
def test_pytc_native_backend_opt_in_end_to_end(rel_cfg, small_patch):
    cfg = resolve_default_profiles(load_config(str(REPO_ROOT / rel_cfg)), mode="train")
    assert not is_native_augmentation_backend(cfg)  # default uses CPU transforms

    cfg.data.augmentation.backend = "native"
    cfg.data.dataloader.patch_size = small_patch
    assert is_native_augmentation_backend(cfg)

    pipeline = build_native_gpu_pipeline(cfg)
    exp_shape = pipeline.expanded_patch_size(small_patch)
    assert all(e >= p for e, p in zip(exp_shape, small_patch))

    # Simulate CPU DataLoader worker prep + batch collation
    prep = NativeCPUSamplePrep()
    rng = np.random.default_rng(7)
    samples = []
    for _ in range(2):
        raw_img = rng.integers(0, 256, size=(1, *exp_shape), dtype=np.uint8)
        raw_lbl = rng.integers(0, 10, size=(1, *exp_shape), dtype=np.int64)
        raw_lbl[0, 0, :2, :2] = -1
        raw_lbl = np.where(raw_lbl > 0, raw_lbl + (1 << 38), raw_lbl)
        samples.append(prep({"image": raw_img, "label": raw_lbl}))

    batch = {
        "image": torch.stack([s["image"] for s in samples], dim=0),
        "label": torch.stack([s["label"] for s in samples], dim=0),
    }
    assert batch["image"].dtype == torch.uint8
    assert batch["label"].dtype == torch.int32

    out = pipeline.apply_gpu_batch(batch, rng=make_rng(123))
    assert tuple(out["image"].shape) == (2, 1, *small_patch)
    assert out["image"].dtype == torch.float32
    assert "label_mask" in out and out["label_mask"].dtype == torch.bool
    assert tuple(out["label"].shape[2:]) == tuple(small_patch)
    assert tuple(out["label_mask"].shape) == tuple(out["label"].shape)

    # Full ConnectomicsModule.training_step integration with a tiny stub model
    out_ch = int(out["label"].shape[1])
    tiny_model = torch.nn.Conv3d(1, out_ch, kernel_size=1)
    module = ConnectomicsModule(cfg, model=tiny_model)
    module.train()
    module.on_fit_start()
    loss = module.training_step(batch, 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert tiny_model.weight.grad is not None and torch.isfinite(tiny_model.weight.grad).all()


def test_two_epoch_trainer_with_visualization_stays_in_train_mode():
    """Regression for PR #23 P0 #1: VisualizationCallback must not leave model in eval() mode."""
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader, Dataset

    from connectomics.training.lightning.callbacks.visualization import VisualizationCallback

    cfg = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/banis.yaml")), mode="train"
    )
    cfg.data.augmentation.backend = "native"
    cfg.data.dataloader.patch_size = [12, 12, 12]
    cfg.data.dataloader.target_context = [0, 0, 0]
    cfg.data.augmentation.overcrop = True

    pipeline = build_native_gpu_pipeline(cfg)
    exp_shape = pipeline.expanded_patch_size()

    class _RawDataset(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return {
                "image": torch.randint(0, 256, (1, *exp_shape), dtype=torch.uint8),
                "label": torch.randint(1, 5, (1, *exp_shape), dtype=torch.int32),
            }

    seen_train_flags: list[bool] = []

    class _TrackingConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(1, 6, kernel_size=1)

        def forward(self, x):
            seen_train_flags.append(bool(self.training))
            return self.conv(x)

    class _DummyLogger(pl.loggers.Logger):
        @property
        def name(self):
            return "dummy"

        @property
        def version(self):
            return "0"

        @property
        def experiment(self):
            class _Exp:
                def add_image(self, *args, **kwargs):
                    pass

            return _Exp()

        def log_hyperparams(self, params):
            pass

        def log_metrics(self, metrics, step=None):
            pass

    model = _TrackingConv()
    module = ConnectomicsModule(cfg, model=model)
    viz_cb = VisualizationCallback(cfg, log_every_n_epochs=1)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=2,
        logger=_DummyLogger(),
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[viz_cb],
    )
    loader = DataLoader(_RawDataset(), batch_size=1)
    trainer.fit(module, train_dataloaders=loader)

    # Epoch 1 train (2 steps: True, True), Epoch 1 viz (False), Epoch 2 train (2 steps: True, True), Epoch 2 viz (False)
    assert len(seen_train_flags) >= 5
    assert seen_train_flags[0] is True
    assert seen_train_flags[1] is True
    assert seen_train_flags[2] is False  # visualization eval forward
    assert seen_train_flags[3] is True, f"Model stuck in eval mode on epoch 2: {seen_train_flags}"
    assert seen_train_flags[4] is True


@pytest.mark.parametrize(
    ("rel_cfg", "small_patch"),
    [
        ("tutorials/neuron_snemi/neuron_snemi.yaml", [16, 64, 64]),
        ("tutorials/banis.yaml", [32, 32, 32]),
    ],
)
@pytest.mark.parametrize("overcrop", [True, False])
def test_uniform_foreground_has_zero_fabricated_supervised_negatives(
    rel_cfg, small_patch, overcrop
):
    """Regression for PR #23 P0 #2: OOB warp must mark label=-1 (ignore), never 0 (background)."""
    cfg = resolve_default_profiles(load_config(str(REPO_ROOT / rel_cfg)), mode="train")
    cfg.data.augmentation.backend = "native"
    cfg.data.augmentation.overcrop = overcrop
    cfg.data.dataloader.patch_size = small_patch

    pipeline = build_native_gpu_pipeline(cfg)
    exp_shape = pipeline.expanded_patch_size()
    batch = {
        "image": torch.full((2, 1, *exp_shape), 128, dtype=torch.uint8),
        "label": torch.ones((2, 1, *exp_shape), dtype=torch.int32),
    }
    out = pipeline.apply_gpu_batch(batch, rng=make_rng(1))
    valid_neg = ((out["label"] == 0) & out["label_mask"]).sum().item()
    assert valid_neg == 0, f"Fabricated {valid_neg} supervised negative edges for {rel_cfg}"


def test_banis_native_preserves_target_context_100pct_validity():
    """Regression for PR #23 P1 #3: BANIS target_context must be kept until after affinity gen."""
    cfg = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/banis.yaml")), mode="train"
    )
    cfg.data.augmentation.backend = "native"
    cfg.data.dataloader.patch_size = [32, 32, 32]
    cfg.data.dataloader.target_context = [10, 10, 10]
    cfg.data.augmentation.affine.enabled = False
    cfg.data.augmentation.elastic.enabled = False

    pipeline = build_native_gpu_pipeline(cfg)
    assert pipeline.effective_shape == (42, 42, 42)
    exp_shape = pipeline.expanded_patch_size()
    assert exp_shape == (42, 42, 42)

    batch = {
        "image": torch.randint(0, 256, (1, 1, *exp_shape), dtype=torch.uint8),
        "label": torch.ones((1, 1, *exp_shape), dtype=torch.int32),
    }
    out = pipeline.apply_gpu_batch(batch, rng=make_rng(0))
    assert tuple(out["image"].shape) == (1, 1, 32, 32, 32)
    assert tuple(out["label"].shape) == (1, 6, 32, 32, 32)
    # Offset-10 channels (3, 4, 5) must be 100% valid across the entire 32^3 output patch
    assert out["label_mask"].all()


def test_normalize_image_gpu_exact_parity_with_codec_and_minmax():
    """Regression for PR #23 P1 #5: aligned codec knee, 0-1 min-max, and divide-K clip order."""
    from connectomics.data.normalization.codec import (
        CODEC_LEVELS,
        U10_LEVELS,
        decode_model_input,
    )

    codes_u8 = torch.arange(0, 256, dtype=torch.uint8).reshape(1, 1, 1, 1, 256)
    got_u8 = normalize_image_gpu(codes_u8, mode="aligned-u8").numpy().ravel()
    ref_u8 = decode_model_input(np.arange(0, 256, dtype=np.uint8), levels=CODEC_LEVELS)
    np.testing.assert_allclose(got_u8, ref_u8, atol=1e-6)

    codes_u10 = torch.arange(0, 1024, dtype=torch.int32).reshape(1, 1, 1, 1, 1024)
    got_u10 = normalize_image_gpu(codes_u10, mode="aligned-u10").numpy().ravel()
    ref_u10 = decode_model_input(np.arange(0, 1024, dtype=np.uint16), levels=U10_LEVELS)
    np.testing.assert_allclose(got_u10, ref_u10, atol=1e-6)

    # 0-1 on uint8 [40, 200] must min-max scale to [0.0, 1.0] (not [0.157, 0.784])
    u8 = torch.tensor([[[[[40, 120, 200]]]]], dtype=torch.uint8)
    n01 = normalize_image_gpu(u8, mode="0-1")
    torch.testing.assert_close(n01, torch.tensor([[[[[0.0, 0.5, 1.0]]]]]), atol=1e-6, rtol=1e-6)


def test_fused_spatial_warp_preserves_large_int64_ids_directly():
    """Regression for PR #23 P1 #7: direct FusedSpatialWarp must not merge int64 IDs > 2^24."""
    id_a = 16_777_216
    id_b = 16_777_217
    img = torch.rand(1, 1, 8, 8, 8, dtype=torch.float32)
    lbl = torch.full((1, 1, 8, 8, 8), id_a, dtype=torch.int64)
    lbl[:, :, :, :, 4:] = id_b
    warp = FusedSpatialWarp(symmetry="none", affine_prob=1.0, rotate_range=(0.0, 0.0, 0.0))
    out = warp({"image": img, "label": lbl}, out_shape=(8, 8, 8), rng=make_rng(0))
    assert out["label"].dtype == torch.int64
    assert torch.equal(out["label"], lbl)


def test_native_symmetry_honors_zero_prob_and_restricted_axes():
    """Regression for PR #23 P1 #9: zero probs and restricted axes must not be overridden."""
    cfg = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/neuron_snemi/neuron_snemi.yaml")), mode="train"
    )
    cfg.data.augmentation.backend = "native"
    cfg.data.dataloader.patch_size = [8, 16, 16]
    cfg.data.augmentation.flip.enabled = True
    cfg.data.augmentation.flip.prob = 0.0
    cfg.data.augmentation.flip.spatial_axis = [1, 2]
    cfg.data.augmentation.rotate.enabled = True
    cfg.data.augmentation.rotate.prob = 0.0
    cfg.data.augmentation.elastic.enabled = False
    cfg.data.augmentation.affine.enabled = False

    pipe = build_native_gpu_pipeline(cfg)
    spatial = pipe.aug_compose.transforms[0]
    assert spatial.symmetry == "none"
    plan = spatial.plan(20, (8, 16, 16), (8, 16, 16), make_rng(0))
    assert all(p == (0, 1, 2) and s == (1, 1, 1) for p, s in zip(plan["perms"], plan["signs"]))


def test_native_cc_relabel_and_validator_rejections():
    """Regressions for PR #23 P1 #4, #6, #8, #11: CC relabel + upfront capability validator."""
    from connectomics.data.augmentation.native_adapter import validate_native_backend_config

    seg = np.array([[[7, 0, 7, -1]]], dtype=np.int32)
    prep = NativeCPUSamplePrep(relabel_connected_components=True, relabel_connectivity=6)
    got = prep({"label": seg})["label"].numpy()[0, 0, 0]
    assert got[0] > 0 and got[2] > 0 and got[0] != got[2]
    assert got[1] == 0 and got[3] == -1

    cfg = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/neuron_snemi/neuron_snemi.yaml")), mode="train"
    )
    cfg.data.augmentation.backend = "native"
    with pytest.raises(ValueError, match="loader_kind"):
        validate_native_backend_config(cfg, loader_kind="standard")

    cfg_2d = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/neuron_snemi/neuron_snemi.yaml")), mode="train"
    )
    cfg_2d.data.augmentation.backend = "native"
    cfg_2d.data.dataloader.patch_size = [64, 64]
    with pytest.raises(ValueError, match="3D patches"):
        build_native_gpu_pipeline(cfg_2d)

    cfg_ds = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/neuron_snemi/neuron_snemi.yaml")), mode="train"
    )
    cfg_ds.data.augmentation.backend = "native"
    cfg_ds.data.dataloader.read_downscale = [1.0, 2.0, 2.0]
    with pytest.raises(ValueError, match="read_downscale"):
        build_native_gpu_pipeline(cfg_ds)


def test_intensity_clip_per_sample_lost_section_iso3d_and_checkpoint_resume():
    """Regressions for PR #23 P2 #12, #13, #14, #15."""
    # Skipped sample in GaussianNoise must not get clipped to [0, 1]
    x = torch.full((4, 1, 4, 4, 4), -2.0, dtype=torch.float32)
    gn = GaussianNoise(prob=0.5, std=0.1, clip_range=(0.0, 1.0))
    params = gn.plan(4, (4, 4, 4), (4, 4, 4), make_rng(1))
    assert params["active"] and not params["active_samples"].all()
    out = gn.apply({"image": x}, params)["image"]
    for b in range(4):
        if not params["active_samples"][b, 0, 0, 0, 0]:
            assert torch.equal(out[b], x[b])

    # LostSection interpolate & immutable source (no cascading)
    ramp = torch.arange(4, dtype=torch.float32).view(1, 1, 4, 1, 1).expand(1, 1, 4, 2, 2).clone()
    ls = LostSection(prob=1.0, num_sections=2, mode="interpolate")
    out_ls = ls.apply({"image": ramp}, [[(1, 0, 2), (2, 1, 3)]])["image"]
    assert torch.allclose(out_ls[0, 0, 1], torch.full((2, 2), 1.0))
    assert torch.allclose(out_ls[0, 0, 2], torch.full((2, 2), 2.0))

    # Compose([FusedSpatialWarp(symmetry="iso3d"), SliceShiftZ(...)]) must succeed on cubic patch
    cube_pipe = Compose(
        [
            FusedSpatialWarp(symmetry="iso3d"),
            SliceShiftZ(prob=1.0, displacement=2),
        ]
    )
    exp = cube_pipe.required_margin((8, 8, 8)).expand_shape((8, 8, 8))
    out_cube = cube_pipe(
        {"image": torch.rand(2, 1, *exp)},
        out_shape=(8, 8, 8),
        rng=make_rng(7),
    )
    assert tuple(out_cube["image"].shape) == (2, 1, 8, 8, 8)

    # Checkpoint save/load continues native RNG stream instead of repeating first draw
    cfg = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/banis.yaml")), mode="train"
    )
    cfg.data.augmentation.backend = "native"
    cfg.data.dataloader.patch_size = [12, 12, 12]
    m1 = ConnectomicsModule(cfg, model=torch.nn.Conv3d(1, 6, 1))
    m1.on_fit_start()
    first = int(m1._native_aug_rng.integers(0, 1 << 30))
    ckpt: dict = {}
    m1.on_save_checkpoint(ckpt)
    continued = int(m1._native_aug_rng.integers(0, 1 << 30))

    m2 = ConnectomicsModule(cfg, model=torch.nn.Conv3d(1, 6, 1))
    m2.on_load_checkpoint(ckpt)
    m2.on_fit_start()
    resumed = int(m2._native_aug_rng.integers(0, 1 << 30))
    assert resumed == continued and resumed != first


def test_native_checkpoint_real_trainer_resume_and_ddp_rank_isolation(tmp_path):
    """Regressions for PR #24 P0 #1 & P1 #11: real weights_only Trainer resume and DDP ranks."""
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader, Dataset

    from connectomics.config import load_config, resolve_default_profiles
    from connectomics.training.lightning.model import ConnectomicsModule
    from connectomics.utils.torch_safe_globals import register_torch_safe_globals

    register_torch_safe_globals()

    cfg = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/banis.yaml")), mode="train"
    )
    cfg.system.seed = 33
    cfg.data.augmentation.backend = "native"
    cfg.data.dataloader.patch_size = [8, 8, 8]
    cfg.data.dataloader.target_context = []
    cfg.data.augmentation.overcrop = False
    cfg.model.loss.losses = [
        {
            "function": "WeightedBCEWithLogitsLoss",
            "weight": 1.0,
            "pred_slice": "0:3",
            "target_slice": "0:3",
        }
    ]
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {"offsets": ["1-0-0", "0-1-0", "0-0-1"], "affinity_mode": "banis"},
        }
    ]

    class _TinyDS(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return {
                "image": torch.rand(1, 8, 8, 8, dtype=torch.float32),
                "label": torch.ones(1, 8, 8, 8, dtype=torch.int32),
            }

    ckpt_path = tmp_path / "native_resume.ckpt"
    m1 = ConnectomicsModule(cfg, model=torch.nn.Conv3d(1, 3, 1))
    t1 = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    t1.fit(m1, train_dataloaders=DataLoader(_TinyDS(), batch_size=1))
    t1.save_checkpoint(str(ckpt_path))

    # Must load under strict weights_only=True (no NumPy ndarray globals in checkpoint)
    loaded = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    assert "pytc_native_aug_rng_state" in loaded

    # Real Trainer resume through epoch 2 must succeed without UnpicklingError
    m2 = ConnectomicsModule(cfg, model=torch.nn.Conv3d(1, 3, 1))
    t2 = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    t2.fit(m2, train_dataloaders=DataLoader(_TinyDS(), batch_size=1), ckpt_path=str(ckpt_path))
    assert t2.current_epoch == 2

    # Simulated 2-rank DDP resume: rank 0 and rank 1 must NEVER share identical RNG streams
    from types import SimpleNamespace

    r0 = ConnectomicsModule(cfg, model=torch.nn.Conv3d(1, 3, 1))
    r0._trainer = SimpleNamespace(global_rank=0, world_size=2, state=SimpleNamespace(fn="fit"))
    r0.on_fit_start()
    _ = int(r0._native_aug_rng.integers(0, 1 << 30))
    ckpt_r0: dict = {}
    r0.on_save_checkpoint(ckpt_r0)
    r0_next = int(r0._native_aug_rng.integers(0, 1 << 30))

    # Resuming rank-0-only checkpoint across 2 ranks: rank 0 continues, rank 1 diverges
    res0 = ConnectomicsModule(cfg, model=torch.nn.Conv3d(1, 3, 1))
    res0._trainer = SimpleNamespace(global_rank=0, world_size=2, state=SimpleNamespace(fn="fit"))
    res0.on_load_checkpoint(ckpt_r0)
    res0.on_fit_start()
    draw_r0 = int(res0._native_aug_rng.integers(0, 1 << 30))

    res1 = ConnectomicsModule(cfg, model=torch.nn.Conv3d(1, 3, 1))
    res1._trainer = SimpleNamespace(global_rank=1, world_size=2, state=SimpleNamespace(fn="fit"))
    res1.on_load_checkpoint(ckpt_r0)
    res1.on_fit_start()
    draw_r1 = int(res1._native_aug_rng.integers(0, 1 << 30))

    assert draw_r0 == r0_next
    assert draw_r1 != draw_r0


def test_oob_boolean_labels_and_raw_targets_never_fabricate_supervision():
    """Regression for PR #24 P0 #2: bool OOB promotes to -1; targets=[] emits label_mask."""
    from connectomics.augment import GPUTargetGenerator
    from connectomics.models.losses import create_loss
    from connectomics.training.losses.orchestrator import LossOrchestrator

    warp = FusedSpatialWarp(
        affine_prob=1.0,
        scale_range=(0.7, 0.7, 0.7),
        max_margin=(0, 0, 0),
    )
    img = torch.rand(1, 1, 4, 4, 4)
    lbl_bool = torch.ones(1, 1, 4, 4, 4, dtype=torch.bool)

    warped = warp({"image": img, "label": lbl_bool}, out_shape=(4, 4, 4), rng=make_rng(0))
    assert warped["label"].dtype == torch.int32
    assert (warped["label"] == -1).any()

    # Binary target: 0 valid background voxels
    tg_bin = GPUTargetGenerator(targets=[{"name": "binary", "kwargs": {}}])
    out_bin = tg_bin(dict(warped))
    assert int(((out_bin["label"] == 0) & out_bin["label_mask"]).sum()) == 0

    # BANIS affinity target: 0 valid false-negative edges
    tg_aff = GPUTargetGenerator(
        targets=[
            {
                "name": "affinity",
                "kwargs": {"offsets": ["1-0-0", "0-1-0", "0-0-1"], "affinity_mode": "banis"},
            }
        ]
    )
    out_aff = tg_aff(dict(warped))
    assert int(((out_aff["label"] == 0) & out_aff["label_mask"]).sum()) == 0

    # Raw-target training (targets=[]): emits label_mask and zeros -1 so CE never crashes
    tg_raw = GPUTargetGenerator(targets=[])
    out_raw = tg_raw(dict(warped))
    assert "label_mask" in out_raw and out_raw["label_mask"].dtype == torch.bool
    assert not bool(out_raw["label_mask"].all())
    assert int((out_raw["label"] < 0).sum()) == 0

    from omegaconf import OmegaConf

    cfg_ce = OmegaConf.create(
        {
            "model": {
                "loss": {
                    "losses": [
                        {
                            "function": "CrossEntropyLoss",
                            "weight": 1.0,
                            "target_kind": "class_index",
                        }
                    ],
                    "deep_supervision_clamp_min": -20.0,
                    "deep_supervision_clamp_max": 20.0,
                }
            },
            "data": {"label_transform": {"targets": []}},
        }
    )
    orch = LossOrchestrator(
        cfg=cfg_ce,
        loss_functions=torch.nn.ModuleList([create_loss("CrossEntropyLoss")]),
        loss_weights=[1.0],
        enable_nan_detection=True,
        debug_on_nan=False,
    )
    logits = torch.zeros(1, 2, 4, 4, 4, requires_grad=True)
    ce_val, _ = orch.compute_standard_loss(
        logits, out_raw["label"].long(), stage="train", target_mask=out_raw["label_mask"]
    )
    assert torch.isfinite(ce_val)
    ce_val.backward()
    assert logits.grad is not None and torch.all(
        logits.grad[:, :, ~out_raw["label_mask"][0, 0]] == 0.0
    )


def test_undersized_lazy_and_preloaded_volumes_zero_false_negative_edges(tmp_path):
    """Regression for PR #24 P1 #4: undersized 8^3 volumes + [1,1,1] context yield 0 fake edges."""
    import h5py
    import zarr

    from connectomics.config import load_config, resolve_default_profiles
    from connectomics.data.augmentation.native_adapter import build_native_gpu_pipeline
    from connectomics.data.datasets.dataset_volume_cached import CachedVolumeDataset
    from connectomics.data.datasets.dataset_volume_h5_lazy import LazyH5VolumeDataset
    from connectomics.data.datasets.dataset_volume_zarr_lazy import LazyZarrVolumeDataset

    vol_img = np.full((8, 8, 8), 128, dtype=np.uint8)
    vol_lbl = np.ones((8, 8, 8), dtype=np.uint16)

    h5_img = str(tmp_path / "img.h5")
    h5_lbl = str(tmp_path / "lbl.h5")
    with h5py.File(h5_img, "w") as f:
        f.create_dataset("main", data=vol_img)
    with h5py.File(h5_lbl, "w") as f:
        f.create_dataset("main", data=vol_lbl)

    zarr_img = str(tmp_path / "img.zarr")
    zarr_lbl = str(tmp_path / "lbl.zarr")
    zarr.save_array(zarr_img, vol_img)
    zarr.save_array(zarr_lbl, vol_lbl)

    cfg = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/banis.yaml")), mode="train"
    )
    cfg.data.augmentation.backend = "native"
    cfg.data.dataloader.patch_size = [8, 8, 8]
    cfg.data.dataloader.target_context = [1, 1, 1]
    cfg.data.augmentation.overcrop = False
    for aug_name in (
        "flip",
        "rotate",
        "axis_permute",
        "rotate90_all",
        "affine",
        "elastic",
        "intensity",
        "slice_drop",
        "slice_shift",
        "slice_shift_z",
        "slice_drop_z",
        "lost_section",
        "motion_blur",
        "missing_parts",
        "misalignment",
        "missing_section",
    ):
        sub = getattr(cfg.data.augmentation, aug_name, None)
        if sub is not None and hasattr(sub, "enabled"):
            sub.enabled = False
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {"offsets": ["1-0-0", "0-1-0", "0-0-1"], "affinity_mode": "banis"},
        }
    ]

    pipe = build_native_gpu_pipeline(cfg, loader_kind="preloaded")
    exp_ps = pipe.expanded_patch_size()
    assert exp_ps == (9, 9, 9)

    datasets = [
        CachedVolumeDataset(
            image_paths=[h5_img],
            label_paths=[h5_lbl],
            patch_size=exp_ps,
            iter_num=1,
            transforms=pipe.cpu_sample_transform,
            mode="train",
            foreground_threshold=0.0,
            label_pad_value=-1,
        ),
        LazyH5VolumeDataset(
            image_paths=[h5_img],
            label_paths=[h5_lbl],
            patch_size=exp_ps,
            iter_num=1,
            transforms=pipe.cpu_sample_transform,
            mode="train",
            foreground_threshold=0.0,
            label_pad_value=-1,
        ),
        LazyZarrVolumeDataset(
            image_paths=[zarr_img],
            label_paths=[zarr_lbl],
            patch_size=exp_ps,
            iter_num=1,
            transforms=pipe.cpu_sample_transform,
            mode="train",
            foreground_threshold=0.0,
            label_pad_value=-1,
        ),
    ]
    for ds in datasets:
        sample = ds[0]
        batch = {k: v.unsqueeze(0) for k, v in sample.items()}
        out = pipe.apply_gpu_batch(batch, rng=make_rng(0))
        false_neg = int(((out["label"] == 0) & out["label_mask"]).sum())
        assert false_neg == 0, f"{type(ds).__name__} fabricated {false_neg} false-negative edges"


def test_native_binary_segment_id_list_empty_compaction_and_cc_dtypes():
    """Regression for PR #24 P1 #7: segment_id list/empty/compaction and CC relabel dtypes."""
    from connectomics.augment import seg_to_binary_gpu
    from connectomics.config import load_config, resolve_default_profiles
    from connectomics.data.augmentation.native_adapter import (
        NativeCPUSamplePrep,
        build_native_gpu_pipeline,
    )

    seg_np = np.array([[[0, 2], [7, 16_777_217]], [[2, 7], [0, 16_777_217]]], dtype=np.int64)
    seg_t = torch.from_numpy(seg_np).unsqueeze(0).unsqueeze(0)  # (1, 1, 2, 2, 2)

    fg_list, mask_list = seg_to_binary_gpu(seg_t, segment_id=[2, 7])
    assert torch.equal(fg_list.bool(), (seg_t == 2) | (seg_t == 7))
    assert bool(mask_list.all())

    fg_empty, _ = seg_to_binary_gpu(seg_t, segment_id=[])
    assert torch.equal(fg_empty.bool(), seg_t > 0)

    # Scalar segment_id=7 through full native CPU prep + GPU pipeline preserves ID 7 even with >2^24 ID
    cfg = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/banis.yaml")), mode="train"
    )
    cfg.data.augmentation.backend = "native"
    cfg.data.dataloader.patch_size = [2, 2, 2]
    cfg.data.dataloader.target_context = []
    cfg.data.augmentation.overcrop = False
    for aug_name in (
        "flip",
        "rotate",
        "axis_permute",
        "rotate90_all",
        "affine",
        "elastic",
        "intensity",
        "slice_drop",
        "slice_shift",
        "slice_shift_z",
        "slice_drop_z",
        "lost_section",
        "motion_blur",
        "missing_parts",
        "misalignment",
        "missing_section",
    ):
        sub = getattr(cfg.data.augmentation, aug_name, None)
        if sub is not None and hasattr(sub, "enabled"):
            sub.enabled = False
    cfg.data.label_transform.targets = [{"name": "binary", "kwargs": {"segment_id": 7}}]
    pipe = build_native_gpu_pipeline(cfg, loader_kind="preloaded")
    prepped = pipe.cpu_sample_transform(
        {"image": np.zeros((2, 2, 2), dtype=np.uint8), "label": seg_np}
    )
    out = pipe.apply_gpu_batch({k: v.unsqueeze(0) for k, v in prepped.items()}, rng=make_rng(0))
    assert torch.equal(out["label"].bool(), seg_t == 7)

    # CC relabeling handles boolean labels and rejects floating-point labels
    cc_prep = NativeCPUSamplePrep(relabel_connected_components=True, relabel_connectivity=6)
    bool_lbl = np.zeros((4, 4, 4), dtype=bool)
    bool_lbl[0, 0, 0] = True
    bool_lbl[3, 3, 3] = True
    cc_out = cc_prep({"image": np.zeros((4, 4, 4), dtype=np.uint8), "label": bool_lbl})
    assert len(torch.unique(cc_out["label"])) == 3  # 0, 1, 2
    with pytest.raises(TypeError, match="integer or boolean"):
        cc_prep(
            {
                "image": np.zeros((4, 4, 4), dtype=np.uint8),
                "label": np.ones((4, 4, 4), dtype=np.float32),
            }
        )

    # N3 & N4: uint16/uint32/uint64 labels with -1 padding AND preserve_ids=True never truncate or crash
    from connectomics.data.datasets.dataset_volume_cached import crop_volume

    u64 = np.array([[[1, (1 << 32) + 1], [(1 << 40) + 7, 7]]], dtype=np.uint64)
    padded_u64 = crop_volume(
        u64[None, ...], (2, 2, 2), (0, 0, 0), pad_mode="constant", constant_value=-1
    )
    assert padded_u64.dtype == np.int64
    assert set(np.unique(padded_u64).tolist()) == {-1, 1, 7, (1 << 32) + 1, (1 << 40) + 7}

    u32 = np.array([[[1, 3_000_000_000], [4_000_000_000, 7]]], dtype=np.uint32)
    padded_u32 = crop_volume(
        u32[None, ...], (2, 2, 2), (0, 0, 0), pad_mode="constant", constant_value=-1
    )
    assert padded_u32.dtype == np.int64
    assert set(np.unique(padded_u32).tolist()) == {-1, 1, 7, 3_000_000_000, 4_000_000_000}

    for dt in (np.uint16, np.uint32, np.uint64):
        seg_u = np.array([[[0, 2], [7, 15]], [[2, 7], [0, 15]]], dtype=dt)
        prepped_u = pipe.cpu_sample_transform(
            {"image": np.zeros((2, 2, 2), dtype=np.uint8), "label": seg_u}
        )
        assert prepped_u["label"].dtype == torch.int64
        out_u = pipe.apply_gpu_batch(
            {k: v.unsqueeze(0) for k, v in prepped_u.items()}, rng=make_rng(0)
        )
        assert torch.equal(
            out_u["label"].bool(), torch.from_numpy(seg_u == 7).unsqueeze(0).unsqueeze(0)
        )

    # P3: LostSection(mode="interpolate") on uint8 must not wrap 200+200 -> 72
    u8_img = torch.full((1, 1, 4, 4, 4), 200, dtype=torch.uint8)
    lost_interp = LostSection(prob=1.0, num_sections=1, mode="interpolate")
    out_interp = lost_interp({"image": u8_img}, out_shape=(4, 4, 4), rng=make_rng(0))["image"]
    assert out_interp.dtype == torch.uint8 and torch.all(out_interp == 200)


def test_restricted_symmetry_axes_and_include_identity():
    """Regression for PR #24 P1 #8: rotate90_all axes, include_identity, and rot90 sign."""
    from connectomics.config import load_config, resolve_default_profiles
    from connectomics.data.augmentation.native_adapter import build_native_gpu_pipeline

    for shape, enable_flip in (([8, 8, 8], False), ([4, 8, 8], False), ([8, 8, 8], True)):
        cfg = resolve_default_profiles(
            load_config(str(REPO_ROOT / "tutorials/banis.yaml")), mode="train"
        )
        cfg.data.augmentation.backend = "native"
        cfg.data.dataloader.patch_size = shape
        cfg.data.dataloader.target_context = []
        cfg.data.augmentation.overcrop = False
        for aug_name in (
            "flip",
            "rotate",
            "axis_permute",
            "rotate90_all",
            "affine",
            "elastic",
            "intensity",
            "slice_drop",
            "slice_shift",
            "slice_shift_z",
            "slice_drop_z",
            "lost_section",
            "motion_blur",
            "missing_parts",
            "misalignment",
            "missing_section",
        ):
            sub = getattr(cfg.data.augmentation, aug_name, None)
            if sub is not None and hasattr(sub, "enabled"):
                sub.enabled = False
        cfg.data.augmentation.rotate90_all.enabled = True
        cfg.data.augmentation.rotate90_all.prob = 1.0
        cfg.data.augmentation.rotate90_all.axes = [1, 2]
        cfg.data.augmentation.rotate90_all.include_identity = False
        if enable_flip:
            cfg.data.augmentation.flip.enabled = True
            cfg.data.augmentation.flip.prob = 0.5
            cfg.data.augmentation.flip.spatial_axis = [0, 1, 2]

        pipe = build_native_gpu_pipeline(cfg, loader_kind="preloaded")
        spatial = pipe.aug_compose.transforms[0]
        assert isinstance(spatial, FusedSpatialWarp)
        rng = make_rng(0)
        z_exchanges = 0
        identities = 0
        out_t = tuple(shape)
        for _ in range(256):
            plan = spatial.plan(1, out_t, out_t, rng)
            perm = plan["perms"][0]
            signs = plan["signs"][0]
            if perm[0] != 0:
                z_exchanges += 1
            if perm == (0, 1, 2) and signs == (1, 1, 1):
                identities += 1
        assert z_exchanges == 0, f"shape={shape}, flip={enable_flip} had {z_exchanges} Z exchanges"
        if not enable_flip:
            assert identities == 0, f"shape={shape} produced {identities} identities"


def test_native_validator_listconfig_read_stride_precedence_and_defect_options(tmp_path):
    """Regressions for PR #24 P1 #9 & P2: ListConfig, read_stride precedence, boundaries, LostSection."""
    from omegaconf import OmegaConf

    from connectomics.config import load_config, resolve_default_profiles
    from connectomics.data.augmentation.native_adapter import (
        build_native_gpu_pipeline,
        validate_native_backend_config,
    )
    from connectomics.training.lightning.data_factory import create_datamodule

    cfg = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/banis.yaml")), mode="train"
    )
    cfg.data.augmentation.backend = "native"
    cfg.data.dataloader.read_downscale = OmegaConf.create([1.0, 1.0, 1.0])
    validate_native_backend_config(cfg, loader_kind="preloaded")

    cfg.data.dataloader.read_downscale = OmegaConf.create([2.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="read_downscale"):
        validate_native_backend_config(cfg, loader_kind="preloaded")
    cfg.data.dataloader.read_downscale = 1.0

    # When both use_preloaded_cache_train and use_lazy_zarr are True, preloaded wins
    # so read_stride != 1 MUST be rejected instead of silently ignored.
    import zarr

    dummy_zarr = str(tmp_path / "dummy.zarr")
    zarr.save_array(dummy_zarr, np.zeros((8, 8, 8), dtype=np.uint8))
    cfg_stride = resolve_default_profiles(
        load_config(str(REPO_ROOT / "tutorials/banis.yaml")), mode="train"
    )
    cfg_stride.data.train.image = dummy_zarr
    cfg_stride.data.train.label = None
    cfg_stride.data.val.image = None
    cfg_stride.data.dataloader.use_preloaded_cache_train = True
    cfg_stride.data.dataloader.use_lazy_zarr = True
    cfg_stride.data.dataloader.read_stride = [2, 1, 1]
    with pytest.raises(ValueError, match="read_stride"):
        create_datamodule(cfg_stride, mode="train")

    # lost_section.num_sections=[1, 2] + slice_drop.preserve_boundaries=True build & honor boundaries
    cfg.data.dataloader.patch_size = [8, 8, 8]
    cfg.data.dataloader.target_context = []
    cfg.data.augmentation.overcrop = False
    for aug_name in (
        "flip",
        "rotate",
        "axis_permute",
        "rotate90_all",
        "affine",
        "elastic",
        "intensity",
        "slice_shift",
        "slice_shift_z",
        "slice_drop_z",
        "motion_blur",
        "missing_parts",
        "misalignment",
        "missing_section",
    ):
        sub = getattr(cfg.data.augmentation, aug_name, None)
        if sub is not None and hasattr(sub, "enabled"):
            sub.enabled = False
    cfg.data.augmentation.lost_section.enabled = True
    cfg.data.augmentation.lost_section.prob = 1.0
    cfg.data.augmentation.lost_section.num_sections = [1, 2]
    cfg.data.augmentation.lost_section.mode = "previous"
    cfg.data.augmentation.slice_drop.enabled = True
    cfg.data.augmentation.slice_drop.prob = 1.0
    cfg.data.augmentation.slice_drop.slice_prob = 1.0
    cfg.data.augmentation.slice_drop.spatial_axis = [0]
    cfg.data.augmentation.slice_drop.fill_value = -5.0
    cfg.data.augmentation.slice_drop.preserve_boundaries = True

    pipe = build_native_gpu_pipeline(cfg, loader_kind="preloaded")
    # Verify SliceDropAll preserves z=0 and z=7 even at prob=1.0, slice_prob=1.0
    drop_t = next(t for t in pipe.aug_compose.transforms if isinstance(t, SliceDropAll))
    img = torch.ones(2, 1, 8, 8, 8, dtype=torch.float32)
    dropped = drop_t({"image": img}, out_shape=(8, 8, 8), rng=make_rng(0))["image"]
    assert torch.all(dropped[:, :, 0] == 1.0) and torch.all(dropped[:, :, -1] == 1.0)
    assert torch.all(dropped[:, :, 1:-1] == -5.0)

    # Verify LostSection("previous") never selects boundary z=0 or z=7
    lost_t = next(t for t in pipe.aug_compose.transforms if isinstance(t, LostSection))
    rng_lost = make_rng(0)
    for _ in range(100):
        ops = lost_t.plan(2, (8, 8, 8), (8, 8, 8), rng_lost)
        for sample_ops in ops:
            for dst, src_a, _ in sample_ops:
                assert 0 < dst < 7 and src_a == dst - 1


def test_native_defect_geometry_intensity_slice_clipping_uint16_mask_and_const_norm():
    """Regressions for PR #24 P2/P3: missing_parts 64-vox hole, per-slice clip, uint16 mask, const norm, elastic amp."""
    from connectomics.data.augmentation.native_adapter import _calibrate_elastic

    # 1) Single-section square-pixel missing_parts: 8px hole on 8x32x64 removes exactly 64 voxels
    mp = BoxOcclusion(prob=1.0, hole_ratio_range=(8.0, 8.0), single_section=True, fill_value=0.0)
    ones = torch.ones(1, 1, 8, 32, 64, dtype=torch.float32)
    out_mp = mp({"image": ones}, out_shape=(8, 32, 64), rng=make_rng(0))["image"]
    assert int((out_mp == 0.0).sum()) == 64

    # 2) Per-slice BrightnessContrastGamma clipping must never modify skipped slices
    bcg = BrightnessContrastGamma(
        shift_prob=0.5,
        shift_offset=0.1,
        per_slice_2d_prob=1.0,
        clip_range=(0.0, 1.0),
    )
    neg = torch.full((4, 1, 16, 4, 4), -2.0, dtype=torch.float32)
    params = bcg.plan(4, (16, 4, 4), (16, 4, 4), make_rng(0))
    out_bcg = bcg.apply({"image": neg}, params)["image"]
    active = torch.as_tensor(params["active_samples"], dtype=torch.bool)
    skipped = ~active.expand_as(out_bcg)
    assert bool(skipped.any()) and bool(active.any())
    assert torch.all(out_bcg[skipped] == -2.0)

    # 3) Native uint16 mask warp must not raise NotImplementedError on CPU
    if hasattr(torch, "uint16"):
        warp = FusedSpatialWarp(affine_prob=1.0, scale_range=(0.3, 0.3, 0.3), max_margin=(0, 0, 0))
        out_u16 = warp(
            {
                "image": torch.rand(1, 1, 4, 4, 4),
                "mask": torch.ones(1, 1, 4, 4, 4, dtype=torch.uint16),
            },
            out_shape=(4, 4, 4),
            rng=make_rng(0),
        )
        assert out_u16["mask"].dtype == torch.uint16

    # 4) Constant input preserved under 0-1 and normal/zscore normalization
    const = torch.full((1, 1, 4, 4, 4), 100.0, dtype=torch.float32)
    for mode in ("0-1", "normal", "zscore"):
        normed = normalize_image_gpu(const, mode=mode)
        assert torch.all(normed == 100.0)

    # 5) Elastic calibration empirical std at sigma=4, mag=100 matches ~1.0 voxel for coarse & simplex
    for el_mode in ("coarse", "simplex"):
        gz, mag = _calibrate_elastic((4.0, 4.0), (100.0, 100.0), (48, 48, 48), elastic_mode=el_mode)
        w = FusedSpatialWarp(
            elastic_prob=1.0,
            elastic_mode=el_mode,
            elastic_grid_size=gz,
            elastic_magnitude_range=mag,
        )
        disp = w._build_elastic_displacement(
            16,
            (48, 48, 48),
            np.ones(16, dtype=bool),
            np.full(16, mag[0], dtype=np.float32),
            seed=42,
            device=torch.device("cpu"),
        )
        emp_std = float(disp.std().item())
        assert 0.8 <= emp_std <= 1.25, (
            f"{el_mode} empirical disp std={emp_std:.3f} not close to ~1.0"
        )
