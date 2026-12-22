"""Resident crops, model recipe and checkpoint interoperability."""

import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import train
import yaml


def recipe(tmp_path):
    cfg = yaml.safe_load(Path(train.__file__).with_name("affinity.yaml").read_text())
    cfg["default"]["data"]["dataloader"]["patch_size"] = [4, 8, 8]
    cfg["default"]["data"]["augmentation"] = {"backend": "native"}
    cfg["default"]["model"].update(
        arch={"type": "mednext_custom"},
        mednext={"base_channels": 4, "exp_r": 1, "block_counts": [1] * 9},
        input_size=[4, 8, 8],
        output_size=[4, 8, 8],
    )
    path = tmp_path / "example.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_resident_crops_match_coordinates_and_targets(tmp_path):
    cfg = train.load_recipe(recipe(tmp_path))
    pipeline = train.build_native_gpu_pipeline(cfg)
    a = np.arange(8 * 12 * 11, dtype=np.int32).reshape(8, 12, 11)
    cache = train.ResidentPatches(a, a, pipeline, 1, "cpu")
    assert cache.views["label"].untyped_storage().nbytes() == 2 * a.size
    first, second = [cache.draw(3, torch.Generator().manual_seed(8), "cpu") for _ in range(2)]
    assert first["image"].shape == (3, 1, 4, 8, 8)
    torch.testing.assert_close(first["label"], first["image"].short())
    torch.testing.assert_close(first["image"], second["image"])
    assert first["image"][0, 0, 1, 1, 1] - first["image"][0, 0, 0, 0, 0] == 144
    labels = pipeline.apply_gpu_batch(first)
    assert labels["label"].shape == (3, 3, 4, 8, 8)
    assert not labels["label_mask"][:, 0, ..., 0].any()
    with pytest.raises(ValueError, match="exceeds"):
        train.ResidentPatches(a[:1], a[:1], pipeline, 1, "cpu")


@pytest.mark.parametrize(
    ("high", "dtype"),
    [(127, torch.int8), (128, torch.int16), (32767, torch.int16), (32768, torch.int32)],
)
def test_compact_labels_match_int32_targets(tmp_path, high, dtype):
    pipeline = train.build_native_gpu_pipeline(train.load_recipe(recipe(tmp_path)))
    label = np.resize(np.array([-1, 0, high, high, 1], dtype=np.int32), (4, 8, 8))
    image = np.zeros_like(label, dtype=np.uint8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = train.ResidentPatches(image, label, pipeline, 1, device)
    patch = cache.draw(2, torch.Generator(device=device), device)
    assert patch["label"].dtype == dtype
    reference = torch.from_numpy(label).to(device).expand(2, 1, -1, -1, -1)
    torch.testing.assert_close(patch["label"].int(), reference)
    actual = pipeline.apply_gpu_batch(patch)
    expected = pipeline.apply_gpu_batch({**patch, "label": reference})
    for key in ("label", "label_mask"):
        torch.testing.assert_close(actual[key], expected[key])


def test_invalid_recipe(tmp_path):
    path = recipe(tmp_path)
    path.write_text(path.read_text().replace("backend: native", "backend: cpu"))
    with pytest.raises(ValueError, match="native"):
        train.load_recipe(path)


@pytest.mark.parametrize("use_defaults", [True, False])
def test_abiss_targets_are_negative_neighbor_xyz_without_wrapping(tmp_path, use_defaults):
    path = recipe(tmp_path)
    if use_defaults:
        doc = yaml.safe_load(path.read_text())
        doc["default"]["data"]["label_transform"]["targets"] = [{"name": "affinity"}]
        path.write_text(yaml.safe_dump(doc))
    cfg = train.load_recipe(path)
    pipeline = train.build_native_gpu_pipeline(cfg)
    z, y, x = torch.meshgrid(torch.arange(4), torch.arange(8), torch.arange(8), indexing="ij")
    seg = 1 + (x >= 2).long() + 2 * (y >= 4) + 4 * (z >= 3)
    seg[0, 0, 0] = -1
    if torch.cuda.is_available():
        seg = seg.cuda()
    out = pipeline.apply_gpu_batch(
        {"image": torch.zeros_like(seg[None, None]), "label": seg[None, None]}
    )
    for channel, axis in enumerate((2, 1, 0)):
        rows = seg.movedim(axis, 0)
        expected = torch.zeros_like(rows, dtype=torch.bool)
        expected[1:] = (rows[1:] == rows[:-1]) & (rows[1:] > 0)
        valid = torch.zeros_like(expected)
        valid[1:] = (rows[1:] != -1) & (rows[:-1] != -1)
        torch.testing.assert_close(out["label"][0, channel].movedim(axis, 0), expected.float())
        torch.testing.assert_close(out["label_mask"][0, channel].movedim(axis, 0), valid)


def test_abiss_rejects_source_edges(tmp_path):
    path = recipe(tmp_path)
    path.write_text(path.read_text().replace("deepem", "banis"))
    with pytest.raises(ValueError, match="ABISS"):
        train.load_recipe(path)


def training_args(tmp_path):
    path = recipe(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    shape = [16, 16, 32]
    cfg["default"]["model"].update(input_size=shape, output_size=shape)
    cfg["default"]["data"]["dataloader"]["patch_size"] = shape
    opt = cfg["default"]["optimization"]
    opt.update(n_steps_per_epoch=2, benchmark=False, scheduler={"name": "CosineAnnealingLR"})
    volume = tmp_path / "data.h5"
    with h5py.File(volume, "w") as f:
        f["main"] = np.random.default_rng(1).integers(0, 8, size=shape, dtype="u1")
    argv = [
        train.__file__,
        "--config",
        str(path),
        "--accelerator",
        "cpu",
        "--image",
        str(volume),
        "--label",
        str(volume),
        "--output",
        str(tmp_path),
    ]
    return cfg, path, argv


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="CPU DDP needs Gloo")
def test_ddp_custom_recipe_with_unfrozen_dummy_and_batchnorm(tmp_path):
    cfg, path, argv = training_args(tmp_path)
    cfg["default"]["model"]["mednext_freeze_dummy_tensor"] = False
    cfg["default"]["model"]["mednext"]["norm"] = "batch"
    cfg["default"]["optimization"]["max_epochs"] = 1
    path.write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, *argv, "--devices", "2"], check=True, timeout=120)
    saved = torch.load(tmp_path / "last.ckpt", map_location="cpu", weights_only=False)
    assert saved["global_step"] == 2


def test_resume_preserves_ema_and_checks_layout(tmp_path, monkeypatch):
    cfg, path, argv = training_args(tmp_path)
    opt = cfg["default"]["optimization"]
    last = tmp_path / "last.ckpt"
    for epoch in (1, 2):
        opt["max_epochs"] = epoch
        path.write_text(yaml.safe_dump(cfg))
        monkeypatch.setattr(sys, "argv", argv if epoch == 1 else [*argv, "--resume", str(last)])
        train.main()
        state = torch.load(last, map_location="cpu", weights_only=False)
        assert state["global_step"] == 2 * epoch
        assert state["pytc.affinity"] == "X-1,Y-1,Z-1"
        ema = (state.get("callbacks") or {}).get("EMAWeightsCallback", {}).get("ema_state")
        assert ema and {"model." + name for name in ema} == set(state["state_dict"])
        assert state["callbacks"]["EMAWeightsCallback"]["updates"] == 2 * epoch
    state_no_ema = {**state, "callbacks": {}, "epoch": 1, "global_step": 2}
    torch.save(state_no_ema, last)
    opt["max_epochs"] = 2
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", [*argv, "--resume", str(last)])
    train.main()
    resumed = torch.load(last, map_location="cpu", weights_only=False)
    assert resumed["callbacks"]["EMAWeightsCallback"]["updates"] == 2
    torch.save({**state, "optimizer": None, "optimizer_states": [{}]}, last)
    with pytest.raises(ValueError, match="format_version=2"):
        train.main()
    torch.save({**state, "format_version": 1}, last)
    with pytest.raises(ValueError, match="format_version=2"):
        train.main()
    for tag in (None, "Z+1,Y+1,X+1"):
        state["pytc.affinity"] = tag
        torch.save(state, last)
        with pytest.raises(ValueError, match="same affinity"):
            train.main()


def test_strict_config_and_bool_unsigned_and_scheduler_parity(tmp_path, monkeypatch):
    path = recipe(tmp_path)
    bad = tmp_path / "bad.yaml"
    for patch_fn, match in (
        (lambda d: d["default"]["optimization"].update(bogus_knob=1), "Unsupported recipe keys"),
        (
            lambda d: d["default"]["data"]["dataloader"].update(target_context=[1, 0, 0]),
            "target_context",
        ),
        (
            lambda d: d["default"]["data"]["label_transform"]["targets"][0]["kwargs"].update(
                bogus=1
            ),
            "Unsupported affinity target kwargs",
        ),
        (
            lambda d: d["default"]["optimization"]["scheduler"].update(interval="batch"),
            "Unsupported scheduler interval",
        ),
    ):
        d = yaml.safe_load(path.read_text())
        patch_fn(d)
        bad.write_text(yaml.safe_dump(d))
        with pytest.raises(ValueError, match=match):
            train.load_recipe(bad)

    cfg = train.load_recipe(path)
    pipe = train.build_native_gpu_pipeline(cfg)
    img = np.zeros((4, 8, 8), dtype=np.uint8)
    assert train.ResidentPatches(img, np.ones((4, 8, 8), dtype=bool), pipe, 1, "cpu") is not None
    bin_doc = yaml.safe_load(path.read_text())
    bin_doc["default"]["model"]["out_channels"] = 1
    bin_doc["default"]["data"]["label_transform"]["targets"] = [
        {"name": "binary", "kwargs": {"segment_id": 5}}
    ]
    bad.write_text(yaml.safe_dump(bin_doc))
    res = train.build_native_gpu_pipeline(train.load_recipe(bad)).cpu_sample_transform(
        {"image": img, "label": np.full((4, 8, 8), 5, dtype=np.uint16)}
    )
    assert res["label"].dtype == torch.int64 and int(res["label"][0, 0, 0, 0]) == 5

    model = train._build_model(cfg)
    opt = train._build_optimizer(cfg, model)
    assert {0.0, float(cfg.optimization.optimizer.weight_decay)} <= {
        g["weight_decay"] for g in opt.param_groups
    } and cfg.optimization.gradient_clip_val == 1.0

    tcfg, tpath, argv = training_args(tmp_path)
    tcfg["default"]["optimization"].update(max_epochs=1, n_steps_per_epoch=4, max_steps=2)
    tpath.write_text(yaml.safe_dump(tcfg))
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    mid = torch.load(tmp_path / "last.ckpt", map_location="cpu", weights_only=False)
    assert (mid["epoch"], mid["next_batch_idx"], mid["global_step"]) == (0, 2, 2)
    tcfg["default"]["optimization"]["max_steps"] = -1
    tpath.write_text(yaml.safe_dump(tcfg))
    monkeypatch.setattr(sys, "argv", [*argv, "--resume", str(tmp_path / "last.ckpt")])
    train.main()
    done = torch.load(tmp_path / "last.ckpt", map_location="cpu", weights_only=False)
    assert (done["epoch"], done["next_batch_idx"], done["global_step"]) == (1, 0, 4)


def test_read_supports_tiff_and_npy(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    arr = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    tif, npy = tmp_path / "snemi.tif", tmp_path / "snemi.npy"
    tifffile.imwrite(tif, arr)
    np.save(npy, arr)
    np.testing.assert_array_equal(train.read(tif, "main"), arr)
    np.testing.assert_array_equal(train.read(npy, "main"), arr)
