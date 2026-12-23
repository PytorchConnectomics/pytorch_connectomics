"""Unit tests for scripts/export_onnx.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from connectomics.config import load_config, resolve_default_profiles
from connectomics.models import build_model

_SPEC = importlib.util.spec_from_file_location(
    "export_onnx_script", Path(__file__).resolve().parents[2] / "scripts/export_onnx.py"
)
assert _SPEC is not None and _SPEC.loader is not None
export_onnx = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(export_onnx)


def _save_linear_checkpoint(path: Path, *, include_ema: bool = True) -> None:
    payload: dict[str, object] = {
        "state_dict": {"model.weight": torch.tensor([[2.0]])},
    }
    if include_ema:
        payload["callbacks"] = {
            "EMAWeightsCallback": {"ema_state": {"weight": torch.tensor([[5.0]])}}
        }
    torch.save(payload, path)


def test_load_checkpoint_into_raw_and_ema(tmp_path):
    ckpt = tmp_path / "model.ckpt"
    _save_linear_checkpoint(ckpt, include_ema=True)

    raw_model = nn.Linear(1, 1, bias=False)
    export_onnx.load_checkpoint_into(raw_model, str(ckpt), weights="raw")
    assert raw_model.weight.item() == 2.0

    ema_model = nn.Linear(1, 1, bias=False)
    export_onnx.load_checkpoint_into(ema_model, str(ckpt), weights="ema")
    assert ema_model.weight.item() == 5.0


def test_load_checkpoint_into_rejects_missing_ema_and_missing_prefix(tmp_path):
    no_ema = tmp_path / "no_ema.ckpt"
    _save_linear_checkpoint(no_ema, include_ema=False)
    with pytest.raises(ValueError, match="no saved EMA state"):
        export_onnx.load_checkpoint_into(nn.Linear(1, 1, bias=False), str(no_ema), weights="ema")

    bad_prefix = tmp_path / "bad_prefix.ckpt"
    torch.save({"state_dict": {"weight": torch.tensor([[1.0]])}}, bad_prefix)
    with pytest.raises(ValueError, match="no 'model.'-prefixed weights"):
        export_onnx.load_checkpoint_into(
            nn.Linear(1, 1, bias=False), str(bad_prefix), weights="raw"
        )


def test_resolve_weights_source_follows_config_or_override():
    cfg_raw = SimpleNamespace(inference=SimpleNamespace(checkpoint_weights="raw"))
    cfg_ema = SimpleNamespace(inference=SimpleNamespace(checkpoint_weights="ema"))
    assert export_onnx.resolve_weights_source(cfg_raw, "auto") == "raw"
    assert export_onnx.resolve_weights_source(cfg_ema, "auto") == "ema"
    assert export_onnx.resolve_weights_source(cfg_ema, "raw") == "raw"
    assert export_onnx.resolve_weights_source(cfg_raw, "ema") == "ema"


def test_resolve_window_supports_2d_and_3d_and_rejects_mismatch():
    cfg_2d = SimpleNamespace(model=SimpleNamespace(input_size=[64, 64]))
    cfg_3d = SimpleNamespace(model=SimpleNamespace(input_size=[16, 32, 32]))

    assert export_onnx.resolve_window(cfg_2d, None) == (64, 64)
    assert export_onnx.resolve_window(cfg_2d, [32, 48]) == (32, 48)
    assert export_onnx.resolve_window(cfg_3d, None) == (16, 32, 32)
    assert export_onnx.resolve_window(cfg_3d, [8, 16, 16]) == (8, 16, 16)

    with pytest.raises(ValueError, match="expects 2 spatial dims"):
        export_onnx.resolve_window(cfg_2d, [8, 32, 32])
    with pytest.raises(ValueError, match="expects 3 spatial dims"):
        export_onnx.resolve_window(cfg_3d, [16, 16])
    with pytest.raises(ValueError, match="positive integers"):
        export_onnx.resolve_window(cfg_3d, [0, 16, 16])


def test_export_onnx_model_handles_dynamo_kwarg(monkeypatch, tmp_path):
    model = nn.Conv2d(1, 1, 3, padding=1).eval()
    dummy = torch.randn(1, 1, 8, 8)
    out = tmp_path / "m.onnx"
    captured: list[dict[str, object]] = []

    def fake_export_with_dynamo(m, args, f, *, dynamo=True, **kwargs):
        captured.append({"dynamo": dynamo, **kwargs})

    def fake_export_legacy(m, args, f, **kwargs):
        captured.append(kwargs)

    monkeypatch.setattr(torch.onnx, "export", fake_export_with_dynamo)
    export_onnx.export_onnx_model(model, dummy, out, opset=17)
    assert captured[-1]["dynamo"] is False
    assert captured[-1]["opset_version"] == 17
    assert captured[-1]["dynamic_axes"] == {"image": {0: "batch"}, "logits": {0: "batch"}}

    monkeypatch.setattr(torch.onnx, "export", fake_export_legacy)
    export_onnx.export_onnx_model(model, dummy, out, opset=18)
    assert "dynamo" not in captured[-1]
    assert captured[-1]["opset_version"] == 18


def test_main_exports_2d_model_with_config_ema_weights(monkeypatch, tmp_path):
    cfg_path = tmp_path / "model_2d.yaml"
    cfg_path.write_text(
        "default:\n"
        "  model:\n"
        "    arch:\n"
        "      type: mednext_custom\n"
        "    in_channels: 1\n"
        "    out_channels: 1\n"
        "    input_size: [16, 32]\n"
        "    output_size: [16, 32]\n"
        "    mednext:\n"
        "      base_channels: 4\n"
        "      dim: 2d\n"
        "      exp_r: 1\n"
        "      block_counts: [1,1,1,1,1,1,1,1,1]\n"
        "  inference:\n"
        "    checkpoint_weights: ema\n"
    )
    cfg = resolve_default_profiles(load_config(cfg_path), mode="test")
    base_model = build_model(cfg)
    raw_state = {f"model.{k}": torch.zeros_like(v) for k, v in base_model.state_dict().items()}
    ema_state = {k: torch.full_like(v, 0.25) for k, v in base_model.state_dict().items()}
    ckpt_path = tmp_path / "ema.ckpt"
    torch.save(
        {
            "state_dict": raw_state,
            "callbacks": {"EMAWeightsCallback": {"ema_state": ema_state}},
        },
        ckpt_path,
    )

    out_path = tmp_path / "exported" / "model.onnx"
    ref_path = tmp_path / "ref.npz"
    captured: dict[str, object] = {}

    def fake_export(model, args, f, *, dynamo=True, **kwargs):
        captured["model"] = model
        captured["input_shape"] = tuple(args[0].shape)
        captured["dynamo"] = dynamo
        Path(f).write_bytes(b"onnx")

    monkeypatch.setattr(torch.onnx, "export", fake_export)
    export_onnx.main(
        [
            "--config",
            str(cfg_path),
            "--checkpoint",
            str(ckpt_path),
            "--output",
            str(out_path),
            "--reference",
            str(ref_path),
        ]
    )

    assert out_path.is_file()
    assert captured["input_shape"] == (1, 1, 16, 32)
    assert captured["dynamo"] is False
    exported_model = captured["model"]
    assert isinstance(exported_model, torch.nn.Module)
    first_param = next(exported_model.parameters())
    assert torch.allclose(first_param, torch.full_like(first_param, 0.25))

    ref = np.load(ref_path)
    assert ref["image"].shape == (1, 1, 16, 32)
    assert ref["logits"].shape == (1, 1, 16, 32)


def test_verification_fails_closed():
    ref = np.ones((1, 2, 3))
    export_onnx.verify_logits(ref.copy(), ref, 0.0)
    for bad in (ref[0], ref * np.nan, ref * np.inf, ref * 2):
        with pytest.raises(SystemExit):
            export_onnx.verify_logits(bad, ref, 1e-4)
    with pytest.raises(ValueError):
        export_onnx.verify_logits(ref, ref, np.nan)


def test_export_prunes_and_reorders_head(monkeypatch, tmp_path):
    model = nn.Conv3d(1, 4, 1).eval()
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            arch=SimpleNamespace(type="conv"),
            input_size=[2, 3, 4],
            in_channels=1,
            out_channels=4,
            mednext_depthwise_impl="shift_sum",
        )
    )
    monkeypatch.setattr(export_onnx, "load_config", lambda _: cfg)
    monkeypatch.setattr(export_onnx, "resolve_default_profiles", lambda cfg, mode: cfg)
    monkeypatch.setattr(export_onnx, "build_model", lambda _: model)
    monkeypatch.setattr(export_onnx, "load_checkpoint_into", lambda *a, **kw: None)

    def check_head(head, dummy, output, opset):
        assert head.out_channels == 2
        torch.testing.assert_close(head(dummy), model(dummy)[:, [3, 1]])
        output.write_bytes(b"example")

    monkeypatch.setattr(export_onnx, "export_onnx_model", check_head)
    argv = [
        "--config",
        "cfg",
        "--checkpoint",
        "ckpt",
        "--output",
        str(tmp_path / "out.onnx"),
        "--weights",
        "raw",
        "--channels",
    ]
    export_onnx.main([*argv, "3", "1"])
    assert cfg.model.mednext_depthwise_impl == "native"
    assert model.out_channels == 4
    with pytest.raises(ValueError, match="distinct"):
        export_onnx.main([*argv, "0", "0"])


def test_abiss_preset_rejects_banis_and_non_xyz():
    path = Path(__file__).resolve().parents[2] / "deploy/train/affinity.yaml"
    cfg = resolve_default_profiles(load_config(path), mode="test")
    assert export_onnx.abiss_channels(cfg) is None
    cfg.model.out_channels = 12
    assert export_onnx.abiss_channels(cfg) == [0, 1, 2]
    kwargs = cfg.data.label_transform.targets[0]["kwargs"]
    kwargs["affinity_mode"] = "banis"
    with pytest.raises(ValueError, match="ABISS|abiss"):
        export_onnx.abiss_channels(cfg)
    kwargs["affinity_mode"] = "deepem"
    kwargs["offsets"] = ["1-0-0", "0-1-0", "0-0-1"]
    with pytest.raises(ValueError, match="ABISS|abiss"):
        export_onnx.abiss_channels(cfg)


def test_half_precision_keeps_float32_interface():
    seen = []

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, x):
            seen.append((x.dtype, self.scale.dtype))
            return x * self.scale

    out = export_onnx.HalfPrecision(Probe())(torch.ones(1, 1, 4, 4))
    assert seen == [(torch.float16, torch.float16)]
    assert out.dtype == torch.float32 and out.unique().tolist() == [2.0]


def test_with_activation_and_export_output_name(monkeypatch, tmp_path):
    model = nn.Conv3d(1, 3, 1).eval()
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            arch=SimpleNamespace(type="conv"),
            input_size=[2, 3, 4],
            in_channels=1,
            out_channels=3,
            mednext_depthwise_impl="native",
        )
    )
    monkeypatch.setattr(export_onnx, "load_config", lambda _: cfg)
    monkeypatch.setattr(export_onnx, "resolve_default_profiles", lambda cfg, mode: cfg)
    monkeypatch.setattr(export_onnx, "build_model", lambda _: model)
    monkeypatch.setattr(export_onnx, "load_checkpoint_into", lambda *a, **kw: None)

    captured: dict[str, object] = {}

    def fake_export(net, dummy, output, opset, output_name="logits"):
        captured["output_name"] = output_name
        with torch.no_grad():
            captured["out"] = net(dummy)
        output.write_bytes(b"fake")

    fake_props: list[tuple[str, str]] = []

    class _FakeProps:
        def add(self, *, key: str, value: str) -> None:
            fake_props.append((key, value))

    fake_onnx = SimpleNamespace(
        load=lambda p: SimpleNamespace(metadata_props=_FakeProps()),
        save=lambda g, p: None,
    )
    monkeypatch.setitem(__import__("sys").modules, "onnx", fake_onnx)
    monkeypatch.setattr(export_onnx, "export_onnx_model", fake_export)

    ref_path = tmp_path / "ref.npz"
    export_onnx.main(
        [
            "--config",
            "cfg",
            "--checkpoint",
            "ckpt",
            "--output",
            str(tmp_path / "out.onnx"),
            "--weights",
            "raw",
            "--activation",
            "sigmoid",
            "--reference",
            str(ref_path),
        ]
    )

    assert captured["output_name"] == "probabilities"
    assert fake_props == [("pytc.activation", "sigmoid")]
    ref = np.load(ref_path)
    assert "probabilities" in ref and "logits" not in ref
    torch.testing.assert_close(captured["out"], torch.from_numpy(ref["probabilities"]))
    assert float(ref["probabilities"].min()) >= 0.0 and float(ref["probabilities"].max()) <= 1.0


def test_auto_activation_defaults_from_config_abiss_and_mixed():
    snemi_cfg = resolve_default_profiles(
        load_config(
            Path(__file__).resolve().parents[2] / "tutorials/neuron_snemi/neuron_snemi.yaml"
        ),
        mode="test",
    )
    spec, out_name, meta = export_onnx.resolve_export_activation(snemi_cfg, "auto", 12, None)
    assert (spec, out_name, meta) == ("sigmoid", "probabilities", "sigmoid")
    assert export_onnx.resolve_export_activation(snemi_cfg, "none", 12, None) == (
        "none",
        "logits",
        None,
    )

    abiss_cfg = resolve_default_profiles(
        load_config(Path(__file__).resolve().parents[2] / "deploy/train/affinity.yaml"),
        mode="test",
    )
    assert export_onnx.resolve_export_activation(abiss_cfg, "auto", 3, None, is_abiss=True) == (
        "sigmoid",
        "probabilities",
        "sigmoid",
    )
    assert export_onnx.resolve_export_activation(abiss_cfg, "auto", 3, None, is_abiss=False) == (
        "none",
        "logits",
        None,
    )

    mixed_cfg = SimpleNamespace(
        inference=SimpleNamespace(
            model=SimpleNamespace(
                channel_activations=[
                    {"channels": "0:2", "activation": "sigmoid"},
                    {"channels": "2:3", "activation": "tanh"},
                ]
            )
        )
    )
    spec, out_name, meta = export_onnx.resolve_export_activation(mixed_cfg, "auto", 3, None)
    assert out_name == "output" and meta == "mixed"
    assert spec == [([0, 1], "sigmoid"), ([2], "tanh")]
    raw = torch.tensor([[[[[-2.0]]], [[[1.0]]], [[[0.5]]]]])
    out = export_onnx.apply_activation_spec(raw, spec)
    expected = torch.cat([torch.sigmoid(raw[:, :2]), torch.tanh(raw[:, 2:3])], dim=1)
    torch.testing.assert_close(out, expected)
