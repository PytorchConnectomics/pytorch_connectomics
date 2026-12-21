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
        "      type: monai_unet\n"
        "    in_channels: 1\n"
        "    out_channels: 1\n"
        "    input_size: [16, 16]\n"
        "    output_size: [16, 16]\n"
        "    monai:\n"
        "      filters: [4, 8]\n"
        "      num_res_units: 1\n"
        "      kernel_size: 3\n"
        "      dropout: 0.0\n"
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
    assert captured["input_shape"] == (1, 1, 16, 16)
    assert captured["dynamo"] is False
    exported_model = captured["model"]
    assert isinstance(exported_model, torch.nn.Module)
    first_param = next(exported_model.parameters())
    assert torch.allclose(first_param, torch.full_like(first_param, 0.25))

    ref = np.load(ref_path)
    assert ref["image"].shape == (1, 1, 16, 16)
    assert ref["logits"].shape == (1, 1, 16, 16)
