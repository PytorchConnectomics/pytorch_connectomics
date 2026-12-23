#!/usr/bin/env python3
"""Export a trained checkpoint to ONNX.

    python scripts/export_onnx.py --config tutorials/neuron_snemi/neuron_snemi.yaml \
        --checkpoint outputs/.../checkpoints/step=00200000.ckpt --output model.onnx

The graph is the MAIN head only. Deep supervision is switched off before tracing, so the
auxiliary scales are neither computed nor emitted -- which is what the inference path
consumes. The output is RAW LOGITS by default: the activation named by the config
(``inference.channel_activations``, e.g. ``scale_sigmoid``) is applied downstream by the
inference stage, not inside the model, unless ``--activation`` bakes it into the graph
(recording ``pytc.activation`` metadata so ``deploy/infer`` avoids double-activation).

Weights default to ``inference.checkpoint_weights`` from the config (``raw`` or ``ema``),
matching Lightning inference; override with ``--weights raw|ema``.

Spatial dims are FIXED at the training window (``model.input_size`` — ``[H, W]`` for 2D or
``[D, H, W]`` for 3D — unless ``--window`` overrides it); only the batch axis is dynamic.
This is deliberate for normalization layers that carry no running statistics -- MedNeXt uses
``GroupNorm(num_groups=C, num_channels=C)``, so its statistics are computed over the window's
spatial extent and the forward pass is window-size dependent. A dynamic spatial axis would
export cleanly and then return silently wrong output at any other size.

``--check`` verifies the export by running onnxruntime against PyTorch on the same input and
reporting the difference. Verification requires onnxruntime. Use ``--abiss`` to validate
destination-stored XYZ edges, drop auxiliary channels and tag the graph for inference.

``--fp16`` runs the network in half precision for faster CUDA inference. Input and output stay
float32, so the graph works in the same worker. Check segmentation quality before switching.

Neither ``onnx`` nor ``onnxruntime`` is a dependency of this project, and ``torch.onnx.export``
needs ``onnx`` to serialize. Rather than adding them to a shared training environment, layer a
venv over it::

    python -m venv --system-site-packages /tmp/onnx-venv
    /tmp/onnx-venv/bin/pip install onnx onnxruntime
    /tmp/onnx-venv/bin/python scripts/export_onnx.py ...
"""

from __future__ import annotations

import argparse
import inspect
import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

# Add parent directory to path for direct script execution.
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from connectomics.augment.targets import ABISS_AFFINITY, ABISS_OFFSETS  # noqa: E402
from connectomics.config import load_config  # noqa: E402
from connectomics.config.pipeline.stage_resolver import resolve_default_profiles  # noqa: E402
from connectomics.models import build_model  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--config", required=True, help="config YAML the checkpoint was trained with"
    )
    parser.add_argument("--checkpoint", required=True, help="Lightning .ckpt to export")
    parser.add_argument("--output", required=True, help="destination .onnx path")
    parser.add_argument(
        "--weights",
        choices=("auto", "raw", "ema"),
        default="auto",
        help="checkpoint weights to export ('auto' follows inference.checkpoint_weights)",
    )
    parser.add_argument(
        "--window",
        type=int,
        nargs="+",
        default=None,
        metavar="DIM",
        help="fixed spatial input size (H W for 2D or D H W for 3D); defaults to model.input_size",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--channels",
        type=int,
        nargs="+",
        help="prune the final convolution to these output indices, in order",
    )
    selection.add_argument(
        "--abiss",
        action="store_true",
        help="validate and mark X-1, Y-1, Z-1 destination affinities, dropping auxiliary channels",
    )
    parser.add_argument(
        "--reference",
        default=None,
        help="optional .npz to write with the traced input and PyTorch output",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run onnxruntime against PyTorch and report the max absolute difference",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        help="max RELATIVE difference accepted by --check (|diff|max / |reference|max). "
        "Default 1e-4, or 1e-2 with --fp16",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="run the network in half precision for faster CUDA inference (float32 input and output)",
    )
    parser.add_argument(
        "--activation",
        choices=("none", "sigmoid", "scale_sigmoid", "tanh", "softmax"),
        default="none",
        help="optional activation layer appended inside the exported ONNX graph (default: none)",
    )
    return parser.parse_args(argv)


def resolve_weights_source(cfg: Any, weights_arg: str) -> str:
    source = cfg.inference.checkpoint_weights if weights_arg == "auto" else weights_arg
    if source not in {"raw", "ema"}:
        raise ValueError(f"weights source must be 'raw' or 'ema', got {source!r}")
    return str(source)


def resolve_window(cfg: Any, window_arg: list[int] | None) -> tuple[int, ...]:
    expected = tuple(int(v) for v in cfg.model.input_size)
    window = tuple(int(v) for v in window_arg) if window_arg is not None else expected
    if len(window) not in (2, 3) or any(v <= 0 for v in window):
        raise ValueError(
            f"spatial window must contain 2 or 3 positive integers, got {list(window)}"
        )
    if expected and len(window) != len(expected):
        raise ValueError(
            f"--window expects {len(expected)} spatial dims to match "
            f"model.input_size={list(expected)}, got {list(window)}"
        )
    return window


def load_checkpoint_into(
    model: torch.nn.Module, checkpoint_path: str, weights: str = "raw"
) -> str | None:
    """Load a Lightning checkpoint's raw or EMA model weights, strictly.

    Lightning stores the module under ``model.``; the wrapper this function receives is that
    submodule, so exactly one prefix is stripped for raw weights, while EMA weights are
    already keyed like ``model.state_dict()``. Strict loading is the point -- a silently
    partial load exports an ONNX file full of freshly initialized weights.
    """
    if weights not in {"raw", "ema"}:
        raise ValueError(f"weights must be 'raw' or 'ema', got {weights!r}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{checkpoint_path} is not a checkpoint dictionary")
    affinity = checkpoint.get("pytc.affinity")
    if weights == "ema":
        from connectomics.training.lightning.callbacks.ema import load_ema_state_dict

        ema_state = load_ema_state_dict(checkpoint)
        if ema_state is None:
            raise ValueError(
                f"{checkpoint_path} has no saved EMA state; pass --weights raw to export "
                "training weights"
            )
        model.load_state_dict(ema_state, strict=True)
        return affinity

    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"{checkpoint_path} has no 'state_dict' mapping")
    stripped = {k[len("model.") :]: v for k, v in state_dict.items() if k.startswith("model.")}
    if not stripped:
        raise ValueError(f"{checkpoint_path} has no 'model.'-prefixed weights in its state_dict")
    model.load_state_dict(stripped, strict=True)
    return affinity


def disable_deep_supervision(model: torch.nn.Module) -> None:
    """Trace the main head alone, without gradient checkpointing.

    Deep-supervision trunks return a list of scales, which would make the ONNX graph carry
    four outputs no inference path reads. Gradient checkpointing re-enters the graph during
    tracing and is unnecessary under no_grad.
    """
    trunk = getattr(model, "model", model)
    if hasattr(trunk, "do_ds"):
        trunk.do_ds = False
    model.supports_deep_supervision = False
    if getattr(trunk, "outside_block_checkpointing", False):
        trunk.outside_block_checkpointing = False
    for module in trunk.modules():
        if hasattr(module, "do_checkpointing"):
            module.do_checkpointing = False


class HalfPrecision(torch.nn.Module):
    """Run a network in fp16 behind the float32 image and logits that the worker expects."""

    def __init__(self, network: torch.nn.Module):
        super().__init__()
        self.network = network.half()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.network(image.half()).float()


def apply_activation(tensor: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "none":
        return tensor
    if activation == "sigmoid":
        return torch.sigmoid(tensor)
    if activation == "scale_sigmoid":
        return torch.sigmoid(tensor * 0.2)
    if activation == "tanh":
        return torch.tanh(tensor)
    if activation == "softmax":
        return torch.softmax(tensor, dim=1)
    raise ValueError(f"Unsupported activation: {activation!r}")


def output_name_for_activation(activation: str) -> str:
    if activation == "none":
        return "logits"
    if activation in {"sigmoid", "scale_sigmoid", "softmax"}:
        return "probabilities"
    if activation == "tanh":
        return "output"
    raise ValueError(f"Unsupported activation: {activation!r}")


class WithActivation(torch.nn.Module):
    """Append an activation layer inside the exported ONNX graph."""

    def __init__(self, network: torch.nn.Module, activation: str):
        super().__init__()
        self.network = network
        self.activation = activation

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return apply_activation(self.network(image), self.activation)


def export_onnx_model(
    model: torch.nn.Module,
    dummy: torch.Tensor,
    output: Path,
    opset: int,
    output_name: str = "logits",
) -> None:
    export_kwargs: dict[str, Any] = {
        "input_names": ["image"],
        "output_names": [output_name],
        "dynamic_axes": {"image": {0: "batch"}, output_name: {0: "batch"}},
        "opset_version": opset,
        "do_constant_folding": True,
    }
    # Legacy exporter supports dynamic_axes and needs only onnx (not onnxscript) on PyTorch >=2.9.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, (dummy,), str(output), **export_kwargs)


def verify_logits(actual: np.ndarray, expected: np.ndarray, tolerance: float) -> None:
    if actual.shape != expected.shape:
        raise SystemExit(f"ONNX shape {actual.shape} differs from PyTorch {expected.shape}")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("--tolerance must be finite and non-negative")
    diff = float(np.abs(actual - expected).max())
    relative = diff / max(float(np.abs(expected).max()), 1e-12)
    print(f"onnxruntime vs torch: max |diff| = {diff:.3e}, relative = {relative:.3e}")
    if not math.isfinite(relative) or relative > tolerance:
        raise SystemExit(f"ONNX output differs from PyTorch by {relative:.3e} relative")


def abiss_channels(cfg: Any) -> list[int] | None:
    from connectomics.data.processing.affinity import (
        resolve_affinity_channel_groups_from_cfg,
        resolve_affinity_mode_from_cfg,
    )

    groups = resolve_affinity_channel_groups_from_cfg(cfg)
    if (
        resolve_affinity_mode_from_cfg(cfg) != "deepem"
        or not groups
        or groups[0][0][0] != 0
        or tuple(groups[0][1][:3]) != ABISS_OFFSETS
        or cfg.model.out_channels < 3
    ):
        raise ValueError(
            "--abiss requires X-1, Y-1, Z-1 destination affinities at channels 0, 1, 2"
        )
    return [0, 1, 2] if cfg.model.out_channels > 3 else None


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    cfg = resolve_default_profiles(load_config(args.config), mode="test")
    window = resolve_window(cfg, args.window)
    weights = resolve_weights_source(cfg, args.weights)
    print(
        f"arch={cfg.model.arch.type} in={cfg.model.in_channels} "
        f"out={cfg.model.out_channels} window={list(window)} weights={weights}"
    )

    # The compiled shift-sum kernel has the same parameters as a depthwise Conv3d.
    # Trace one ONNX Conv instead of expanding each kernel tap into a slice and add.
    if getattr(cfg.model, "mednext_depthwise_impl", None) == "shift_sum":
        cfg.model.mednext_depthwise_impl = "native"
    model = build_model(cfg)
    affinity = load_checkpoint_into(model, args.checkpoint, weights=weights)
    if affinity is not None and (affinity != ABISS_AFFINITY or args.channels):
        raise ValueError("Incompatible checkpoint affinity layout or channel override")
    if args.abiss or affinity:
        args.channels = abiss_channels(cfg)
    model.eval()
    disable_deep_supervision(model)

    torch.manual_seed(0)
    dummy = torch.randn(1, cfg.model.in_channels, *window)
    with torch.no_grad():
        reference = model(dummy)
    if not torch.is_tensor(reference):
        raise TypeError(
            f"expected a single output tensor after disabling deep supervision, got {type(reference)}"
        )
    print(
        f"torch: {tuple(dummy.shape)} -> {tuple(reference.shape)} "
        f"range [{reference.min():.4f}, {reference.max():.4f}]"
    )

    output_name = output_name_for_activation(args.activation)

    def _wrap(module: torch.nn.Module) -> torch.nn.Module:
        wrapped: torch.nn.Module = HalfPrecision(module) if args.fp16 else module
        if args.activation != "none":
            wrapped = WithActivation(wrapped, args.activation)
        return wrapped

    def _export(module: torch.nn.Module) -> None:
        wrapped = _wrap(module)
        if output_name == "logits":
            export_onnx_model(wrapped, dummy, output, opset=args.opset)
        else:
            export_onnx_model(wrapped, dummy, output, opset=args.opset, output_name=output_name)

    if args.channels:
        from connectomics.inference.channel_pruning import pruned_output_conv_context

        if len(set(args.channels)) != len(args.channels) or any(
            idx < 0 or idx >= reference.size(1) for idx in args.channels
        ):
            raise ValueError("--channels requires distinct in-range output indices")
        reference = reference[:, args.channels]
        with pruned_output_conv_context(model, args.channels) as pruned:
            assert isinstance(pruned, torch.nn.Module)
            _export(pruned)
    else:
        _export(model)
    reference = apply_activation(reference, args.activation)
    if args.activation != "none":
        print(
            f"activation={args.activation} output={output_name} "
            f"range [{reference.min():.4f}, {reference.max():.4f}]"
        )
    metadata: dict[str, str] = {}
    if args.abiss or affinity:
        metadata["pytc.affinity"] = ABISS_AFFINITY
    if args.activation != "none":
        metadata["pytc.activation"] = args.activation
    if metadata:
        import onnx

        graph = onnx.load(output)
        for key, value in metadata.items():
            graph.metadata_props.add(key=key, value=value)
        onnx.save(graph, output)
    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB, opset {args.opset})")

    if args.reference:
        np.savez_compressed(args.reference, image=dummy.numpy(), **{output_name: reference.numpy()})
        print(f"wrote {args.reference}")

    if args.check:
        try:
            import onnxruntime as ort  # noqa: PLC0415
        except ImportError as exc:
            raise SystemExit("--check requires onnxruntime") from exc
        session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
        actual = session.run([output_name], {"image": dummy.numpy()})[0]
        tolerance = args.tolerance if args.tolerance is not None else (1e-2 if args.fp16 else 1e-4)
        verify_logits(actual, reference.numpy(), tolerance)
        print("export verified")


if __name__ == "__main__":
    main()
