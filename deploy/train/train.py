"""Train a single-head 3D MedNeXt model in pure PyTorch from resident HDF5 volumes."""

from __future__ import annotations

import argparse
import math
import os
import random
import socket
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from connectomics.augment.relabel import (
    FLOAT32_EXACT_INT_MAX,
    normalize_image_gpu,
    relabel_patch_local,
)
from connectomics.augment.targets import (
    ABISS_AFFINITY,
    ABISS_OFFSETS,
    GPUTargetGenerator,
    parse_offsets,
)
from connectomics.models.architectures.mednext import (
    MedNeXt,
    apply_mednext_depthwise_impl,
    apply_xy_levels,
    create_mednext_v1,
)
from connectomics.models.losses.per_channel_bce import PerChannelBCEWithLogitsLoss
from connectomics.models.memory_format import apply_channels_last_3d, to_channels_last_3d_if_5d

_SUPPORTED_AUGS = frozenset(
    {"backend", "flip", "rotate", "symmetry", "intensity", "gaussian_noise"}
)


class _Node(dict):
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _merge(base: dict[str, Any], override: dict[str, Any], path: str = "") -> _Node:
    if not isinstance(override, dict):
        raise ValueError(f"Expected mapping at {path or 'default'}")
    unknown = set(override) - set(base)
    if unknown:
        raise ValueError(f"Unsupported recipe keys at {path or 'default'}: {sorted(unknown)}")
    out = _Node(
        {
            k: _merge(v, {}, f"{path}.{k}" if path else k) if isinstance(v, dict) else v
            for k, v in base.items()
        }
    )
    for k, v in override.items():
        sub = f"{path}.{k}" if path else k
        if isinstance(out.get(k), dict):
            out[k] = _merge(out[k], {} if v is None else v, sub)
        else:
            out[k] = v
    return out


_DEFAULTS: dict[str, Any] = yaml.safe_load("""
model:
  arch: {type: mednext, profile: null}
  input_size: [32, 160, 160]
  output_size: [32, 160, 160]
  in_channels: 1
  out_channels: 3
  heads: {}
  external_weights_path: null
  mednext: {size: S, kernel_size: 3, checkpoint_style: null, norm: group, dim: 3d,
            base_channels: 32, exp_r: 4, do_res: true, do_res_up_down: true,
            block_counts: [2,2,2,2,2,2,2,2,2], grn: false, xy_levels: 0}
  mednext_freeze_dummy_tensor: true
  channels_last_3d: false
  compile: false
  compile_mode: default
  mednext_depthwise_impl: native
  loss: {deep_supervision: false, losses: [], loss_balancing: {strategy: null}}
data:
  dataloader: {batch_size: 1, patch_size: [], target_context: [0, 0, 0]}
  image_transform: {normalize: "0-1", clip_percentile_low: 0.0, clip_percentile_high: 1.0, channelwise: false}
  label_transform: {erosion: 0, relabel_connected_components: false, targets: []}
  augmentation:
    backend: native
    symmetry: none
    flip: {enabled: false, prob: 0.5, spatial_axis: null}
    rotate: {enabled: false, prob: 0.5, spatial_axes: [1, 2]}
    intensity: {enabled: false, prob: 0.5, shift: 0.1, scale: 0.1}
    gaussian_noise: {enabled: false, prob: 0.2, std: 0.05}
optimization:
  max_epochs: 1
  max_steps: null
  n_steps_per_epoch: 1
  accumulate_grad_batches: 1
  precision: 32-true
  gradient_clip_val: 1.0
  gradient_clip_algorithm: norm
  benchmark: false
  deterministic: false
  ddp_find_unused_parameters: false
  ddp_static_graph: false
  optimizer: {name: AdamW, lr: 0.0001, weight_decay: 0.01, betas: [0.9, 0.999], eps: 1.0e-8,
              momentum: 0.9, fused: false, merge_param_groups: false}
  scheduler: {name: CosineAnnealingLR, t_max: null, max_iter: null, warmup_epochs: 0,
              warmup_start_lr: 1.0e-6, warmup_factor: null, min_lr: 1.0e-6,
              step_size: 30, gamma: 0.1, interval: epoch, frequency: 1}
  ema: {enabled: false, decay: 0.999, warmup_steps: 0, copy_buffers: true, device: null}
""")


def load_recipe(path: Path) -> _Node:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc.keys()) != {"default"}:
        raise ValueError("Expected one self-contained default section")
    cfg = _merge(_DEFAULTS, doc["default"] or {})
    model, data, opt = cfg.model, cfg.data, cfg.optimization
    if any(int(v) != 0 for v in data.dataloader.target_context):
        raise ValueError("Non-zero target_context is not supported in standalone train; use master")
    if data.augmentation.backend != "native" or data.label_transform.relabel_connected_components:
        raise ValueError(
            "Use native augmentation and prelabel connected components before training"
        )
    for k, v in data.augmentation.items():
        if k not in _SUPPORTED_AUGS and isinstance(v, dict) and v.get("enabled"):
            raise ValueError(f"Unsupported standalone augmentation {k!r}; use master branch")
    targets = data.label_transform.targets
    if len(targets) != 1 or not isinstance(targets[0], dict):
        raise ValueError("Declare one binary or ABISS affinity target")
    target = targets[0]
    if set(target) - {"name", "kwargs"}:
        raise ValueError(f"Unsupported target keys: {sorted(set(target) - {'name', 'kwargs'})}")
    kw = target.get("kwargs") or {}
    if not isinstance(kw, dict):
        raise ValueError("Target kwargs must be a mapping")
    if target.get("name") == "affinity":
        unknown_kw = set(kw) - {"affinity_mode", "offsets", "long_range", "semantic"}
        if unknown_kw:
            raise ValueError(f"Unsupported affinity target kwargs: {sorted(unknown_kw)}")
        if (
            kw.get("affinity_mode", "deepem") != "deepem"
            or kw.get("long_range") is not None
            or kw.get("semantic")
            or tuple(parse_offsets(kw.get("offsets", ABISS_OFFSETS))) != ABISS_OFFSETS
            or model.out_channels != 3
        ):
            raise ValueError("ABISS requires X-1, Y-1, Z-1 destination edges in that order")
    elif target.get("name") != "binary" or model.out_channels != 1:
        raise ValueError("Expected ABISS affinities or a one-channel binary target")
    elif set(kw) - {"segment_id"}:
        raise ValueError(f"Unsupported binary target kwargs: {sorted(set(kw) - {'segment_id'})}")
    size = list(model.input_size)
    if (
        len(size) != 3
        or min(size) < 1
        or size != list(model.output_size)
        or size != list(data.dataloader.patch_size)
    ):
        raise ValueError("Use matching 3D patch, input and output sizes")
    if model.arch.type not in {"mednext", "mednext_custom"} or model.arch.profile:
        raise ValueError("Choose an explicit MedNeXt type")
    if model.heads or model.loss.deep_supervision or model.external_weights_path:
        raise ValueError("Use a single output head and --resume for training checkpoints")
    losses = model.loss.losses or []
    if (
        len(losses) != 1
        or losses[0]["function"] != "PerChannelBCEWithLogitsLoss"
        or set(losses[0]) - {"function", "kwargs", "weight"}
        or (losses[0].get("kwargs") or {}).get("reduction") == "none"
        or model.loss.loss_balancing.strategy
    ):
        raise ValueError("Use one scalar PerChannelBCEWithLogitsLoss")
    if min(data.dataloader.batch_size, opt.n_steps_per_epoch, opt.accumulate_grad_batches) < 1:
        raise ValueError("Batch size, steps per epoch and accumulation must be positive")
    if opt.scheduler.name.lower() == "reducelronplateau":
        raise ValueError("Use a step or epoch scheduler without validation")
    if str(opt.scheduler.interval).lower() not in {"epoch", "step"}:
        raise ValueError(f"Unsupported scheduler interval {opt.scheduler.interval!r}")
    if str(opt.gradient_clip_algorithm).lower() not in {"norm", "value"}:
        raise ValueError(f"Unsupported gradient_clip_algorithm {opt.gradient_clip_algorithm!r}")
    return cfg


def read(path: Path, key: str) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        import tifffile

        return np.asarray(tifffile.imread(path))
    if suffix == ".npy":
        return np.asarray(np.load(path))
    with h5py.File(path, "r") as f:
        return f[key][...]


class NativePipeline:
    """Compact GPU-first normalization, geometric/photometric aug and target builder."""

    def __init__(self, cfg: _Node):
        self.patch_size = tuple(int(v) for v in cfg.data.dataloader.patch_size)
        self.img_cfg, self.aug = cfg.data.image_transform, cfg.data.augmentation
        targets = cfg.data.label_transform.targets
        self.preserve_ids = any(
            t.get("name") == "binary" and (t.get("kwargs") or {}).get("segment_id") is not None
            for t in targets
        )
        self.target_gen = GPUTargetGenerator(
            erosion=cfg.data.label_transform.erosion, targets=targets
        )

    def expanded_patch_size(self) -> tuple[int, ...]:
        return self.patch_size

    def cpu_sample_transform(self, sample: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        img, lbl = np.asarray(sample["image"]), np.asarray(sample["label"])
        img = img[None] if img.ndim == 3 else img
        lbl = lbl[None] if lbl.ndim == 3 else lbl
        if lbl.dtype == np.bool_:
            lbl = lbl.astype(np.uint8)
        if self.preserve_ids and np.issubdtype(lbl.dtype, np.unsignedinteger):
            if lbl.dtype == np.uint64 and lbl.size and int(lbl.max()) > np.iinfo(np.int64).max:
                raise OverflowError("uint64 label exceeds int64 range with preserve_ids=True")
            lbl = lbl.astype(np.int64, copy=False)
        elif not self.preserve_ids:
            lbl = relabel_patch_local(lbl)
        return {"image": torch.from_numpy(img), "label": torch.from_numpy(lbl)}

    def apply_gpu_batch(
        self, batch: dict[str, torch.Tensor], rng: np.random.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng() if rng is None else rng
        ic = self.img_cfg
        image = normalize_image_gpu(
            batch["image"],
            mode=ic.normalize,
            clip_percentile_low=float(ic.clip_percentile_low),
            clip_percentile_high=float(ic.clip_percentile_high),
            channelwise=bool(ic.channelwise),
        )
        label = batch["label"]
        flip_cfg, rot_cfg = self.aug.flip, self.aug.rotate
        sym = str(self.aug.symmetry or "none").lower()
        do_flip, do_rot = (
            bool(flip_cfg.enabled and float(flip_cfg.prob) > 0),
            bool(rot_cfg.enabled and float(rot_cfg.prob) > 0),
        )
        if sym != "none" or do_flip or do_rot:
            raw_axes = flip_cfg.spatial_axis
            axes = (
                (0, 1, 2)
                if (raw_axes is None or raw_axes == "random" or sym != "none")
                else ((int(raw_axes),) if isinstance(raw_axes, int) else tuple(raw_axes))
            )
            p_flip = 0.5 if sym != "none" else float(flip_cfg.prob)
            a0, a1 = (int(v) + 1 for v in rot_cfg.spatial_axes)
            imgs, lbls = [], []
            for im, lb in zip(image, label):
                if sym == "aniso2d" and im.shape[2] == im.shape[3] and rng.random() < 0.5:
                    im, lb = im.transpose(2, 3), lb.transpose(2, 3)
                elif sym == "iso3d" and im.shape[1] == im.shape[2] == im.shape[3]:
                    perm = tuple(int(x) + 1 for x in rng.permutation(3))
                    im, lb = im.permute(0, *perm), lb.permute(0, *perm)
                if do_flip or sym != "none":
                    dims = [ax + 1 for ax in axes if rng.random() < p_flip]
                    if dims:
                        im, lb = torch.flip(im, dims), torch.flip(lb, dims)
                if do_rot and rng.random() < float(rot_cfg.prob) and im.shape[a0] == im.shape[a1]:
                    k = int(rng.integers(1, 4))
                    im, lb = torch.rot90(im, k, dims=(a0, a1)), torch.rot90(lb, k, dims=(a0, a1))
                imgs.append(im)
                lbls.append(lb)
            image, label = torch.stack(imgs), torch.stack(lbls)
        if self.aug.intensity.enabled and rng.random() < float(self.aug.intensity.prob):
            s_lim, b_lim = float(self.aug.intensity.scale), float(self.aug.intensity.shift)
            image = image * (1.0 + float(rng.uniform(-s_lim, s_lim))) + float(
                rng.uniform(-b_lim, b_lim)
            )
        if self.aug.gaussian_noise.enabled and rng.random() < float(self.aug.gaussian_noise.prob):
            std = float(rng.uniform(0.0, float(self.aug.gaussian_noise.std)))
            if std > 0:
                g = torch.Generator(device=image.device).manual_seed(int(rng.integers(0, 2**31)))
                image = image + torch.randn(image.shape, generator=g, device=image.device) * std
        return self.target_gen({"image": image, "label": label})


build_native_gpu_pipeline = NativePipeline


class ResidentPatches:
    """Unfold creates strided views. Only the sampled batch is materialized."""

    def __init__(self, image, label, pipeline, channels, device):
        if label.ndim != 3 or label.dtype.kind not in "iub":
            raise ValueError("Labels must be a ZYX integer array")
        if image.shape not in ((channels, *label.shape), label.shape) or (
            image.ndim == 3 and channels != 1
        ):
            raise ValueError("Image channels and spatial shape must match the model and labels")
        size = pipeline.expanded_patch_size()
        if any(w > n for w, n in zip(size, label.shape)):
            raise ValueError(f"Augmented patch {size} exceeds volume {label.shape}")
        sample = pipeline.cpu_sample_transform({"image": image, "label": label})
        labels = sample["label"]
        high = labels.max().item()
        if high > FLOAT32_EXACT_INT_MAX:
            raise ValueError("Compact labels before spatial augmentation to preserve integer IDs")
        if not pipeline.preserve_ids:
            if high <= 127:
                sample["label"] = labels.to(torch.int8)
            elif high <= 32767:
                sample["label"] = labels.short()
        self.views = {}
        for name, tensor in sample.items():
            view = tensor.to(device)
            for axis, length in enumerate(size, 1):
                view = view.unfold(axis, length, 1)
            self.views[name] = view.permute(1, 2, 3, 0, 4, 5, 6)

    def draw(self, batch_size, generator, device):
        positions = tuple(
            torch.randint(n, (batch_size,), device=generator.device, generator=generator)
            for n in self.views["image"].shape[:3]
        )
        return {
            name: view[positions].to(device, non_blocking=True) for name, view in self.views.items()
        }


class _ModelWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def _build_model(cfg: _Node) -> _ModelWrapper:
    m, o = cfg.model, cfg.model.mednext
    if m.arch.type == "mednext_custom":
        net = MedNeXt(
            m.in_channels,
            int(o.base_channels),
            m.out_channels,
            exp_r=o.exp_r,
            kernel_size=int(o.kernel_size),
            do_res=bool(o.do_res),
            do_res_up_down=bool(o.do_res_up_down),
            block_counts=list(o.block_counts),
            checkpoint_style=o.checkpoint_style,
            norm_type=o.norm,
            dim=o.dim,
            grn=bool(o.grn),
        )
    else:
        net = create_mednext_v1(
            m.in_channels,
            m.out_channels,
            o.size,
            int(o.kernel_size),
            checkpoint_style=o.checkpoint_style,
            norm_type=o.norm,
        )
        if o.xy_levels:
            apply_xy_levels(net, int(o.xy_levels))
    if m.mednext_freeze_dummy_tensor:
        net.dummy_tensor.requires_grad_(False)
    apply_mednext_depthwise_impl(net, m.mednext_depthwise_impl, compiled=bool(m.compile))
    wrapper = _ModelWrapper(net)
    return apply_channels_last_3d(wrapper) or wrapper if m.channels_last_3d else wrapper


_NORM_MODULES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.GroupNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.LayerNorm,
    nn.LocalResponseNorm,
)


def _build_optimizer(cfg: _Node, model: nn.Module) -> torch.optim.Optimizer:
    opt = cfg.optimization.optimizer
    name, lr, wd = str(opt.name).lower(), float(opt.lr), float(opt.weight_decay)
    groups: list[dict[str, Any]] = []
    memo: set[nn.Parameter] = set()
    for module in model.modules():
        p_wd = 0.0 if isinstance(module, _NORM_MODULES) else wd
        for p in module.parameters(recurse=False):
            if p.requires_grad and p not in memo:
                memo.add(p)
                groups.append({"params": [p], "lr": lr, "weight_decay": p_wd})
    if opt.merge_param_groups:
        merged: dict[tuple[float, float], dict[str, Any]] = {}
        for g in groups:
            key = (g["lr"], g["weight_decay"])
            merged.setdefault(key, {"params": [], "lr": key[0], "weight_decay": key[1]})[
                "params"
            ].extend(g["params"])
        groups = list(merged.values())
    if name in ("adamw", "adam"):
        kw: dict[str, Any] = {
            "lr": lr,
            "weight_decay": wd,
            "betas": tuple(map(float, opt.betas)),
            "eps": float(opt.eps),
        }
        if opt.fused and memo and all(p.is_cuda and p.is_floating_point() for p in memo):
            kw["fused"] = True
        return (torch.optim.AdamW if name == "adamw" else torch.optim.Adam)(groups, **kw)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=float(opt.momentum), weight_decay=wd)
    raise ValueError(f"Unsupported optimizer {opt.name!r}")


class _WarmupCosineLR(torch.optim.lr_scheduler._LRScheduler):
    """Exact parity with connectomics.training.optimization.lr_scheduler.WarmupCosineLR."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_iters: int,
        warmup_factor: float,
        warmup_iters: int,
        eta_min: float,
    ):
        self.max_iters, self.warmup_factor = int(max_iters), float(warmup_factor)
        self.warmup_iters, self.eta_min = int(warmup_iters), float(eta_min)
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        cur = min(max(self.last_epoch, 0), self.max_iters) if self.max_iters > 0 else 0
        if cur < self.warmup_iters:
            alpha = cur / self.warmup_iters
            wf = self.warmup_factor * (1.0 - alpha) + alpha
        else:
            wf = 1.0
        cos = 0.5 * (1.0 + math.cos(math.pi * cur / self.max_iters)) if self.max_iters > 0 else 0.0
        return [self.eta_min + (lr * wf - self.eta_min) * cos for lr in self.base_lrs]


def _build_scheduler(cfg: _Node, optimizer: torch.optim.Optimizer):
    sched, total = cfg.optimization.scheduler, max(1, int(cfg.optimization.max_epochs))
    name, min_lr = str(sched.name).lower(), float(sched.min_lr)
    if name in ("constant", "constantlr"):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _e: 1.0)
    if name == "steplr":
        return torch.optim.lr_scheduler.StepLR(optimizer, int(sched.step_size), float(sched.gamma))
    if name == "cosineannealinglr":
        t_max = int(sched.t_max) if sched.t_max is not None else total
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=min_lr)
    if name in ("warmupcosine", "warmupcosinelr"):
        max_iter = int(sched.max_iter) if sched.max_iter is not None else total
        base_lr = float(optimizer.param_groups[0]["lr"])
        if sched.warmup_factor is not None:
            wf = float(sched.warmup_factor)
        else:
            start_lr = float(sched.warmup_start_lr)
            if start_lr > base_lr:
                raise ValueError(f"warmup_start_lr ({start_lr:g}) exceeds lr ({base_lr:g})")
            wf = start_lr / base_lr if base_lr > 0.0 else 1.0
        return _WarmupCosineLR(optimizer, max_iter, wf, int(sched.warmup_epochs), min_lr)
    raise ValueError(f"Unsupported scheduler {sched.name!r}")


class _EMA:
    def __init__(
        self, model: nn.Module, decay: float, warmup_steps: int, copy_buffers: bool, device
    ):
        self.decay, self.warmup_steps = float(decay), int(warmup_steps)
        self.copy_buffers, self.device, self.updates = bool(copy_buffers), device, 0
        self.state = {k: v.detach().clone().to(device) for k, v in model.state_dict().items()}

    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = 0.0 if self.updates <= self.warmup_steps else self.decay
        targets, sources = [], []
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                cur, src = self.state[name], param.detach().to(self.device)
                if (
                    cur.dtype == src.dtype
                    and cur.is_floating_point()
                    and cur.dtype != torch.bfloat16
                ):
                    targets.append(cur)
                    sources.append(src)
                elif cur.is_floating_point():
                    cur.mul_(decay).add_(src, alpha=1.0 - decay)
                else:
                    cur.copy_(src)
            if targets:
                torch._foreach_mul_(targets, decay)
                torch._foreach_add_(targets, sources, alpha=1.0 - decay)
            if self.copy_buffers:
                for name, buf in model.named_buffers():
                    self.state[name].copy_(buf.detach().to(self.device))

    def state_dict(self) -> dict[str, Any]:
        return {
            "ema_state": {k: v.detach().cpu().clone() for k, v in self.state.items()},
            "updates": self.updates,
            "decay": self.decay,
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        ema = data.get("ema_state") or {}
        if set(self.state) - set(ema):
            raise RuntimeError("Checkpointed EMA state does not match model")
        with torch.no_grad():
            for k in self.state:
                self.state[k].copy_(ema[k].to(self.device))
        self.updates = int(data.get("updates", 0))


def _save_ckpt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _train_worker(
    rank: int, world_size: int, port: int, cfg: _Node, args: argparse.Namespace
) -> None:
    is_cuda = args.accelerator == "gpu"
    device = torch.device(f"cuda:{rank}" if is_cuda else "cpu")
    if is_cuda:
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    if world_size > 1:
        os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
        dist.init_process_group(
            backend="nccl" if is_cuda else "gloo", rank=rank, world_size=world_size
        )
    try:
        opt = cfg.optimization
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if is_cuda:
            torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.benchmark = bool(opt.benchmark)
            torch.backends.cudnn.deterministic = bool(opt.deterministic)

        raw_model = _build_model(cfg).to(device)
        if is_cuda and world_size > 1 and cfg.model.mednext.norm == "batch":
            raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
        pipeline = NativePipeline(cfg)
        cache_dev = torch.device("cpu") if args.host_cache else device
        patches = ResidentPatches(
            read(args.image, args.image_key),
            read(args.label, args.label_key),
            pipeline,
            cfg.model.in_channels,
            cache_dev,
        )
        gen = torch.Generator(device=cache_dev)

        loss_spec = cfg.model.loss.losses[0]
        loss_fn: nn.Module = PerChannelBCEWithLogitsLoss(**(loss_spec.get("kwargs") or {}))
        loss_scale = float(loss_spec.get("weight", 1.0))
        optimizer = _build_optimizer(cfg, raw_model)
        scheduler = _build_scheduler(cfg, optimizer)
        prec = str(opt.precision).lower() if is_cuda else "32-true"
        use_amp = prec in ("bf16", "bf16-mixed", "16", "16-mixed", "fp16")
        amp_dtype = torch.bfloat16 if "bf16" in prec else torch.float16
        scaler = torch.amp.GradScaler(
            "cuda" if is_cuda else "cpu", enabled=use_amp and amp_dtype == torch.float16
        )

        start_epoch, start_batch_idx, global_step = 0, 0, 0
        resumed_ema: dict[str, Any] | None = None
        if args.resume is not None:
            ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
            expected = ABISS_AFFINITY if cfg.model.out_channels == 3 else None
            if ckpt.get("pytc.affinity") != expected:
                raise ValueError("Resume requires a checkpoint with the same affinity layout")
            if (
                ckpt.get("format_version") != 2
                or not ckpt.get("optimizer")
                or not ckpt.get("scheduler")
            ):
                raise ValueError(
                    "Resume requires a complete standalone format_version=2 checkpoint"
                )
            raw_model.load_state_dict(
                {k[6:]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")},
                strict=True,
            )
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if scaler.is_enabled():
                if not ckpt.get("scaler"):
                    raise ValueError("FP16 resume requires saved GradScaler state")
                scaler.load_state_dict(ckpt["scaler"])
            resumed_ema = (ckpt.get("callbacks") or {}).get("EMAWeightsCallback")
            start_epoch = int(ckpt.get("epoch", 0))
            start_batch_idx = int(ckpt.get("next_batch_idx", 0))
            global_step = int(ckpt.get("global_step", 0))

        ec = opt.ema
        ema = (
            _EMA(
                raw_model,
                ec.decay,
                ec.warmup_steps,
                ec.copy_buffers,
                torch.device(ec.device) if ec.device else device,
            )
            if ec.enabled
            else None
        )
        if ema is not None and resumed_ema:
            ema.load_state_dict(resumed_ema)

        train_model: nn.Module = raw_model
        if cfg.model.compile:
            raw_model.compile(mode=cfg.model.compile_mode)
            loss_fn.compile()
        if world_size > 1:
            train_model = DDP(
                raw_model,
                device_ids=[rank] if is_cuda else None,
                find_unused_parameters=bool(
                    opt.ddp_find_unused_parameters or not cfg.model.mednext_freeze_dummy_tensor
                ),
                static_graph=bool(opt.ddp_static_graph),
            )

        bs, accum = int(cfg.data.dataloader.batch_size), int(opt.accumulate_grad_batches)
        batches = int(opt.n_steps_per_epoch) * accum
        raw_max_steps = opt.max_steps
        max_steps = (
            int(raw_max_steps) if (raw_max_steps is not None and int(raw_max_steps) >= 0) else None
        )
        clip_val = float(opt.gradient_clip_val or 0.0)
        clip_fn = (
            torch.nn.utils.clip_grad_value_
            if str(opt.gradient_clip_algorithm).lower() == "value"
            else torch.nn.utils.clip_grad_norm_
        )
        sched_interval = str(opt.scheduler.interval).lower()
        sched_freq = max(1, int(opt.scheduler.frequency or 1))
        ch_last = bool(cfg.model.channels_last_3d)

        train_model.train()
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(start_epoch, int(opt.max_epochs)):
            if max_steps is not None and global_step >= max_steps:
                break
            b0 = start_batch_idx if epoch == start_epoch else 0
            stopped_batch: int | None = None
            epoch_stepped = False
            for batch_idx in range(b0, batches):
                seed = args.seed + (epoch * batches + batch_idx) * world_size + rank
                raw = patches.draw(bs, gen.manual_seed(seed), device)
                sample = pipeline.apply_gpu_batch(raw, rng=np.random.default_rng(seed))
                image = to_channels_last_3d_if_5d(sample["image"], ch_last)
                sync_step = (batch_idx + 1) % accum == 0 or (batch_idx + 1) == batches
                with train_model.no_sync() if (world_size > 1 and not sync_step) else nullcontext():
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        loss = (
                            loss_fn(train_model(image), sample["label"], sample["label_mask"])
                            * loss_scale
                        )
                    scaled = loss / accum
                    (scaler.scale(scaled) if scaler.is_enabled() else scaled).backward()
                if sync_step:
                    if clip_val > 0.0:
                        if scaler.is_enabled():
                            scaler.unscale_(optimizer)
                        clip_fn(raw_model.parameters(), clip_val)
                    if scaler.is_enabled():
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        stepped = scaler.get_scale() >= scale_before
                    else:
                        optimizer.step()
                        stepped = True
                    optimizer.zero_grad(set_to_none=True)
                    if stepped:
                        epoch_stepped = True
                        global_step += 1
                        if ema is not None:
                            ema.update(raw_model)
                        if sched_interval == "step" and global_step % sched_freq == 0:
                            scheduler.step()
                    if max_steps is not None and global_step >= max_steps:
                        if batch_idx + 1 < batches:
                            stopped_batch = batch_idx + 1
                        break
            done_ep = stopped_batch is None
            if (
                done_ep
                and epoch_stepped
                and sched_interval == "epoch"
                and (epoch + 1) % sched_freq == 0
            ):
                scheduler.step()
            if rank == 0:
                payload: dict[str, Any] = {
                    "format_version": 2,
                    "epoch": epoch + 1 if done_ep else epoch,
                    "next_batch_idx": 0 if done_ep else stopped_batch,
                    "global_step": global_step,
                    "state_dict": {
                        f"model.{k}": v.detach().cpu() for k, v in raw_model.state_dict().items()
                    },
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    "callbacks": {"EMAWeightsCallback": ema.state_dict()} if ema else {},
                }
                if cfg.model.out_channels == 3:
                    payload["pytc.affinity"] = ABISS_AFFINITY
                _save_ckpt(args.output / "last.ckpt", payload)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("affinity.yaml"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--image-key", default="main")
    parser.add_argument("--label-key", default="main")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--host-cache", action="store_true", help="keep the volumes in CPU RAM")
    parser.add_argument("--eager", action="store_true", help="skip compilation for short runs")
    parser.add_argument("--accelerator", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cfg = load_recipe(args.config)
    if args.accelerator == "cpu" or args.eager:
        cfg.model.compile = False
        cfg.model.mednext_depthwise_impl = "native"
    opt = cfg.optimization
    if (
        args.accelerator == "gpu"
        and opt.optimizer.fused
        and opt.gradient_clip_val
        and opt.precision in ("16", "16-mixed", "fp16")
    ):
        parser.error("Use bf16 or disable fused Adam for FP16 gradient clipping")
    if args.devices > 1:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        mp.spawn(_train_worker, args=(args.devices, port, cfg, args), nprocs=args.devices)
    else:
        _train_worker(0, 1, 0, cfg, args)


if __name__ == "__main__":
    main()
