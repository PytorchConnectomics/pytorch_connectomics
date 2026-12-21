"""Run worker paths in fresh interpreters so cached optional imports cannot hide leaks."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

_EXCLUDED = set(
    "monai cv2 skimage scipy matplotlib nibabel mahotas kimimaro crackle fastmorph waterz".split()
)


def _install_absent_package_blocker(blocked_top_levels):
    distributions_to_hide = blocked_top_levels | {
        "opencv-python-headless",
        "scikit-image",
        "crackle-codec",
    }

    class Finder:
        def __init__(self, finder):
            self.finder = finder

        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] not in blocked_top_levels:
                return self.finder.find_spec(fullname, path, target)
            return None

        # Lightning and TorchMetrics also probe package metadata.
        def find_distributions(self, context):
            distributions = getattr(self.finder, "find_distributions", None)
            if distributions is not None:
                for dist in distributions(context):
                    if dist.name.lower() not in distributions_to_hide:
                        yield dist

        def __getattr__(self, name):
            return getattr(self.finder, name)

    sys.meta_path[:] = [Finder(finder) for finder in sys.meta_path]
    for name in blocked_top_levels:
        assert importlib.util.find_spec(name) is None
        try:
            __import__(name)
        except ModuleNotFoundError as exc:
            assert exc.name == name
        else:
            raise AssertionError(name)


def _config(gpu=False):
    from connectomics.config import Config

    cfg = Config()
    cfg.system.num_gpus = int(gpu)
    cfg.system.num_workers = 0
    cfg.system.accelerator = "cuda" if gpu else "cpu"
    cfg.model.arch.type = "rsunet"
    cfg.model.rsunet.width = [4, 8]
    cfg.model.in_channels = 1
    cfg.model.out_channels = 3
    cfg.model.input_size = [16, 16, 16]
    cfg.model.output_size = [16, 16, 16]
    cfg.data.dataloader.patch_size = [16, 16, 16]
    cfg.data.dataloader.batch_size = 1
    cfg.optimization.max_epochs = 1
    cfg.optimization.n_steps_per_epoch = 2 if gpu else 1
    cfg.optimization.val_steps_per_epoch = 1
    cfg.optimization.num_sanity_val_steps = 0
    cfg.optimization.log_every_n_steps = 1
    cfg.optimization.precision = "bf16-mixed" if gpu else "32-true"
    return cfg


def _volume(root, name, suffix):
    import h5py
    import numpy as np
    import tifffile
    import zarr

    path = root / f"{name}.{suffix}"
    volume = np.random.default_rng(0).integers(0, 255, (24, 24, 24), dtype=np.uint8)
    if name == "label":
        volume = (volume // 90).astype(np.uint16)
    if suffix == "zarr":
        zarr.save(str(path), volume)
    elif suffix == "tif":
        tifffile.imwrite(path, volume, photometric="minisblack")
    else:
        with h5py.File(path, "w") as f:
            f.create_dataset("main", data=volume)
    return str(path)


def _train(root, gpu=False):
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from connectomics.training.lightning import (
        ConnectomicsModule,
        create_datamodule,
        create_trainer,
    )
    from connectomics.training.lightning.visualizer import Visualizer

    palette = Visualizer()._label2rgb(torch.eye(3).reshape(1, 3, 1, 3))
    assert palette.shape == (1, 3, 1, 3) and palette.dtype == torch.float32
    assert palette.min() == 0 and palette.max() <= 1 and palette.unique(dim=-1).size(-1) == 3
    cases = [
        ("preloaded", ["PerChannelBCEWithLogitsLoss", "BCEWithLogitsLoss"]),
        ("zarr", ["WeightedBCEWithLogitsLoss"]),
        ("h5", ["ScnpLoss"]),
    ]
    if gpu:
        cases.append(("mednext_affinity", ["PerChannelBCEWithLogitsLoss"]))
    for loader, losses in cases:
        run = root / loader
        run.mkdir()
        cfg = _config(gpu)
        cfg.data.augmentation.backend = "native"
        cfg.data.label_transform.relabel_connected_components = loader != "zarr"
        cfg.model.compile = gpu
        preloaded = loader in {"preloaded", "mednext_affinity"}
        cfg.data.dataloader.use_preloaded_cache_train = preloaded
        cfg.data.dataloader.use_lazy_zarr = loader == "zarr"
        cfg.data.dataloader.use_lazy_h5 = loader == "h5"
        suffix = "zarr" if loader == "zarr" else "h5"
        cfg.data.train.image = _volume(run, "image", suffix)
        cfg.data.train.label = _volume(run, "label", suffix)
        cfg.data.val.image = cfg.data.train.image
        cfg.data.val.label = cfg.data.train.label
        if loader in {"zarr", "mednext_affinity"}:
            cfg.model.arch.type = "mednext_custom"
            cfg.data.dataloader.batch_size = 2
            cfg.model.mednext.base_channels = 4
            cfg.model.mednext.block_counts = [1] * 9
            cfg.model.mednext.kernel_size = 3
        if loader == "zarr":
            cfg.model.out_channels = 1
            cfg.data.label_transform.targets = [{"name": "binary"}]
        else:
            cfg.data.label_transform.targets = [
                {
                    "name": "affinity",
                    "kwargs": {"affinity_mode": "deepem", "offsets": ["1-0-0", "0-1-0", "0-0-1"]},
                }
            ]
        # The loaders count validation samples. Use a full batch even at the
        # smallest MedNeXt feature map (one spatial element per group).
        cfg.optimization.val_steps_per_epoch = cfg.data.dataloader.batch_size
        cfg.model.loss.losses = [{"function": loss, "weight": 1.0} for loss in losses]
        dm = create_datamodule(cfg, mode="train")
        model = ConnectomicsModule(cfg)
        trainer = create_trainer(cfg, run_dir=run, mode="train")
        trainer.fit(model, datamodule=dm)
        assert trainer.global_step == cfg.optimization.n_steps_per_epoch
        if gpu:
            assert trainer.strategy.root_device.type == "cuda" and model._model_compiled
        assert trainer.num_val_batches == [1] and "val_loss" in trainer.callback_metrics
        assert torch.isfinite(trainer.callback_metrics["val_loss"])
        events = list(run.rglob("events.out.tfevents.*"))
        assert events and EventAccumulator(str(events[0].parent)).Reload().Tags()["scalars"]
        assert list(run.rglob("*.ckpt"))
        print("native fit OK", loader, losses)


def _infer(root, gpu=False):
    import h5py
    import numpy as np
    import pytorch_lightning as pl
    import torch

    from connectomics.config import save_config
    from connectomics.config.schema.stages import TestConfig as StageConfig
    from connectomics.runtime.cli import main
    from connectomics.training.lightning import ConnectomicsModule

    for loader in ("eager", "zarr", "h5", "tif"):
        run = root / loader
        run.mkdir()
        cfg = _config(gpu)
        cfg.data.test.image = _volume(run, "test", "h5" if loader == "eager" else loader)
        cfg.data.dataloader.use_lazy_h5 = loader in {"h5", "tif"}
        cfg.data.dataloader.use_lazy_zarr = loader == "zarr"
        cfg.inference.window.enabled = True
        cfg.inference.window.window_size = [16, 16, 16]
        cfg.inference.window.overlap = 0.25
        cfg.inference.test_time_augmentation.enabled = True
        cfg.inference.test_time_augmentation.flip_axes = [1, 2]
        cfg.inference.save_results = True
        cfg.inference.save_dtype = "float32"
        cfg.inference.save_path = str(run / "out")
        cfg.save_path = str(run / "out")
        model = ConnectomicsModule(cfg, skip_loss=True)
        checkpoint = run / "checkpoints/model.ckpt"
        checkpoint.parent.mkdir()

        state = model.state_dict()
        state["loss_weighter.log_vars"] = torch.zeros(2)
        torch.save(
            {"state_dict": state, "pytorch-lightning_version": pl.__version__},
            checkpoint,
        )
        config = run / "infer.yaml"

        cfg.test = StageConfig(
            model=cfg.model, system=cfg.system, data=cfg.data, inference=cfg.inference
        )
        save_config(cfg, str(config))
        main(["--config", str(config), "--mode", "test", "--checkpoint", str(checkpoint)])
        predictions = list(run.rglob("raw_x3.h5"))
        assert len(predictions) == 1, list(run.rglob("*"))
        with h5py.File(predictions[0], "r") as f:
            pred = f["main"][:]
        assert (
            pred.shape == (3, 24, 24, 24) and pred.dtype == np.float32 and np.isfinite(pred).all()
        )
        print("TTA OK", loader, predictions[0])


def _run(case, *args):
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case, *args],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )


def test_slim_metrics():
    _run("metrics")


def test_native_training():
    _run("train")


def test_tta_inference():
    _run("infer")


def _selection_errors(root):
    from connectomics import decoding
    from connectomics.data.augmentation import build_test_transforms, build_train_transforms
    from connectomics.data.processing import create_label_transform_pipeline
    from connectomics.models.architectures import get_available_architectures
    from connectomics.models.build import build_model
    from connectomics.models.losses import create_loss
    from connectomics.training.lightning import create_datamodule

    def requires(call, feature, package):
        try:
            call()
        except ImportError as exc:
            assert feature in str(exc) and "pip install" in str(exc) and package in str(exc), str(
                exc
            )
        else:
            raise AssertionError(feature)

    cfg = _config()
    assert not get_available_architectures()["monai"]
    cfg.model.arch.type = "monai_unet"
    requires(lambda: build_model(cfg), "MONAI", "monai")
    for loss in (
        "DiceLoss",
        "DiceCELoss",
        "FocalLoss",
        "TverskyLoss",
        "DiceFocalLoss",
        "GeneralizedDiceLoss",
    ):
        requires(lambda loss=loss: create_loss(loss), loss, "monai")
    requires(lambda: create_datamodule(cfg), "augmentation.backend", "monai")
    for mode in ("train", "val", "test", "tune"):
        cfg = _config()
        split = (
            cfg.data.test
            if mode == "test"
            else cfg.data.val
            if mode in ("val", "tune")
            else cfg.data.train
        )
        split.dataset_type = "filename"
        requires(
            lambda mode=mode, cfg=cfg: create_datamodule(cfg, mode=mode), "dataset_type", "monai"
        )
        if mode == "train":
            requires(lambda cfg=cfg: build_train_transforms(cfg), "dataset_type", "monai")
        else:
            requires(
                lambda mode=mode, cfg=cfg: build_test_transforms(cfg, mode=mode),
                "dataset_type",
                "monai",
            )
    cfg = _config()
    cfg.data.nnunet_preprocessing.enabled = True
    requires(lambda: build_test_transforms(cfg), "nnunet_preprocessing", "scipy")
    requires(
        lambda: create_label_transform_pipeline(targets=["instance_edt"]), "instance_edt", "scipy"
    )
    assert callable(decoding.get_decoder("select_channels"))
    requires(
        lambda: decoding.get_decoder("decode_distance_watershed"),
        "decode_distance_watershed",
        "mahotas",
    )
    for feature in ("decode_distance_watershed", "apply_binary_postprocessing"):
        requires(lambda feature=feature: getattr(decoding, feature), feature, "mahotas")


def _parity_samples():
    import numpy as np
    import torch

    from connectomics.data.augmentation.spatial import ResizeByFactord
    from connectomics.utils import monai_compat as m

    x = np.arange(7 * 8 * 9, dtype=np.float32).reshape(1, 7, 8, 9)
    small = x[:, :3, :4, :5]
    keys = ("image", "label")
    samples = {}
    for name, transform, value in [
        ("scale", ResizeByFactord(["image"], [1, 2, 2], mode="nearest"), small),
        ("pad", m.SpatialPadd("image", (6, 7, 8)), small),
        ("border", m.BorderPadd("image", (1, 2, 1), mode="reflect"), small),
        ("crop", m.CenterSpatialCropd("image", (4, 5, 6)), x),
        ("tensor", m.ToTensord("image", dtype=torch.float64), x[..., ::-1]),
        ("lambda", m.Lambdad("image", lambda data: data + 2), x),
        ("resize", m.Resized("image", (4, 6, 8), mode="nearest"), x),
    ]:
        samples[name] = np.asarray(transform({"image": value})["image"])
    np.testing.assert_array_equal(samples["crop"], x[:, 1:5, 2:7, 1:7])
    np.testing.assert_array_equal(samples["pad"][:, 1:4, 1:5, 1:6], small)
    assert samples["tensor"].dtype == np.float64
    for dataset in (m.Dataset, m.CacheDataset):
        steps = m.Compose(
            [
                m.CopyItemsd("image", names="label"),
                m.RandSpatialCropd(keys, (4, 5, 6)),
                m.ToTensord(keys),
            ]
        )
        data = dataset([{"image": x}], transform=steps)
        m.set_rnd(data, seed=42)
        for i in range(2):
            item = data[0]
            torch.testing.assert_close(item["image"], item["label"])
            samples[f"{dataset.__name__}{i}"] = np.asarray(item["image"])
        assert not np.array_equal(samples[f"{dataset.__name__}0"], samples[f"{dataset.__name__}1"])
    return samples


def _broken_install(case):
    assert "monai" not in sys.modules
    top = case == "discovery"
    target_name = "monai" if top else "monai.transforms"
    error = RuntimeError if top else ImportError
    message = "synthetic discovery failure" if top else "synthetic broken monai.transforms"

    # MONAI preloads transforms in __init__ and rewrites any ImportError there.
    # Let the real package initialize, then fail the compatibility module's own
    # direct submodule import, preserving the injected exception verbatim.
    class PackageLoader:
        def __init__(self, loader):
            self.loader = loader

        def create_module(self, spec):
            return self.loader.create_module(spec)

        def exec_module(self, module):
            self.loader.exec_module(module)
            sys.modules.pop("monai.transforms", None)
            hook.initialized = True

    class BrokenFinder:
        initialized = top
        fired = False

        def find_spec(self, fullname, path=None, target=None):
            if fullname == "monai" and not top:
                from importlib.machinery import PathFinder

                spec = PathFinder.find_spec(fullname, path, target)
                assert spec and spec.loader
                spec.loader = PackageLoader(spec.loader)
                return spec
            if self.initialized and fullname == target_name:
                self.fired = True
                raise error(message)

    hook = BrokenFinder()
    sys.meta_path.insert(0, hook)
    if not top:
        assert importlib.util.find_spec("monai") is not None
    try:
        importlib.import_module("connectomics.utils.monai_compat")
    except error as exc:
        assert hook.fired and str(exc) == message
    else:
        raise AssertionError(target_name)


def test_discovery_and_submodule_errors():
    for case in ("discovery", "submodule"):
        _run(case)


def test_selection_errors():
    _run("selection")


def test_monai_parity(tmp_path):
    import monai
    import numpy as np

    from connectomics.utils import monai_compat

    assert monai_compat.HAS_MONAI and monai_compat.Compose is monai.transforms.Compose
    result = tmp_path / "fallback.npz"
    _run("parity", str(result))
    with np.load(result) as fallback:
        for key, expected in _parity_samples().items():
            np.testing.assert_array_equal(fallback[key], expected, err_msg=key)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    case = sys.argv[1]
    if case in {"discovery", "submodule"}:
        _broken_install(case)
    else:
        blocked = _EXCLUDED | ({"tensorboard"} if case == "infer" else set())
        if case == "metrics":
            blocked.add("pytc_bench")
        _install_absent_package_blocker(blocked)
        if case == "metrics":
            import numpy as np

            import connectomics.metrics.metrics_seg  # noqa: F401
            import connectomics.training.lightning  # noqa: F401
            from connectomics.metrics.segmentation_numpy import (
                adapted_rand_and_voi,
                adapted_rand_oracle,
            )

            seg = np.array([[[1, 1], [2, 2]]])
            np.testing.assert_allclose(adapted_rand_and_voi(seg, seg), (0, 1, 1, 0, 0))
            assert adapted_rand_oracle(seg, seg)[1] == 0
        elif case == "parity":
            import numpy as np

            np.savez(sys.argv[2], **_parity_samples())
        else:
            with TemporaryDirectory() as directory:
                {"train": _train, "infer": _infer, "selection": _selection_errors}[case](
                    Path(directory)
                )
        assert not {name.split(".")[0] for name in sys.modules} & blocked
