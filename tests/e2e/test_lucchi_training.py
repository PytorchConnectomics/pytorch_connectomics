#!/usr/bin/env python3
"""
Test dataset integration with Lucchi-style data.

Creates dummy data and validates that datasets and PyTorch Lightning
DataModules work correctly end-to-end.
"""

import os

import h5py
import numpy as np
import pytest

from connectomics.data.datasets import create_data_dicts_from_paths
from connectomics.data.io.transforms import LoadVolumed
from connectomics.training.lightning.data import ConnectomicsDataModule
from connectomics.utils.transforms import Compose


@pytest.fixture
def data_paths(tmp_path):
    """Provide synthetic Lucchi-style data paths for downstream tests."""
    return create_dummy_lucchi_data(str(tmp_path))


def create_dummy_lucchi_data(base_path):
    """Create dummy data that matches the Lucchi dataset structure."""
    os.makedirs(base_path, exist_ok=True)

    shape = (32, 64, 64)
    np.random.seed(42)

    img_data = np.random.normal(128, 30, shape).astype(np.uint8)

    for _i in range(5):
        center_z = np.random.randint(3, shape[0] - 3)
        center_y = np.random.randint(8, shape[1] - 8)
        center_x = np.random.randint(8, shape[2] - 8)
        zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
        ellipsoid = ((zz - center_z) / 2) ** 2 + ((yy - center_y) / 4) ** 2 + (
            (xx - center_x) / 4
        ) ** 2 < 1
        img_data[ellipsoid] = np.random.randint(180, 220)

    label_data = np.zeros(shape, dtype=np.uint8)
    for _i in range(4):
        center_z = np.random.randint(2, shape[0] - 2)
        center_y = np.random.randint(6, shape[1] - 6)
        center_x = np.random.randint(6, shape[2] - 6)
        zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
        mito = ((zz - center_z) / 1.5) ** 2 + ((yy - center_y) / 3) ** 2 + (
            (xx - center_x) / 3
        ) ** 2 < 1
        label_data[mito] = 1

    train_img_path = os.path.join(base_path, "train_image.h5")
    train_label_path = os.path.join(base_path, "train_label.h5")
    val_img_path = os.path.join(base_path, "val_image.h5")
    val_label_path = os.path.join(base_path, "val_label.h5")

    with h5py.File(train_img_path, "w") as f:
        f.create_dataset("main", data=img_data, compression="gzip")
    with h5py.File(train_label_path, "w") as f:
        f.create_dataset("main", data=label_data, compression="gzip")

    val_img_data = img_data + np.random.normal(0, 5, shape).astype(np.int8)
    val_img_data = np.clip(val_img_data, 0, 255).astype(np.uint8)

    with h5py.File(val_img_path, "w") as f:
        f.create_dataset("main", data=val_img_data, compression="gzip")
    with h5py.File(val_label_path, "w") as f:
        f.create_dataset("main", data=label_data, compression="gzip")

    return {
        "train_image_paths": [train_img_path],
        "train_label_paths": [train_label_path],
        "val_image_paths": [val_img_path],
        "val_label_paths": [val_label_path],
    }


def test_data_dicts_creation(data_paths):
    """Test data dictionary creation."""
    train_data_dicts = create_data_dicts_from_paths(
        image_paths=data_paths["train_image_paths"],
        label_paths=data_paths["train_label_paths"],
    )
    assert len(train_data_dicts) == 1
    assert "image" in train_data_dicts[0]
    assert "label" in train_data_dicts[0]


def test_connectomics_datamodule(data_paths):
    """Test ConnectomicsDataModule with datasets."""
    transforms = Compose(
        [
            LoadVolumed(keys=["image", "label"]),
        ]
    )

    train_data_dicts = create_data_dicts_from_paths(
        image_paths=data_paths["train_image_paths"],
        label_paths=data_paths["train_label_paths"],
    )
    val_data_dicts = create_data_dicts_from_paths(
        image_paths=data_paths["val_image_paths"],
        label_paths=data_paths["val_label_paths"],
    )

    datamodule = ConnectomicsDataModule(
        train_data_dicts=train_data_dicts,
        val_data_dicts=val_data_dicts,
        transforms={"train": transforms, "val": transforms},
        dataset_type="standard",
        batch_size=1,
        num_workers=0,
    )

    datamodule.setup(stage="fit")
    assert datamodule.train_dataset is not None
    assert datamodule.val_dataset is not None

    train_loader = datamodule.train_dataloader()
    sample = next(iter(train_loader))
    assert "image" in sample
    assert "label" in sample


def test_cached_datamodule(data_paths):
    """Test ConnectomicsDataModule with cached datasets."""
    transforms = Compose(
        [
            LoadVolumed(keys=["image", "label"]),
        ]
    )

    train_data_dicts = create_data_dicts_from_paths(
        image_paths=data_paths["train_image_paths"],
        label_paths=data_paths["train_label_paths"],
    )

    datamodule = ConnectomicsDataModule(
        train_data_dicts=train_data_dicts,
        transforms={"train": transforms},
        dataset_type="cached",
        cache_rate=1.0,
        batch_size=1,
        num_workers=0,
    )

    datamodule.setup(stage="fit")
    assert datamodule.train_dataset is not None

    train_loader = datamodule.train_dataloader()
    sample = next(iter(train_loader))
    assert "image" in sample


def test_transform_integration(data_paths):
    """Test transform pipeline integration."""
    transforms = Compose(
        [
            LoadVolumed(keys=["image", "label"]),
        ]
    )

    train_data_dicts = create_data_dicts_from_paths(
        image_paths=data_paths["train_image_paths"],
        label_paths=data_paths["train_label_paths"],
    )

    datamodule = ConnectomicsDataModule(
        train_data_dicts=train_data_dicts,
        transforms={"train": transforms},
        dataset_type="standard",
        batch_size=1,
        num_workers=0,
    )

    datamodule.setup(stage="fit")
    train_loader = datamodule.train_dataloader()
    sample = next(iter(train_loader))

    assert "image" in sample
    assert "label" in sample
    assert sample["image"].ndim >= 3
    assert sample["label"].ndim >= 3


def test_lucchi_synthetic_fit_infer_decode_evaluate(data_paths, tmp_path):
    """Run real 2-step trainer.fit() + infer -> decode -> evaluate on synthetic Lucchi H5 data."""
    import torch

    from connectomics.config.pipeline import from_dict
    from connectomics.decoding.stage import run_decoding_stage
    from connectomics.evaluation import EvaluationContext, run_evaluation_stage
    from connectomics.inference import InferenceManager, run_prediction_inference
    from connectomics.training.lightning import ConnectomicsModule, create_trainer
    from connectomics.utils.transforms import Lambdad, RandSpatialCropd, ToTensord

    cfg = from_dict(
        {
            "system": {"num_gpus": 0, "num_workers": 0, "seed": 42},
            "save_path": str(tmp_path),
            "data": {"dataloader": {"patch_size": [16, 16, 32], "batch_size": 1}},
            "model": {
                "arch": {"type": "mednext_custom"},
                "input_size": [16, 16, 32],
                "in_channels": 1,
                "out_channels": 1,
                "mednext": {"base_channels": 4, "block_counts": [1] * 9, "exp_r": 1},
                "loss": {
                    "losses": [
                        {
                            "function": "DiceLoss",
                            "weight": 1.0,
                            "pred_slice": "0:1",
                            "target_slice": "0:1",
                        }
                    ]
                },
            },
            "optimization": {
                "optimizer": {"name": "AdamW", "lr": 1e-3},
                "max_epochs": 2,
                "max_steps": 2,
                "precision": "32",
                "num_sanity_val_steps": 0,
                "log_every_n_steps": 1,
            },
            "monitor": {"checkpoint": {"save_top_k": 0, "save_last": False}},
            "inference": {
                "window": {"window_size": [16, 16, 32], "overlap": 0.0},
                "test_time_augmentation": {"enabled": False},
            },
            "decoding": {
                "enabled": True,
                "steps": [{"name": "select_channels", "kwargs": {"channels": [0]}}],
                "postprocessing": {
                    "enabled": True,
                    "binary": {"enabled": True},
                },
            },
            "evaluation": {"enabled": True, "metrics": ["dice"]},
        }
    )

    patch_transforms = Compose(
        [
            LoadVolumed(keys=["image", "label"]),
            Lambdad(keys=["image"], func=lambda x: x / 255.0),
            RandSpatialCropd(keys=["image", "label"], roi_size=(16, 16, 32), random_size=False),
            ToTensord(keys=["image", "label"], dtype=torch.float32),
        ]
    )
    train_dicts = create_data_dicts_from_paths(
        image_paths=data_paths["train_image_paths"] * 2,
        label_paths=data_paths["train_label_paths"] * 2,
    )
    val_dicts = create_data_dicts_from_paths(
        image_paths=data_paths["val_image_paths"],
        label_paths=data_paths["val_label_paths"],
    )
    datamodule = ConnectomicsDataModule(
        train_data_dicts=train_dicts,
        val_data_dicts=val_dicts,
        transforms={"train": patch_transforms, "val": patch_transforms},
        dataset_type="standard",
        batch_size=1,
        num_workers=0,
    )

    module = ConnectomicsModule(cfg)
    trainer = create_trainer(cfg, run_dir=tmp_path)
    trainer.fit(module, datamodule=datamodule)
    assert trainer.global_step == 2

    val_batch = next(iter(datamodule.val_dataloader()))
    pred_path = tmp_path / "lucchi_pred.h5"
    manager = InferenceManager(cfg=cfg, model=module.model.eval(), forward_fn=module.forward)
    with torch.no_grad():
        preds = run_prediction_inference(manager, val_batch["image"], output_path=pred_path)
    assert pred_path.exists()

    probs = torch.sigmoid(preds).detach().cpu().numpy()
    decode_result = run_decoding_stage(cfg, probs)
    assert decode_result.postprocessed.shape[-3:] == (16, 16, 32)

    captured: dict = {}
    eval_ctx = EvaluationContext(
        cfg=cfg,
        evaluation_cfg=cfg.evaluation,
        inference_cfg=cfg.inference,
        output_path=str(tmp_path),
        metrics_sink=captured.update,
    )
    eval_result = run_evaluation_stage(
        eval_ctx,
        decode_result.postprocessed,
        val_batch["label"],
        filenames=["lucchi_val_0"],
        batch_idx=0,
    )
    assert eval_result.computed is True
    dice = [v for k, v in captured.items() if "dice" in k.lower()]
    assert dice and all(np.isfinite(v) for v in dice), captured
