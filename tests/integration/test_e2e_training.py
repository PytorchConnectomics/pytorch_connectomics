#!/usr/bin/env python3
"""
End-to-end integration tests for training workflows.

Tests cover:
- Complete training loop (fit + validate)
- Model forward/backward passes
- Checkpoint save/load/resume
- Mixed precision training
- Multi-task learning
- Deep supervision
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from connectomics.config.pipeline import from_dict
from connectomics.training.lightning import (
    ConnectomicsModule,
    create_trainer,
)

# ==================== Fixtures ====================


@pytest.fixture
def temp_dir():
    """Create temporary directory for test outputs."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    # Cleanup
    if temp_path.exists():
        shutil.rmtree(temp_path)


@pytest.fixture
def minimal_config():
    """Create minimal config for fast testing."""
    return from_dict(
        {
            "system": {
                "num_gpus": 0,  # CPU-only for testing
                "num_workers": 0,
                "seed": 42,
            },
            "data": {
                "dataloader": {
                    "batch_size": 1,
                },
            },
            "model": {
                "arch": {"type": "monai_basic_unet3d"},
                "input_size": [16, 16, 16],
                "in_channels": 1,
                "out_channels": 1,
                "monai": {
                    "filters": [8, 16],  # Very small for fast testing
                    "norm": "group",
                    "num_groups": 1,
                },
                "loss": {
                    "losses": [
                        {
                            "function": "DiceLoss",
                            "weight": 1.0,
                            "pred_slice": "0:1",
                            "target_slice": "0:1",
                        }
                    ],
                },
            },
            "optimization": {
                "optimizer": {
                    "name": "AdamW",
                    "lr": 1e-3,
                    "weight_decay": 1e-4,
                },
                "max_epochs": 2,  # Just 2 epochs for testing
                "precision": "32",  # FP32 for CPU
                "gradient_clip_val": 1.0,
                "log_every_n_steps": 1,
            },
            "monitor": {
                "checkpoint": {
                    "monitor": "train_loss_total_epoch",
                    "mode": "min",
                    "save_top_k": 1,
                    "save_last": True,
                }
            },
        }
    )


@pytest.fixture
def synthetic_data(temp_dir):
    """Create synthetic dataset for testing."""
    # Create tiny volumes (8x8x8) for fast testing
    vol_shape = (8, 8, 8)

    # Create image volume (Gaussian noise)
    image = np.random.randn(*vol_shape).astype(np.float32)

    # Create label volume (binary segmentation)
    label = np.random.randint(0, 2, size=vol_shape, dtype=np.uint8)

    # Save as numpy arrays
    image_path = temp_dir / "test_image.npy"
    label_path = temp_dir / "test_label.npy"

    np.save(image_path, image)
    np.save(label_path, label)

    return {
        "image": str(image_path),
        "label": str(label_path),
        "shape": vol_shape,
    }


# ==================== Basic Training Tests ====================


class TestBasicTraining:
    """Test basic training functionality."""

    def test_model_creation(self, minimal_config):
        """Test that model can be created from config."""
        module = ConnectomicsModule(minimal_config)
        assert module is not None
        assert hasattr(module, "model")
        assert hasattr(module, "loss_functions")

    def test_forward_pass(self, minimal_config):
        """Test model forward pass."""
        module = ConnectomicsModule(minimal_config)

        # Create dummy input
        batch = torch.randn(1, 1, 16, 16, 16)

        # Forward pass
        output = module.model(batch)

        # Check output shape
        assert output.shape[0] == 1  # Batch size
        assert output.shape[1] == 1  # Out channels
        assert output.shape[2:] == (16, 16, 16)  # Spatial dims

    def test_training_step(self, minimal_config):
        """Test single training step."""
        module = ConnectomicsModule(minimal_config)

        # Create dummy batch
        batch = {
            "image": torch.randn(1, 1, 16, 16, 16),
            "label": torch.randint(0, 2, (1, 1, 16, 16, 16)).float(),
        }

        # Training step
        loss = module.training_step(batch, batch_idx=0)

        # Check loss is valid
        assert isinstance(loss, torch.Tensor)
        assert torch.isfinite(loss)

    def test_validation_step(self, minimal_config):
        """Test single validation step."""
        module = ConnectomicsModule(minimal_config)

        # Create dummy batch
        batch = {
            "image": torch.randn(1, 1, 16, 16, 16),
            "label": torch.randint(0, 2, (1, 1, 16, 16, 16)).float(),
        }

        # Validation step
        loss = module.validation_step(batch, batch_idx=0)

        # Check loss is valid
        assert isinstance(loss, torch.Tensor)
        assert torch.isfinite(loss)


class TestE2ETraining:
    """End-to-end training tests."""

    def test_full_training_loop(self, minimal_config, temp_dir):
        """Test real 2-step synthetic trainer.fit() + infer -> decode -> evaluate pipeline."""
        from torch.utils.data import DataLoader, Dataset

        from connectomics.decoding.stage import run_decoding_stage
        from connectomics.evaluation import EvaluationContext, run_evaluation_stage
        from connectomics.inference import InferenceManager, run_prediction_inference

        class _SyntheticPatchDataset(Dataset):
            def __init__(self, count: int, seed: int):
                rng = np.random.default_rng(seed)
                self.images = [
                    torch.from_numpy(rng.standard_normal((1, 16, 16, 16)).astype(np.float32))
                    for _ in range(count)
                ]
                self.labels = [
                    torch.from_numpy((img.numpy() > 0.0).astype(np.float32)) for img in self.images
                ]

            def __len__(self) -> int:
                return len(self.images)

            def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
                return {"image": self.images[idx], "label": self.labels[idx]}

        cfg = minimal_config
        cfg.data.dataloader.patch_size = [16, 16, 16]
        cfg.data.dataloader.batch_size = 1
        cfg.system.num_workers = 0
        cfg.optimization.max_epochs = 1
        cfg.optimization.max_steps = 2
        cfg.optimization.num_sanity_val_steps = 0
        cfg.monitor.checkpoint.save_top_k = 0
        cfg.monitor.checkpoint.save_last = False
        cfg.save_path = str(temp_dir)
        cfg.inference.window.window_size = [16, 16, 16]
        cfg.inference.window.overlap = 0.0
        cfg.inference.test_time_augmentation.enabled = False
        cfg.decoding.enabled = True
        cfg.decoding.steps = [{"name": "select_channels", "kwargs": {"channels": [0]}}]
        cfg.decoding.postprocessing.enabled = True
        cfg.decoding.postprocessing.binary = {"enabled": True}
        cfg.evaluation.enabled = True
        cfg.evaluation.metrics = ["dice"]

        train_loader = DataLoader(_SyntheticPatchDataset(count=2, seed=11), batch_size=1)
        val_loader = DataLoader(_SyntheticPatchDataset(count=1, seed=19), batch_size=1)

        module = ConnectomicsModule(cfg)
        initial_weights = [p.detach().clone() for p in module.parameters() if p.requires_grad]

        trainer = create_trainer(cfg, run_dir=temp_dir)
        trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)

        assert trainer.global_step == 2
        assert any(
            not torch.equal(before, after.detach())
            for before, after in zip(
                initial_weights, [p for p in module.parameters() if p.requires_grad]
            )
        ), "Expected optimizer steps to update model weights during trainer.fit()"

        # Canonical infer -> decode -> evaluate stages on synthetic test volume
        sample = next(iter(val_loader))
        pred_path = temp_dir / "e2e_pred.h5"
        manager = InferenceManager(cfg=cfg, model=module.model.eval(), forward_fn=module.forward)
        with torch.no_grad():
            preds = run_prediction_inference(
                manager,
                sample["image"],
                output_path=pred_path,
            )
        assert pred_path.exists()
        assert tuple(preds.shape) == (1, 1, 16, 16, 16)

        probs = torch.sigmoid(preds).detach().cpu().numpy()
        decode_result = run_decoding_stage(cfg, probs)
        assert decode_result.postprocessed.shape[-3:] == (16, 16, 16)

        captured: dict = {}
        eval_ctx = EvaluationContext(
            cfg=cfg,
            evaluation_cfg=cfg.evaluation,
            inference_cfg=cfg.inference,
            output_path=str(temp_dir),
            metrics_sink=captured.update,
        )
        eval_result = run_evaluation_stage(
            eval_ctx,
            decode_result.postprocessed,
            sample["label"],
            filenames=["synthetic_vol_0"],
            batch_idx=0,
        )
        assert eval_result.computed is True
        dice = [v for k, v in captured.items() if "dice" in k.lower()]
        assert dice and all(np.isfinite(v) for v in dice), captured

    def test_optimizer_configuration(self, minimal_config, temp_dir):
        """Test optimizer is configured correctly."""
        module = ConnectomicsModule(minimal_config)

        # Configure optimizers
        opt_config = module.configure_optimizers()

        # Check optimizer exists
        assert "optimizer" in opt_config
        optimizer = opt_config["optimizer"]

        # Verify optimizer type
        assert isinstance(optimizer, torch.optim.AdamW)

        # Check learning rate
        assert optimizer.param_groups[0]["lr"] == 1e-3
        assert optimizer.param_groups[0]["weight_decay"] == 1e-4


# ==================== Checkpoint Tests ====================


class TestCheckpointing:
    """Test checkpoint save/load/resume."""

    def test_checkpoint_save(self, minimal_config, temp_dir):
        """Test checkpoint saving."""
        module = ConnectomicsModule(minimal_config)

        # Create checkpoint path
        ckpt_path = temp_dir / "test_checkpoint.ckpt"

        # Save checkpoint
        trainer = create_trainer(minimal_config, run_dir=temp_dir)
        trainer.strategy.connect(module)
        trainer.save_checkpoint(ckpt_path)

        # Verify file exists
        assert ckpt_path.exists()
        assert ckpt_path.stat().st_size > 0

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        hparams = checkpoint.get("hyper_parameters", {})
        assert "cfg" not in hparams
        assert "model" not in hparams

        metadata = checkpoint["pytc_metadata"]
        assert metadata["format_version"] == 1
        assert metadata["config_embedded"] is False
        assert metadata["model_arch"] == minimal_config.model.arch.type
        assert isinstance(metadata["config_hash"], str)

    def test_checkpoint_load(self, minimal_config, temp_dir):
        """Test checkpoint loading."""
        # Create and save module
        module1 = ConnectomicsModule(minimal_config)
        ckpt_path = temp_dir / "test_checkpoint.ckpt"

        trainer = create_trainer(minimal_config, run_dir=temp_dir)
        trainer.strategy.connect(module1)
        trainer.save_checkpoint(ckpt_path)

        # Load into new module
        module2 = ConnectomicsModule.load_from_checkpoint(
            str(ckpt_path),
            cfg=minimal_config,
        )

        # Verify loaded module
        assert module2 is not None
        assert hasattr(module2, "model")

    def test_state_dict_consistency(self, minimal_config):
        """Test that state dict can be saved and restored."""
        module = ConnectomicsModule(minimal_config)

        # Get state dict
        state_dict = module.state_dict()

        # Create new module
        module2 = ConnectomicsModule(minimal_config)

        # Load state dict
        module2.load_state_dict(state_dict)

        # Verify parameters match
        for (name1, param1), (name2, param2) in zip(
            module.named_parameters(), module2.named_parameters()
        ):
            assert name1 == name2
            assert torch.allclose(param1, param2)


# ==================== Multi-Task Tests ====================


class TestMultiTask:
    """Test multi-task learning."""

    def test_multi_task_loss_terms(self):
        """Test multi-task explicit loss terms configuration."""
        cfg = from_dict(
            {
                "system": {"num_gpus": 0},
                "model": {
                    "arch": {"type": "monai_basic_unet3d"},
                    "in_channels": 1,
                    "out_channels": 3,  # Multi-task: binary, boundary, EDT
                    "monai": {"filters": [8, 16], "norm": "group", "num_groups": 1},
                    "loss": {
                        "losses": [
                            {
                                "function": "DiceLoss",
                                "weight": 1.0,
                                "pred_slice": "0:1",
                                "target_slice": "0:1",
                            },
                            {
                                "function": "BCEWithLogitsLoss",
                                "weight": 0.5,
                                "coefficient": 0.5,
                                "pred_slice": "0:1",
                                "target_slice": "0:1",
                            },
                            {
                                "function": "BCEWithLogitsLoss",
                                "weight": 0.5,
                                "pred_slice": "1:2",
                                "target_slice": "1:2",
                            },
                            {
                                "function": "MSELoss",
                                "weight": 1.0,
                                "pred_slice": "2:3",
                                "target_slice": "2:3",
                            },
                        ],
                    },
                },
                "optimization": {
                    "optimizer": {"name": "Adam", "lr": 1e-3},
                    "max_epochs": 1,
                },
            }
        )

        module = ConnectomicsModule(cfg)
        assert module is not None
        term_names = {term.name for term in module.loss_orchestrator.loss_term_specs}
        assert term_names in (
            {"loss_0", "loss_1", "loss_2", "loss_3"},
            {"term_0", "term_1", "term_2", "term_3"},
        )

    def test_multi_task_forward(self):
        """Test multi-task forward pass."""
        cfg = from_dict(
            {
                "system": {"num_gpus": 0},
                "model": {
                    "arch": {"type": "monai_basic_unet3d"},
                    "in_channels": 1,
                    "out_channels": 3,
                    "monai": {"filters": [8, 16], "norm": "group", "num_groups": 1},
                    "loss": {
                        "losses": [
                            {
                                "function": "DiceLoss",
                                "weight": 1.0,
                                "pred_slice": "0:1",
                                "target_slice": "0:1",
                            },
                            {
                                "function": "BCEWithLogitsLoss",
                                "weight": 0.5,
                                "pred_slice": "0:1",
                                "target_slice": "0:1",
                            },
                            {
                                "function": "BCEWithLogitsLoss",
                                "weight": 0.5,
                                "pred_slice": "1:2",
                                "target_slice": "1:2",
                            },
                            {
                                "function": "MSELoss",
                                "weight": 1.0,
                                "pred_slice": "2:3",
                                "target_slice": "2:3",
                            },
                        ],
                    },
                },
                "optimization": {
                    "optimizer": {"name": "Adam", "lr": 1e-3},
                    "max_epochs": 1,
                },
            }
        )

        module = ConnectomicsModule(cfg)

        # Forward pass
        batch = torch.randn(1, 1, 16, 16, 16)
        output = module.model(batch)

        # Check output has 3 channels
        assert output.shape[1] == 3


# ==================== Integration Tests ====================


class TestIntegration:
    """Integration tests for complete workflows."""

    def test_config_to_module_pipeline(self, minimal_config):
        """Test complete pipeline from config to trained module."""
        # Step 1: Create module from config
        module = ConnectomicsModule(minimal_config)
        assert module is not None

        # Step 2: Configure optimizers
        opt_config = module.configure_optimizers()
        assert "optimizer" in opt_config

        # Step 3: Simulate training step
        batch = {
            "image": torch.randn(1, 1, 16, 16, 16),
            "label": torch.randint(0, 2, (1, 1, 16, 16, 16)).float(),
        }

        loss = module.training_step(batch, batch_idx=0)
        assert isinstance(loss, torch.Tensor)

        # Step 4: Simulate backward pass
        loss.backward()

        # Verify gradients exist
        for param in module.parameters():
            if param.requires_grad:
                assert param.grad is not None

    def test_trainer_creation_pipeline(self, minimal_config, temp_dir):
        """Test trainer creation pipeline."""
        # Create trainer with various configurations
        trainer = create_trainer(minimal_config, run_dir=temp_dir)

        # Verify trainer properties
        assert trainer.max_epochs == 2
        assert str(trainer.precision).startswith("32")
        assert trainer.gradient_clip_val == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
