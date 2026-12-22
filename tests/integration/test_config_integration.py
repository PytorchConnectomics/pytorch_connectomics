#!/usr/bin/env python3
"""Simple integration test for config system."""

import pytest

from connectomics.config import Config, load_config
from connectomics.config.pipeline import from_dict
from connectomics.training.lightning import ConnectomicsModule, create_datamodule, create_trainer
from connectomics.training.lightning.data_factory import create_datamodule as create_datamodule_impl


def test_config_creation():
    """Test basic config creation."""
    cfg = Config()
    assert cfg is not None
    assert hasattr(cfg, "system")
    assert hasattr(cfg, "model")


def test_config_from_dict():
    """Test creating config from dict."""
    cfg = from_dict({"system": {"num_gpus": 0}, "model": {"arch": {"type": "mednext"}}})
    assert cfg.system.num_gpus == 0
    assert cfg.model.arch.type == "mednext"


def test_config_from_yaml(tmp_path):
    """Test loading config from a YAML file."""
    config_path = tmp_path / "sample.yaml"
    config_path.write_text("""
experiment_name: sample
model:
  arch:
    type: mednext
  in_channels: 1
  out_channels: 1
system:
  num_gpus: 0
""")

    cfg = load_config(config_path)
    assert cfg is not None
    assert cfg.model.arch.type == "mednext"
    assert cfg.system.num_gpus == 0


def test_lightning_module_creation():
    """Test creating Lightning module."""
    cfg = from_dict(
        {
            "system": {"num_gpus": 0},
            "model": {
                "arch": {"type": "mednext_custom"},
                "in_channels": 1,
                "out_channels": 2,
                "mednext": {"base_channels": 4, "block_counts": [1] * 9, "exp_r": 1},
                "loss": {
                    "losses": [
                        {
                            "function": "DiceLoss",
                            "weight": 1.0,
                            "pred_slice": "0:2",
                            "target_slice": "0:2",
                        }
                    ],
                },
            },
            "optimization": {"optimizer": {"name": "AdamW", "lr": 1e-4}, "max_epochs": 1},
        }
    )

    module = ConnectomicsModule(cfg)
    assert module is not None


def test_trainer_creation(tmp_path):
    """Test creating trainer."""
    cfg = from_dict({"system": {"num_gpus": 0}, "optimization": {"max_epochs": 1}})

    trainer = create_trainer(cfg, run_dir=tmp_path)
    assert trainer is not None
    assert trainer.max_epochs == 1


def test_datamodule_factory_export_consistency():
    """Test that lit package exposes the extracted data factory entrypoint."""
    assert create_datamodule is create_datamodule_impl


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
