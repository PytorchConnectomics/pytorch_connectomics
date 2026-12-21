import torch

from connectomics.config import Config
from connectomics.training.lightning.callbacks.visualization import (
    VisualizationCallback,
    _apply_affinity_visualization_crop_if_needed,
)


def test_affinity_visualization_crop_matches_full_affinity_training_crop():
    cfg = Config()
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["0-0-1", "0-1-0", "1-0-0", "2-0-0", "3-0-0", "4-0-0"],
                "affinity_mode": "deepem",
            },
        }
    ]

    image = torch.zeros((1, 1, 16, 32, 32), dtype=torch.float32)
    label = torch.zeros((1, 6, 16, 32, 32), dtype=torch.float32)
    pred = torch.zeros((1, 6, 16, 32, 32), dtype=torch.float32)
    mask = torch.ones((1, 1, 16, 32, 32), dtype=torch.float32)

    image_c, label_c, pred_c, mask_c = _apply_affinity_visualization_crop_if_needed(
        cfg,
        image=image,
        label=label,
        pred=pred,
        mask=mask,
    )

    assert tuple(image_c.shape) == (1, 1, 12, 31, 31)
    assert tuple(label_c.shape) == (1, 6, 12, 31, 31)
    assert tuple(pred_c.shape) == (1, 6, 12, 31, 31)
    assert mask_c is not None
    assert tuple(mask_c.shape) == (1, 1, 12, 31, 31)


def test_affinity_visualization_crop_skips_mixed_task_tensors():
    cfg = Config()
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": [
                    "0-0-1",
                    "0-1-0",
                    "1-0-0",
                    "0-0-5",
                    "0-5-0",
                    "5-0-0",
                    "0-0-17",
                    "0-17-0",
                    "17-0-0",
                ],
                "affinity_mode": "deepem",
            },
        },
        {
            "name": "skeleton_aware_edt",
            "kwargs": {
                "alpha": 0.8,
                "bg_value": -1.0,
                "relabel": True,
            },
        },
    ]

    image = torch.zeros((1, 1, 16, 32, 32), dtype=torch.float32)
    label = torch.ones((1, 10, 16, 32, 32), dtype=torch.float32)
    pred = torch.ones((1, 10, 16, 32, 32), dtype=torch.float32)

    image_c, label_c, pred_c, mask_c = _apply_affinity_visualization_crop_if_needed(
        cfg,
        image=image,
        label=label,
        pred=pred,
        mask=None,
    )

    assert image_c is image
    assert tuple(label_c.shape) == tuple(label.shape)
    assert tuple(pred_c.shape) == tuple(pred.shape)
    assert torch.equal(label_c[:, 9:], torch.ones_like(label_c[:, 9:]))
    assert torch.equal(pred_c[:, 9:], torch.ones_like(pred_c[:, 9:]))
    assert torch.count_nonzero(label_c[:, 8]) == 0
    assert torch.count_nonzero(pred_c[:, 8]) == 0
    assert torch.count_nonzero(label_c[:, 2]) > 0
    assert torch.count_nonzero(pred_c[:, 2]) > 0
    assert mask_c is None


def test_affinity_visualization_crop_skips_partial_affinity_groups():
    cfg = Config()
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": [
                    "0-0-1",
                    "0-1-0",
                    "1-0-0",
                    "0-0-5",
                    "0-5-0",
                    "5-0-0",
                    "0-0-17",
                    "0-17-0",
                    "17-0-0",
                ],
                "affinity_mode": "deepem",
            },
        },
        {
            "name": "skeleton_aware_edt",
            "kwargs": {
                "alpha": 0.8,
                "bg_value": -1.0,
                "relabel": True,
            },
        },
    ]

    image = torch.zeros((1, 1, 16, 32, 32), dtype=torch.float32)
    label = torch.ones((1, 1, 16, 32, 32), dtype=torch.float32)
    pred = torch.ones((1, 1, 16, 32, 32), dtype=torch.float32)

    image_c, label_c, pred_c, mask_c = _apply_affinity_visualization_crop_if_needed(
        cfg,
        image=image,
        label=label,
        pred=pred,
        mask=None,
    )

    assert image_c is image
    assert label_c is not label
    assert pred_c is not pred
    assert tuple(label_c.shape) == tuple(label.shape)
    assert tuple(pred_c.shape) == tuple(pred.shape)
    assert torch.equal(label_c, torch.ones_like(label_c))
    assert torch.equal(pred_c, torch.ones_like(pred_c))
    assert mask_c is None


def test_affinity_visualization_uses_explicit_label_mask_when_available():
    cfg = Config()
    cfg.data.label_transform.targets = [
        {
            "name": "affinity",
            "kwargs": {
                "offsets": ["0-0-1"],
                "affinity_mode": "banis",
            },
        }
    ]

    image = torch.zeros((1, 1, 1, 1, 4), dtype=torch.float32)
    label = torch.ones((1, 1, 1, 1, 4), dtype=torch.float32)
    pred = torch.ones((1, 1, 1, 1, 4), dtype=torch.float32)
    label_mask = torch.tensor([[[[[True, False, True, False]]]]])

    image_c, label_c, pred_c, mask_c = _apply_affinity_visualization_crop_if_needed(
        cfg,
        image=image,
        label=label,
        pred=pred,
        mask=label_mask,
    )

    assert image_c is image
    assert torch.equal(label_c, torch.tensor([[[[[1.0, 0.0, 1.0, 0.0]]]]]))
    assert torch.equal(pred_c, torch.tensor([[[[[1.0, 0.0, 1.0, 0.0]]]]]))
    assert mask_c is label_mask


class _DummyVisualizationModule:
    @staticmethod
    def _resolve_validation_target_slice(head_name: str):
        assert head_name == "sdt"
        return "2:3"

    @staticmethod
    def _slice_tensor_channels(tensor: torch.Tensor, channel_selector, *, context: str):
        assert channel_selector == "2:3"
        assert "sdt" in context
        return tensor[:, 2:3, ...]


def test_visualization_callback_selects_named_head_and_label_slice():
    cfg = Config()
    cfg.model.out_channels = 3
    cfg.model.primary_head = "affinity"
    cfg.model.heads = {
        "affinity": {"out_channels": 2, "num_blocks": 0},
        "sdt": {"out_channels": 1, "num_blocks": 0},
    }
    cfg.monitor.logging.images.head = "sdt"
    callback = VisualizationCallback(cfg)

    label = torch.cat(
        [
            torch.zeros((1, 2, 4, 4, 4), dtype=torch.float32),
            torch.full((1, 1, 4, 4, 4), 7.0, dtype=torch.float32),
        ],
        dim=1,
    )
    pred = {
        "output": {
            "affinity": torch.ones((1, 2, 4, 4, 4), dtype=torch.float32),
            "sdt": torch.full((1, 1, 4, 4, 4), 3.0, dtype=torch.float32),
        }
    }

    label_sel, pred_sel, resolved_head = callback._select_visualization_tensors(
        _DummyVisualizationModule(),
        label,
        pred,
    )

    assert resolved_head == "sdt"
    assert tuple(label_sel.shape) == (1, 1, 4, 4, 4)
    assert tuple(pred_sel.shape) == (1, 1, 4, 4, 4)
    assert torch.equal(label_sel, torch.full_like(label_sel, 7.0))
    assert torch.equal(pred_sel, torch.full_like(pred_sel, 3.0))


def test_callback_skips_capture_off_rank_off_schedule_and_validation():
    from types import SimpleNamespace

    trainer = SimpleNamespace(current_epoch=0, is_global_zero=False, logger=object())
    callback = VisualizationCallback(Config())
    # A missing image would fail immediately if the batch were touched.
    callback.on_train_batch_end(trainer, None, None, {}, 0)
    trainer.is_global_zero = True
    callback.on_validation_batch_end(trainer, None, None, {}, 0)
    callback.on_validation_epoch_end(trainer, None)
    callback.include_val = True
    callback._next_log_epoch = {"train": 2, "val": 2}
    callback.on_train_batch_end(trainer, None, None, {}, 0)
    callback.on_validation_batch_end(trainer, None, None, {}, 0)
    assert callback._last_train_batch is callback._last_val_batch is None


def test_callback_transfers_only_slice_and_restores_mode_even_on_error(monkeypatch):
    from types import SimpleNamespace

    cfg = Config()
    trainer = SimpleNamespace(current_epoch=1, logger=SimpleNamespace(experiment=object()))
    x = torch.rand(5, 1, 2, 2, 2, requires_grad=True)
    batch = {"image": x, "label": x, "mask": x}
    callback = VisualizationCallback(cfg, max_images=2, include_val=True, log_every_n_epochs=2)
    transfers, forwards, logged = [], [], []
    original = torch.Tensor.to

    def record(tensor, *args, **kwargs):
        if "device" in kwargs:
            transfers.append((tensor.shape[0], kwargs["device"]))
        return original(tensor, *args, **kwargs)

    class Model(torch.nn.Module):
        device = torch.device("cpu")

        def forward(self, image):
            forwards.append((image.shape[0], self.training, torch.is_inference_mode_enabled()))
            if self.fail:
                raise RuntimeError("forward failed")
            return image

    monkeypatch.setattr(torch.Tensor, "to", record)
    monkeypatch.setattr(
        callback, "_log_visualization", lambda **kwargs: logged.append(kwargs["prefix"])
    )
    model = Model()
    for fail in (False, True):
        for prefix, hook in (("train", "train"), ("val", "validation")):
            model.train(prefix == "train")
            model.fail = fail
            getattr(callback, f"on_{hook}_batch_end")(trainer, model, None, batch, 0)
            cached = getattr(callback, f"_last_{prefix}_batch")
            assert set(cached) == {"image", "label", "mask"}
            for tensor in cached.values():
                assert len(tensor) == 2 and not tensor.requires_grad and tensor.device.type == "cpu"
            getattr(callback, f"on_{hook}_epoch_end")(trainer, model)
            assert getattr(callback, f"_last_{prefix}_batch") is None
            assert model.training == (prefix == "train")
        trainer.current_epoch += 2
    assert forwards == [(2, False, True)] * 4
    assert transfers == [(2, model.device)] * 4
    assert logged == ["train", "val"]
