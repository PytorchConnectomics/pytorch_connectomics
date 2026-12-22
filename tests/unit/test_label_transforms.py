"""Raw and composed label transforms preserve PyTC's channel-first layout."""

import numpy as np
import pytest
import torch

from connectomics.config.schema import LabelTargetConfig, LabelTransformConfig

# Import the new transforms
from connectomics.data.processing import (
    MultiTaskLabelTransformd,
    SegErosionInstanced,
    SegToAffinityMapd,
    SegToBinaryMaskd,
    SegToFlowFieldd,
    SegToInstanceBoundaryMaskd,
    SegToInstanceEDTd,
    create_label_transform_pipeline,
)


def create_test_data():
    label = torch.zeros(8, 16, 16, dtype=torch.int32)
    label[1:5, 4:10, 4:10] = 1
    label[4:7, 10:14, 6:13] = 2
    return {"label": label}


@pytest.mark.parametrize(
    "transform,channels",
    [
        (SegToBinaryMaskd(keys=["label"]), ()),
        (SegToAffinityMapd(keys=["label"], offsets=["0-0-1", "0-1-0", "1-0-0"]), (3,)),
        (SegToInstanceBoundaryMaskd(keys=["label"], thickness=1, edge_mode="all", mode="3d"), ()),
        (SegToInstanceBoundaryMaskd(keys=["label"], thickness=1, edge_mode="all", mode="2d"), ()),
        (SegToInstanceEDTd(keys=["label"], mode="2d", quantize=False), ()),
        (SegToFlowFieldd(keys=["label"]), (2,)),
    ],
)
def test_individual_transforms(transform, channels):
    data = create_test_data()
    expected = (*channels, *data["label"].shape)
    output = torch.as_tensor(transform(data)["label"])
    assert tuple(output.shape) == expected
    assert torch.isfinite(output).all() and output.any()


def test_compose_pipelines():
    pipeline = create_label_transform_pipeline(
        {
            "keys": ["label"],
            "targets": [
                {"name": "binary"},
                {"name": "instance_boundary", "kwargs": {"thickness": 1, "edge_mode": "seg-all"}},
                {"name": "instance_edt", "kwargs": {"mode": "2d", "quantize": False}},
            ],
        }
    )
    label = create_test_data()["label"]
    output = pipeline({"label": label})["label"]
    assert output.shape == (3, *label.shape)
    assert torch.equal(output[0].bool(), label > 0)


def test_default_affinity_is_abiss_for_cpu_and_native():
    from connectomics.augment import GPUTargetGenerator
    from connectomics.data.processing.affinity import seg_to_affinity

    cfg = LabelTransformConfig(keys=["label"], targets=[LabelTargetConfig(name="affinity")])
    label = create_test_data()["label"]
    label[2, 4, 5] = -1
    result = create_label_transform_pipeline(cfg)({"label": label})
    raw = SegToAffinityMapd(keys=["label"])({"label": label})
    native = GPUTargetGenerator(targets=[{"name": "affinity"}])({"label": label[None, None]})
    cpu = seg_to_affinity(label.numpy())
    for key, values in (("label", cpu.values), ("label_mask", cpu.mask)):
        expected = torch.from_numpy(values)
        assert torch.equal(expected, torch.as_tensor(raw[key]))
        assert torch.equal(expected, result[key].bool())
        assert torch.equal(expected, native[key][0].bool())
    for channel, axis in enumerate((2, 1, 0)):
        prev = label.roll(1, axis)
        valid = (label != -1) & (prev != -1)
        valid.select(axis, 0).zero_()
        assert torch.equal(result["label_mask"][channel], valid)
        assert torch.equal(result["label"][channel].bool(), (label == prev) & (label > 0) & valid)


def test_multitask_label_transform_raw_3d_input_stacks_channels_correctly():
    label = np.zeros((6, 20, 20), dtype=np.int32)
    label[1:5, 4:16, 4:16] = 1
    label[2:6, 10:18, 10:18] = 2

    transform = MultiTaskLabelTransformd(
        keys=["label"],
        tasks=[
            {
                "name": "affinity",
                "kwargs": {
                    "offsets": ["0-0-1", "0-1-0", "1-0-0"],
                    "affinity_mode": "deepem",
                },
            },
            {"name": "instance_edt", "kwargs": {"mode": "3d"}},
        ],
    )

    result = transform({"label": label})

    assert tuple(result["label"].shape) == (4, 6, 20, 20)


def test_seg_erosion_instanced_preserves_single_channel_layout():
    label = np.zeros((1, 6, 20, 20), dtype=np.int32)
    label[:, 1:5, 4:16, 4:16] = 1
    label[:, 2:6, 10:18, 10:18] = 2

    transform = SegErosionInstanced(keys=["label"], tsz_h=1)
    result = transform({"label": label})

    assert tuple(result["label"].shape) == (1, 6, 20, 20)


def test_binary_pipeline_accepts_numpy_and_torch():
    pipeline = create_label_transform_pipeline({"keys": ["label"], "targets": [{"name": "binary"}]})
    label = create_test_data()["label"]
    for value in (label, label.numpy()):
        output = pipeline({"label": value})["label"]
        assert torch.equal(output.bool(), (label > 0).unsqueeze(0))
