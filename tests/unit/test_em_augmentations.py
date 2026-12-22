"""
Tests for EM-specific augmentations.

Tests all transforms in connectomics/data/augmentation/build_augmentations.py
to ensure they work correctly with Lightning.
"""

import pytest
import torch

from connectomics.config.schema.data import AugmentationConfig
from connectomics.data.augmentation.artifact_sim import (
    RandCutBlurd,
    RandCutNoised,
    RandLostSectiond,
    RandMisAlignmentd,
    RandMissingPartsd,
    RandMissingSectiond,
    RandMotionBlurd,
    RandSliceDropd,
    RandSliceDropZd,
    RandSliceShiftd,
    RandSliceShiftZd,
)
from connectomics.data.augmentation.build_augmentations import _build_augmentations
from connectomics.data.augmentation.intensity import RandMixupd
from connectomics.data.augmentation.spatial import (
    RandAxisPermuted,
    RandCopyPasted,
    RandRotate90Alld,
)


def test_2d_warps_keep_large_label_ids_aligned():
    from connectomics.data.augmentation._fast_transforms import RandAffined
    from connectomics.data.augmentation.spatial import RandElasticd

    pixels = torch.arange(20 * 24).reshape(1, 20, 24)
    offset = 1 << 40
    data = {"image": pixels.float(), "label": pixels + offset}
    for warp in (
        RandAffined(("label", "image"), prob=1, mode="nearest", rotate_range=(0.5,)),
        RandElasticd(
            ("label", "image"),
            do_2d=True,
            prob=1,
            mode="nearest",
            sigma_range=(2, 2),
            magnitude_range=(8, 8),
        ),
    ):
        warped = warp.set_random_state(seed=4)(data)
        assert not torch.equal(warped["image"], data["image"])
        torch.testing.assert_close(warped["label"] - offset, warped["image"].long())
        again = warp.set_random_state(seed=4)(data)
        torch.testing.assert_close(again["label"], warped["label"])


@pytest.fixture
def sample_3d_image():
    """Create sample 3D image."""
    return torch.randn(1, 64, 64, 64)


@pytest.fixture
def sample_3d_label():
    """Create sample 3D label."""
    return torch.randint(0, 3, (64, 64, 64))


@pytest.fixture
def sample_data_dict(sample_3d_image, sample_3d_label):
    """Create sample data dictionary."""
    return {
        "image": sample_3d_image,
        "label": sample_3d_label,
    }


class TestRandMisAlignmentd:
    """Test RandMisAlignmentd transform."""

    def test_basic_functionality(self, sample_data_dict):
        """Test basic misalignment."""
        transform = RandMisAlignmentd(
            keys=["image"],
            prob=1.0,  # Always apply
            displacement=8,
            rotate_ratio=0.0,
        )

        result = transform(sample_data_dict)

        assert "image" in result
        assert result["image"].shape == sample_data_dict["image"].shape

    def test_rotation_mode(self, sample_data_dict):
        """Test rotation mode."""
        transform = RandMisAlignmentd(
            keys=["image"],
            prob=1.0,
            displacement=8,
            rotate_ratio=1.0,  # Always rotate
        )

        result = transform(sample_data_dict)
        assert result["image"].shape == sample_data_dict["image"].shape

    def test_apply_to_multiple_keys(self, sample_data_dict):
        """Test applying to both image and label."""
        transform = RandMisAlignmentd(
            keys=["image", "label"],
            prob=1.0,
            displacement=8,
        )

        result = transform(sample_data_dict)

        assert "image" in result
        assert "label" in result
        # Note: shapes may differ due to cropping
        assert result["image"].ndim == sample_data_dict["image"].ndim

    def test_channel_first_image_uses_depth_axis(self):
        """Misalignment should operate on z slices, not the channel axis."""
        data = {"image": torch.arange(1 * 8 * 16 * 16, dtype=torch.float32).reshape(1, 8, 16, 16)}
        transform = RandMisAlignmentd(
            keys=["image"],
            prob=1.0,
            displacement=4,
            rotate_ratio=0.0,
        )
        transform.set_random_state(seed=0)

        result = transform({"image": data["image"].clone()})

        assert result["image"].shape == data["image"].shape
        assert not torch.equal(result["image"], data["image"])

    def test_probability_control(self, sample_data_dict):
        """Test probability control."""
        transform = RandMisAlignmentd(
            keys=["image"],
            prob=0.0,  # Never apply
            displacement=8,
        )

        result = transform(sample_data_dict)

        # Should be unchanged
        assert torch.equal(result["image"], sample_data_dict["image"])


class TestRandAxisPermuted:
    """Test BANIS-style random axis permutation."""

    def test_basic_functionality(self):
        image = torch.arange(1 * 4 * 4 * 4, dtype=torch.float32).reshape(1, 4, 4, 4)
        label = torch.arange(4 * 4 * 4, dtype=torch.int64).reshape(4, 4, 4)
        transform = RandAxisPermuted(
            keys=["image", "label"],
            prob=1.0,
            include_identity=False,
        )
        transform.set_random_state(seed=0)

        result = transform({"image": image.clone(), "label": label.clone()})

        assert result["image"].shape == image.shape
        assert result["label"].shape == label.shape
        assert not torch.equal(result["image"], image)
        assert not torch.equal(result["label"], label)


class TestRandRotate90Alld:
    """Test BANIS-style full 3D rotate90 augmentation."""

    def test_basic_functionality(self):
        image = torch.arange(1 * 4 * 4 * 4, dtype=torch.float32).reshape(1, 4, 4, 4)
        label = torch.arange(4 * 4 * 4, dtype=torch.int64).reshape(4, 4, 4)
        transform = RandRotate90Alld(
            keys=["image", "label"],
            prob=1.0,
            include_identity=False,
        )
        transform.set_random_state(seed=0)

        result = transform({"image": image.clone(), "label": label.clone()})

        assert result["image"].shape == image.shape
        assert result["label"].shape == label.shape
        assert not torch.equal(result["image"], image)
        assert not torch.equal(result["label"], label)


class TestRandSliceDropd:
    """Test BANIS-style slice dropping."""

    def test_basic_functionality(self):
        image = torch.ones(1, 8, 16, 16)
        transform = RandSliceDropd(
            keys=["image"],
            prob=1.0,
            slice_prob=1.0,
            spatial_axis=0,
            fill_value=0.0,
        )

        result = transform({"image": image.clone()})

        assert result["image"].shape == image.shape
        assert torch.count_nonzero(result["image"]) == 0

    def test_preserve_boundaries(self):
        image = torch.ones(1, 6, 8, 8)
        transform = RandSliceDropd(
            keys=["image"],
            prob=1.0,
            slice_prob=1.0,
            spatial_axis=0,
            preserve_boundaries=True,
        )

        result = transform({"image": image.clone()})

        assert torch.equal(result["image"][:, 0], image[:, 0])
        assert torch.equal(result["image"][:, -1], image[:, -1])
        assert torch.count_nonzero(result["image"][:, 1:-1]) == 0


class TestRandSliceShiftd:
    """Test BANIS-style independent slice shifting."""

    def test_basic_functionality(self):
        image = torch.arange(1 * 8 * 16 * 16, dtype=torch.float32).reshape(1, 8, 16, 16)
        transform = RandSliceShiftd(
            keys=["image"],
            prob=1.0,
            slice_prob=1.0,
            shift_magnitude=3,
            spatial_axis=0,
            wrap=True,
        )
        transform.set_random_state(seed=0)

        result = transform({"image": image.clone()})

        assert result["image"].shape == image.shape
        assert not torch.equal(result["image"], image)
        assert torch.equal(
            torch.sort(result["image"].flatten()).values,
            torch.sort(image.flatten()).values,
        )


class TestRandMissingSectiond:
    """Test RandMissingSectiond transform."""

    def test_basic_functionality(self, sample_data_dict):
        """Test basic missing section."""
        sample_data_dict["image"] = torch.rand_like(sample_data_dict["image"])
        transform = RandMissingSectiond(
            keys=["image"],
            prob=1.0,
            num_sections=2,
            full_section_prob=1.0,
            fill_value_range=(0.25, 0.75),
        )
        transform.set_random_state(seed=0)

        result = transform(sample_data_dict)

        assert "image" in result
        # Shape should be preserved (sections corrupted, not removed)
        assert result["image"].shape == sample_data_dict["image"].shape
        depth = result["image"].shape[1]
        changed = (
            result["image"][0, 1 : depth - 1] != sample_data_dict["image"][0, 1 : depth - 1]
        ).any(dim=(1, 2))
        assert changed.any()
        assert float(result["image"].min()) >= 0.0
        assert float(result["image"].max()) <= 1.0

    def test_respects_boundaries(self, sample_data_dict):
        """Test that first and last sections are preserved."""
        sample_data_dict["image"] = torch.rand_like(sample_data_dict["image"])
        transform = RandMissingSectiond(
            keys=["image"],
            prob=1.0,
            num_sections=1,
            full_section_prob=1.0,
        )
        transform.set_random_state(seed=0)

        original_first = sample_data_dict["image"][0, 0, :, :].clone()
        original_last = sample_data_dict["image"][0, -1, :, :].clone()
        original_depth = sample_data_dict["image"].shape[1]

        # Run multiple times
        for _ in range(10):
            result = transform(sample_data_dict.copy())
            # Shape should be preserved
            assert result["image"].shape[1] == original_depth
            # First and last sections should be unchanged (preserved)
            assert torch.equal(result["image"][0, 0, :, :], original_first)
            assert torch.equal(result["image"][0, -1, :, :], original_last)

    def test_fixed_fill_value_is_used(self, sample_data_dict):
        """Missing sections should use configured random fill values, not zeros."""
        sample_data_dict["image"] = torch.zeros_like(sample_data_dict["image"])
        transform = RandMissingSectiond(
            keys=["image"],
            prob=1.0,
            num_sections=1,
            full_section_prob=1.0,
            fill_value_range=(0.75, 0.75),
        )
        transform.set_random_state(seed=1)

        result = transform(sample_data_dict)

        assert (result["image"] == 0.75).any()
        assert not (result["image"] == 0).all()

    def test_probability_control(self, sample_data_dict):
        """Test probability control."""
        transform = RandMissingSectiond(
            keys=["image"],
            prob=0.0,  # Never apply
            num_sections=2,
        )

        result = transform(sample_data_dict)

        # Should be unchanged
        assert torch.equal(result["image"], sample_data_dict["image"])


class TestRandLostSectiond:
    """Test RandLostSectiond transform."""

    def test_basic_functionality(self):
        """Lost sections are replaced from neighbors without changing shape."""
        image = torch.arange(8, dtype=torch.float32).view(1, 8, 1, 1).expand(1, 8, 8, 8).clone()
        transform = RandLostSectiond(
            keys=["image"],
            prob=1.0,
            num_sections=2,
            mode="previous",
        )
        transform.set_random_state(seed=0)

        result = transform({"image": image.clone()})

        assert result["image"].shape == image.shape
        changed = (result["image"][0] != image[0]).any(dim=(1, 2))
        changed_indices = torch.nonzero(changed, as_tuple=False).flatten().tolist()
        assert len(changed_indices) == 2
        for idx in changed_indices:
            assert 0 < idx < image.shape[1] - 1
            assert torch.equal(result["image"][0, idx], image[0, idx - 1])

    def test_respects_boundaries(self):
        """First and last sections are never selected as lost sections."""
        image = torch.arange(8, dtype=torch.float32).view(1, 8, 1, 1).expand(1, 8, 8, 8).clone()
        transform = RandLostSectiond(
            keys=["image"],
            prob=1.0,
            num_sections=6,
            mode="next",
        )
        transform.set_random_state(seed=1)

        result = transform({"image": image.clone()})

        assert torch.equal(result["image"][0, 0], image[0, 0])
        assert torch.equal(result["image"][0, -1], image[0, -1])

    def test_probability_control(self):
        """Test probability control."""
        image = torch.randn(1, 8, 8, 8)
        transform = RandLostSectiond(keys=["image"], prob=0.0, num_sections=2)

        result = transform({"image": image.clone()})

        assert torch.equal(result["image"], image)

    def test_channel_first_image_uses_depth_axis(self):
        """Channel-first 3D images should use z, not channel, as the depth axis."""
        image = torch.arange(8, dtype=torch.float32).view(1, 8, 1, 1).expand(1, 8, 8, 8).clone()
        transform = RandLostSectiond(
            keys=["image"],
            prob=1.0,
            num_sections=1,
            mode="previous",
        )
        transform.set_random_state(seed=2)

        result = transform({"image": image.clone()})

        changed = (result["image"][0] != image[0]).any(dim=(1, 2))
        assert changed.sum().item() == 1
        assert result["image"].shape == image.shape


class TestRandMissingPartsd:
    """Test RandMissingPartsd transform."""

    def test_basic_functionality(self, sample_data_dict):
        """Test basic missing parts."""
        transform = RandMissingPartsd(
            keys=["image"],
            prob=1.0,
            hole_range=(0.1, 0.3),
        )

        result = transform(sample_data_dict)

        assert "image" in result
        assert result["image"].shape == sample_data_dict["image"].shape

        # Should have zeros (hole)
        assert (result["image"] == 0).any()

    def test_hole_size(self, sample_data_dict):
        """Test hole size respects range."""
        transform = RandMissingPartsd(
            keys=["image"],
            prob=1.0,
            hole_range=(0.2, 0.2),  # Fixed size
        )

        result = transform(sample_data_dict)

        # Count zeros
        num_zeros = (result["image"] == 0).sum()
        result["image"].numel()

        # Hole should be approximately 20% of one section
        # (exact size depends on section size)
        assert num_zeros > 0

    def test_probability_control(self, sample_data_dict):
        """Test probability control."""
        transform = RandMissingPartsd(
            keys=["image"],
            prob=0.0,
            hole_range=(0.2, 0.2),
        )

        result = transform(sample_data_dict)

        assert torch.equal(result["image"], sample_data_dict["image"])

    def test_channel_first_image_only_modifies_single_depth_slice(self):
        """Test channel-first 3D images use depth axis, not channel axis."""
        data = {"image": torch.ones(1, 8, 16, 16)}
        transform = RandMissingPartsd(
            keys=["image"],
            prob=1.0,
            hole_range=(0.25, 0.25),
        )

        result = transform(data)

        zero_mask = result["image"][0] == 0
        slices_with_holes = zero_mask.any(dim=(1, 2)).sum().item()
        assert slices_with_holes == 1


def test_missing_parts_builder_targets_image_only():
    """Missing-parts artifact augmentation should not modify labels."""
    cfg = AugmentationConfig()
    cfg.missing_parts.enabled = True
    cfg.missing_parts.prob = 1.0
    cfg.missing_parts.hole_range = (0.2, 0.2)

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    missing_parts = [t for t in transforms if isinstance(t, RandMissingPartsd)]

    assert len(missing_parts) == 1
    assert missing_parts[0].keys == ("image",)


def test_missing_section_builder_targets_image_only():
    """Missing-section artifact augmentation should not modify labels."""
    cfg = AugmentationConfig()
    cfg.missing_section.enabled = True
    cfg.missing_section.prob = 1.0
    cfg.missing_section.num_sections = 2

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    missing_section = [t for t in transforms if isinstance(t, RandMissingSectiond)]

    assert len(missing_section) == 1
    assert missing_section[0].keys == ("image",)


def test_lost_section_builder_targets_image_only():
    """Lost-section artifact augmentation should not modify labels."""
    cfg = AugmentationConfig()
    cfg.lost_section.enabled = True
    cfg.lost_section.prob = 1.0
    cfg.lost_section.num_sections = 1

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    lost_section = [t for t in transforms if isinstance(t, RandLostSectiond)]

    assert len(lost_section) == 1
    assert lost_section[0].keys == ("image",)


def test_misalignment_builder_targets_image_only():
    """Misalignment artifact augmentation should not modify labels."""
    cfg = AugmentationConfig()
    cfg.misalignment.enabled = True
    cfg.misalignment.prob = 1.0
    cfg.misalignment.displacement = 8

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    misalignment = [t for t in transforms if isinstance(t, RandMisAlignmentd)]

    assert len(misalignment) == 1
    assert misalignment[0].keys == ("image",)


def test_slice_drop_builder_targets_image_only():
    """BANIS slice-drop augmentation should not modify labels."""
    cfg = AugmentationConfig()
    cfg.slice_drop.enabled = True
    cfg.slice_drop.prob = 1.0
    cfg.slice_drop.slice_prob = 0.2

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    slice_drop = [t for t in transforms if isinstance(t, RandSliceDropd)]

    assert len(slice_drop) == 1
    assert slice_drop[0].keys == ("image",)


def test_slice_shift_builder_targets_image_only():
    """BANIS slice-shift augmentation should not modify labels."""
    cfg = AugmentationConfig()
    cfg.slice_shift.enabled = True
    cfg.slice_shift.prob = 1.0
    cfg.slice_shift.slice_prob = 0.2

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    slice_shift = [t for t in transforms if isinstance(t, RandSliceShiftd)]

    assert len(slice_shift) == 1
    assert slice_shift[0].keys == ("image",)


def test_slice_drop_z_builder_targets_image_only():
    """Legacy z-only slice-drop alias should target image only."""
    cfg = AugmentationConfig()
    cfg.slice_drop_z.enabled = True
    cfg.slice_drop_z.prob = 1.0
    cfg.slice_drop_z.num_sections = 2

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    slice_drop_z = [t for t in transforms if isinstance(t, RandSliceDropZd)]

    assert len(slice_drop_z) == 1
    assert slice_drop_z[0].keys == ("image",)


def test_slice_shift_z_builder_targets_image_only():
    """Legacy z-only slice-shift alias should target image only."""
    cfg = AugmentationConfig()
    cfg.slice_shift_z.enabled = True
    cfg.slice_shift_z.prob = 1.0
    cfg.slice_shift_z.displacement = 8

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    slice_shift_z = [t for t in transforms if isinstance(t, RandSliceShiftZd)]

    assert len(slice_shift_z) == 1
    assert slice_shift_z[0].keys == ("image",)


class TestRandMotionBlurd:
    """Test legacy-named out-of-focus blur transform."""

    def test_basic_functionality(self, sample_data_dict):
        """Test basic out-of-focus blur."""
        sample_data_dict["image"] = torch.rand_like(sample_data_dict["image"])
        transform = RandMotionBlurd(
            keys=["image"],
            prob=1.0,
            sections=2,
            kernel_size=7,
            sigma_range=(2.0, 2.0),
            full_section_prob=1.0,
        )
        transform.set_random_state(seed=0)

        result = transform(sample_data_dict)

        assert "image" in result
        assert result["image"].shape == sample_data_dict["image"].shape

        # Image should be different (blurred)
        assert not torch.equal(result["image"], sample_data_dict["image"])

    def test_section_range(self, sample_data_dict):
        """Test section range."""
        transform = RandMotionBlurd(
            keys=["image"],
            prob=1.0,
            sections=(1, 3),  # 1-3 sections
            kernel_size=7,
            sigma_range=(1.5, 1.5),
            full_section_prob=1.0,
        )
        transform.set_random_state(seed=0)

        result = transform(sample_data_dict)
        assert result["image"].shape == sample_data_dict["image"].shape

    def test_channel_first_image_uses_depth_axis(self):
        """Out-of-focus blur should select z slices for channel-first inputs."""
        image = torch.rand(1, 8, 16, 16)
        transform = RandMotionBlurd(
            keys=["image"],
            prob=1.0,
            sections=2,
            kernel_size=7,
            sigma_range=(2.0, 2.0),
            full_section_prob=1.0,
        )
        transform.set_random_state(seed=0)

        result = transform({"image": image.clone()})

        changed = (result["image"][0] != image[0]).any(dim=(1, 2))
        assert 1 <= changed.sum().item() <= 2


class TestRandCutNoised:
    """Test RandCutNoised transform."""

    def test_basic_functionality(self, sample_data_dict):
        """Test basic cut noise."""
        transform = RandCutNoised(
            keys=["image"],
            prob=1.0,
            length_ratio=0.25,
            noise_scale=0.2,
        )

        result = transform(sample_data_dict)

        assert "image" in result
        assert result["image"].shape == sample_data_dict["image"].shape

    def test_noise_scale(self, sample_data_dict):
        """Test noise scale."""
        # Set image to constant value
        sample_data_dict["image"] = torch.ones_like(sample_data_dict["image"]) * 0.5

        transform = RandCutNoised(
            keys=["image"],
            prob=1.0,
            length_ratio=0.5,  # Large region
            noise_scale=0.2,
        )

        result = transform(sample_data_dict)

        # Should have values different from 0.5 (noise added)
        assert (result["image"] != 0.5).any()


class TestRandCutBlurd:
    """Test RandCutBlurd transform."""

    def test_basic_functionality(self, sample_data_dict):
        """Test basic cut blur."""
        transform = RandCutBlurd(
            keys=["image"],
            prob=1.0,
            length_ratio=0.25,
            down_ratio_range=(2.0, 4.0),
            downsample_z=False,
        )

        result = transform(sample_data_dict)

        assert "image" in result
        assert result["image"].shape == sample_data_dict["image"].shape

    def test_downsample_z(self, sample_data_dict):
        """Test z-axis downsampling."""
        transform = RandCutBlurd(
            keys=["image"],
            prob=1.0,
            length_ratio=0.25,
            down_ratio_range=(2.0, 2.0),
            downsample_z=True,
        )

        result = transform(sample_data_dict)
        assert result["image"].shape == sample_data_dict["image"].shape


class TestRandMixupd:
    """Test RandMixupd transform."""

    def test_basic_functionality(self):
        """Test basic mixup."""
        # Create batched data
        data = {
            "image": torch.randn(4, 1, 32, 32, 32),  # Batch of 4
        }

        transform = RandMixupd(
            keys=["image"],
            prob=1.0,
            alpha_range=(0.7, 0.9),
        )

        result = transform(data)

        assert "image" in result
        assert result["image"].shape == data["image"].shape

    def test_requires_batch(self):
        """Test that mixup requires batch."""
        # Single sample (not batched)
        data = {
            "image": torch.randn(1, 32, 32, 32),
        }

        transform = RandMixupd(
            keys=["image"],
            prob=1.0,
            alpha_range=(0.7, 0.9),
        )

        result = transform(data)

        # Should return unchanged (no batch)
        assert torch.equal(result["image"], data["image"])


class TestRandCopyPasted:
    """Test RandCopyPasted transform."""

    def test_basic_functionality(self):
        """Test basic copy-paste."""
        # Create data with segmentation mask
        data = {
            "image": torch.randn(64, 64, 64),
            "label": torch.zeros(64, 64, 64, dtype=torch.bool),
        }

        # Create simple object (sphere)
        center = 32
        radius = 10
        for x in range(center - radius, center + radius):
            for y in range(center - radius, center + radius):
                for z in range(center - radius, center + radius):
                    if (x - center) ** 2 + (y - center) ** 2 + (z - center) ** 2 < radius**2:
                        data["label"][x, y, z] = True

        transform = RandCopyPasted(
            keys=["image"],
            label_key="label",
            prob=1.0,
            max_obj_ratio=0.9,
        )

        result = transform(data)

        assert "image" in result
        assert "label" in result

    def test_requires_label(self, sample_data_dict):
        """Test that copy-paste requires label."""
        # Remove label
        data = {"image": sample_data_dict["image"]}

        transform = RandCopyPasted(
            keys=["image"],
            label_key="label",
            prob=1.0,
        )

        result = transform(data)

        # Should return unchanged (no label)
        assert torch.equal(result["image"], data["image"])


def test_defect_mutex_wraps_in_oneof():
    """When defect_mutex=True, defect transforms are wrapped in OneOf."""
    from connectomics.data.augmentation._fast_transforms import OneOf

    cfg = AugmentationConfig()
    cfg.defect_mutex = True
    cfg.misalignment.enabled = True
    cfg.misalignment.prob = 1.0
    cfg.missing_section.enabled = True
    cfg.missing_section.prob = 1.0
    cfg.lost_section.enabled = True
    cfg.lost_section.prob = 1.0
    cfg.motion_blur.enabled = True
    cfg.motion_blur.prob = 1.0

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    oneof = [t for t in transforms if isinstance(t, OneOf)]
    assert len(oneof) == 1
    assert len(oneof[0].transforms) == 4

    # No individual defect transforms should appear outside OneOf
    individual = [
        t
        for t in transforms
        if isinstance(
            t, (RandMisAlignmentd, RandMissingSectiond, RandLostSectiond, RandMotionBlurd)
        )
    ]
    assert len(individual) == 0


def test_defect_mutex_false_keeps_independent():
    """When defect_mutex=False, defect transforms remain independent."""
    from connectomics.data.augmentation._fast_transforms import OneOf

    cfg = AugmentationConfig()
    cfg.defect_mutex = False
    cfg.misalignment.enabled = True
    cfg.misalignment.prob = 1.0
    cfg.missing_section.enabled = True
    cfg.missing_section.prob = 1.0
    cfg.lost_section.enabled = True
    cfg.lost_section.prob = 1.0

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    oneof = [t for t in transforms if isinstance(t, OneOf)]
    assert len(oneof) == 0

    individual = [
        t
        for t in transforms
        if isinstance(t, (RandMisAlignmentd, RandMissingSectiond, RandLostSectiond))
    ]
    assert len(individual) == 3


def test_banis_slice_defects_ignore_mutex():
    """BANIS slice_drop/slice_shift stay independent even when defect_mutex=True."""
    from connectomics.data.augmentation._fast_transforms import OneOf

    cfg = AugmentationConfig()
    cfg.defect_mutex = True
    cfg.slice_drop.enabled = True
    cfg.slice_drop.prob = 1.0
    cfg.slice_shift.enabled = True
    cfg.slice_shift.prob = 1.0

    transforms = _build_augmentations(cfg, keys=["image", "label"])
    oneof = [t for t in transforms if isinstance(t, OneOf)]
    assert len(oneof) == 0

    individual = [t for t in transforms if isinstance(t, (RandSliceDropd, RandSliceShiftd))]
    assert len(individual) == 2


class TestIntegration:
    """Integration tests with multiple transforms."""

    def test_transform_chain(self, sample_data_dict):
        """Test chaining multiple transforms."""
        transforms = [
            RandMissingSectiond(keys=["image"], prob=1.0, num_sections=1),
            RandMisAlignmentd(keys=["image"], prob=1.0, displacement=8),
            RandMotionBlurd(keys=["image"], prob=1.0, sections=1, kernel_size=5),
        ]

        data = sample_data_dict

        for transform in transforms:
            data = transform(data)

        assert "image" in data

    def test_with_intensity_transforms(self, sample_data_dict):
        """Test compatibility with transforms."""
        from connectomics.data.augmentation._fast_transforms import (
            RandGaussianNoised,
            RandShiftIntensityd,
        )

        transforms = [
            RandMissingSectiond(keys=["image"], prob=1.0, num_sections=1),
            RandShiftIntensityd(keys=["image"], offsets=0.1, prob=1.0),
            RandGaussianNoised(keys=["image"], prob=1.0, mean=0.0, std=0.1),
        ]

        data = sample_data_dict

        for transform in transforms:
            data = transform(data)

        assert "image" in data


# Performance tests
@pytest.mark.slow
class TestPerformance:
    """Performance tests (optional, marked as slow)."""

    def test_augmentation_speed(self, sample_data_dict):
        """Test augmentation speed."""
        import time

        transform = RandMisAlignmentd(
            keys=["image"],
            prob=1.0,
            displacement=16,
        )

        # Warm-up
        for _ in range(5):
            _ = transform(sample_data_dict)

        # Benchmark
        start = time.time()
        num_iterations = 100
        for _ in range(num_iterations):
            _ = transform(sample_data_dict)
        end = time.time()

        time_per_iteration = (end - start) / num_iterations
        print(f"\nRandMisAlignmentd: {time_per_iteration * 1000:.2f} ms/iteration")

        # Should be reasonably fast (< 100ms)
        assert time_per_iteration < 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
