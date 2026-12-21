"""sqrt_aligned_u10_v1: the v1 curve at 1023 levels in uint16 (MOE50 10-bit arm)."""

import numpy as np
import pytest

from connectomics.data.augmentation.augment_ops import smart_normalize
from connectomics.data.augmentation.intensity import SmartNormalizeIntensityd
from connectomics.data.normalization import codec


def test_default_levels_are_v1_byte_for_byte():
    r = np.linspace(-1.0, 40.0, 100001, dtype=np.float32)
    s = np.sqrt(np.clip(r, 0, 32) + np.float32(0.25)) - np.float32(0.5)
    expected = np.clip(np.rint(s * (255.0 / (np.sqrt(32.25) - 0.5))), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(codec.encode_aligned(r), expected)
    assert codec.encode_aligned(r).dtype == np.uint8
    assert codec.codec_attrs() == codec.codec_attrs(255)
    assert "codec_levels" not in codec.codec_attrs()


def test_u10_round_trip_is_finer_and_clips_the_same():
    r = np.linspace(0.0, 32.0, 200001, dtype=np.float32)
    q8, q10 = codec.encode_aligned(r), codec.encode_aligned(r, codec.U10_LEVELS)
    assert q10.dtype == np.uint16 and int(q10.max()) == 1023 and len(np.unique(q10)) == 1024
    e8 = np.abs(codec.decode_aligned(q8) - r).max()
    e10 = np.abs(codec.decode_aligned(q10, codec.U10_LEVELS) - r).max()
    assert e10 < e8 / 3.9
    hi = codec.encode_aligned(np.float32([33.0, -2.0]), codec.U10_LEVELS)
    assert hi.tolist() == [1023, 0]
    np.testing.assert_array_equal(codec.decode_aligned(np.uint16([0, 1023]), 1023), [0.0, 32.0])


def test_bad_levels_and_codec_names():
    with pytest.raises(ValueError):
        codec.encode_aligned(np.zeros(3), levels=511)
    assert codec.codec_levels({"codec": codec.U10_CODEC_NAME}) == 1023
    assert codec.codec_levels({"codec": codec.CODEC_NAME}) == 255
    with pytest.raises(ValueError):
        codec.require_codec({"codec": "sqrt_aligned_u12_v1"})


def test_normalize_modes_agree_in_model_units():
    r = np.random.default_rng(0).gamma(2.0, 0.5, size=(4, 16, 16)).astype(np.float32)
    u8 = smart_normalize(codec.encode_aligned(r), "aligned-u8")
    u10 = smart_normalize(codec.encode_aligned(r, 1023), "aligned-u10")
    ref = np.clip(r, 0, 32) / 32
    assert np.abs(u10 - ref).max() < np.abs(u8 - ref).max()
    assert np.abs(u10 - ref).max() < 1e-3
    assert u10.dtype == np.float32
    with pytest.raises(ValueError):
        smart_normalize(codec.encode_aligned(r, 1023), "aligned-u10", clip_percentile_low=0.01)
    SmartNormalizeIntensityd(keys=["image"], mode="aligned-u10")
