"""Chunk boundaries and affinity layout in the packaged ABISS runner."""

import numpy as np

from connectomics.decoding.abiss_runner import _shift_to_destination_storage, _to_abiss_affinity


def test_layout_equivalence_and_zero_faces():
    rng = np.random.default_rng(4)
    probabilities = rng.uniform(0.01, 0.8, size=(3, 7, 9, 11)).astype(np.float32)
    source = probabilities[[2, 1, 0]].transpose(3, 2, 1, 0)
    shifted = _shift_to_destination_storage(source)
    canonical = shifted.transpose(3, 2, 1, 0)
    left = _to_abiss_affinity(probabilities, [2, 1, 0], "source")
    right = _to_abiss_affinity(canonical, [0, 1, 2], "destination")
    np.testing.assert_array_equal(left, right)
    assert np.all(canonical[2, 0] == 0)
    assert np.all(canonical[1, :, 0, :] == 0)
    assert np.all(canonical[0, :, :, 0] == 0)


def test_global_shift_differs_from_per_chunk_shift():
    rng = np.random.default_rng(5)
    source = rng.uniform(0.1, 0.9, size=(8, 5, 6, 3)).astype(np.float32)
    global_shift = _shift_to_destination_storage(source)
    split = 3
    per_chunk = np.concatenate(
        (
            _shift_to_destination_storage(source[:, :, :split]),
            _shift_to_destination_storage(source[:, :, split:]),
        ),
        axis=2,
    )
    changed = np.any(global_shift != per_chunk, axis=-1)
    assert np.all(changed[:, :, split])
    assert not np.any(changed[:, :, : split - 1])
