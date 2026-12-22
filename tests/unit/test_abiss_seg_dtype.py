"""ABISS output width, argv compatibility, and subprocess failure contracts."""

import subprocess
import weakref
from pathlib import Path

import numpy as np
import pytest

from connectomics.decoding import abiss_runner


@pytest.fixture
def script():
    return abiss_runner


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
@pytest.mark.parametrize("with_halo", [False, True])
def test_reader(script, tmp_path, dtype, with_halo):
    shape = (3, 4, 5)
    values = np.arange(60, dtype=dtype).reshape(shape, order="F")
    disk = np.pad(values, 1) if with_halo else values
    path = tmp_path / "seg.data"
    disk.ravel(order="F").tofile(path)
    actual = script._read_segmentation_xyz(path, shape, dtype=dtype)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, values)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unexpected ABISS segmentation file size"):
        script._read_segmentation_xyz(path, shape, dtype=dtype)


@pytest.mark.parametrize("compression", ["gzip", "none"])
def test_write_cropped_segmentation(script, tmp_path, compression):
    import h5py

    # Two 1024x1024 uint64 planes per 16 MiB slab, with a partial final slab.
    source = np.zeros((5, 1026, 1026), dtype="u8")
    source[:, :, 17] = np.arange(5)[:, None] + 2**34
    crop = source[:, 1:-1, 1:-1]
    path = tmp_path / "out.h5"
    script._write_array(path, crop, "seg", compression)
    with h5py.File(path) as f:
        assert f["seg"].compression == (None if compression == "none" else compression)
        for actual, expected in zip(f["seg"], crop):
            np.testing.assert_array_equal(actual, expected)


def test_auto_bound(script):
    assert script._resolve_seg_dtype("auto", 2**32 - 1 - 60, (3, 4, 5)) == np.uint32
    assert script._resolve_seg_dtype("auto", 2**32 - 60, (3, 4, 5)) == np.uint64
    assert script._resolve_seg_dtype("auto", 2**32, (3, 4, 5)) == np.uint64
    with pytest.raises(ValueError, match="Unknown segmentation dtype"):
        script._resolve_seg_dtype("uint16", 0, (3, 4, 5))


def run_kwargs(tmp_path):
    return dict(  # noqa: C408 - preserve the restored test fixture.
        predictions_czyx=np.ones((3, 5, 4, 3), dtype=np.float32),
        ws_binary=Path("/fake/ws"),
        ws_high_threshold=0.9,
        ws_low_threshold=0.1,
        ws_size_threshold=10,
        ws_dust_threshold=0,
        boundary_flags=[1] * 6,
        offset=7,
        workdir=tmp_path,
    )


@pytest.mark.parametrize("dtype", ["uint64", "uint32", "auto"])
@pytest.mark.parametrize("batch", [False, True])
def test_argv_and_callback(script, tmp_path, monkeypatch, dtype, batch):
    expected_dtype = np.uint64 if dtype == "uint64" else np.uint32
    seen = []

    def fake_run(cmd, cwd, check):
        expected = [
            "/fake/ws",
            str(tmp_path / "param.txt"),
            str(tmp_path / "aff.raw"),
            "0.9",
            "0.1",
            "10",
            "0",
            script._ABISS_TAG,
        ]
        if batch:
            expected += ["max", "0.2", "0.4", "0.6"]
        if expected_dtype == np.uint32:
            expected += ["--seg-dtype=uint32"]
        assert cmd == expected
        assert check is True
        for suffix in ("_0", "_1", "_2") if batch else ("",):
            np.arange(60, dtype=expected_dtype).tofile(
                Path(cwd) / f"seg_{script._ABISS_TAG}{suffix}.data"
            )

    monkeypatch.setattr(script.subprocess, "run", fake_run)
    kwargs = run_kwargs(tmp_path)
    if dtype != "uint64":  # Exercise the actual default argument too.
        kwargs["seg_dtype"] = dtype
    if batch:
        kwargs.update(
            ws_merge_function="max",
            ws_merge_thresholds=[0.2, 0.4, 0.6],
            on_batch_result=lambda i, mt, seg: seen.append((i, mt, seg.dtype)),
        )
    result = script._run_abiss_ws(**kwargs)
    if batch:
        assert result == {}
        assert seen == [(i, mt, expected_dtype) for i, mt in enumerate([0.2, 0.4, 0.6])]
    else:
        assert result.dtype == expected_dtype


def test_failed_binary_never_calls_callback(script, tmp_path):
    binary = tmp_path / "fail_ws"
    binary.write_text("#!/bin/sh\nexit 3\n")
    binary.chmod(0o755)
    kwargs = run_kwargs(tmp_path)
    seen = []
    kwargs.update(
        ws_binary=binary,
        seg_dtype="uint32",
        ws_merge_thresholds=[0.1, 0.5, 0.9],
        on_batch_result=lambda *args: seen.append(args),
    )
    with pytest.raises(subprocess.CalledProcessError) as error:
        script._run_abiss_ws(**kwargs)
    assert error.value.returncode == 3
    assert seen == []


def test_input_released_before_subprocess(script, tmp_path, monkeypatch):
    kwargs = run_kwargs(tmp_path)
    predictions = kwargs.pop("predictions_czyx")
    reference = weakref.ref(predictions)
    holder = [predictions]
    del predictions

    def fake_run(cmd, cwd, check):
        assert reference() is None
        np.zeros(60, dtype=np.uint64).tofile(Path(cwd) / f"seg_{script._ABISS_TAG}.data")

    monkeypatch.setattr(script.subprocess, "run", fake_run)
    script._run_abiss_ws(predictions_czyx=holder, **kwargs)
    assert holder == []


@pytest.mark.parametrize("storage", ["source", "destination"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("channels", [[2, 0, 3], [0], [0, 1, 2]])
def test_direct_hdf5_layout(script, tmp_path, storage, batched, channels):
    import h5py

    data = np.arange(4 * 5 * 6 * 7, dtype="f2").reshape(4, 5, 6, 7)
    path = tmp_path / "input.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("aff", data=data[None] if batched else data, compression="gzip")
    raw = tmp_path / "aff.raw"
    assert script._stage_hdf5(path, "aff", raw, channels, storage) == (9, 8, 7)
    expected = script._to_abiss_affinity(data, channels, storage).T
    padded = np.pad(expected, ((0, 0), (1, 1), (1, 1), (1, 1)))
    np.testing.assert_array_equal(np.fromfile(raw, dtype="f4"), padded.ravel())


def test_stale_workdir_output_is_never_consumed(script, tmp_path, monkeypatch):
    stale = tmp_path / f"seg_{script._ABISS_TAG}.data"
    np.ones(60, dtype=np.uint64).tofile(stale)
    monkeypatch.setattr(script.subprocess, "run", lambda *a, **kw: None)
    with pytest.raises(FileNotFoundError):
        script._run_abiss_ws(**run_kwargs(tmp_path))


def test_single_batch_threshold_is_applied_and_indexed(script, tmp_path, monkeypatch):
    import sys

    inp, out = tmp_path / "in.npy", tmp_path / "out.npy"
    np.save(inp, np.ones((3, 5, 4, 3), dtype=np.float32))

    def fake_run(cmd, cwd, check):
        assert cmd[-1] == "0.42"
        np.ones(60, dtype=np.uint64).tofile(Path(cwd) / f"seg_{script._ABISS_TAG}.data")

    monkeypatch.setattr(script.subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ws",
            "--input",
            str(inp),
            "--output",
            str(out),
            "--ws-binary",
            sys.executable,
            "--ws-merge-thresholds",
            "0.42",
        ],
    )
    assert script.main() == 0
    assert np.load(tmp_path / "out_mt0.npy").shape == (5, 4, 3)
    assert not out.exists()


def test_marked_output_prevents_double_shift_or_reorder(script, tmp_path):
    import h5py

    path = tmp_path / "input.h5"
    with h5py.File(path, "w") as f:
        data = f.create_dataset("main", data=np.ones((3, 2, 3, 4)))
        data.attrs["edge_storage"] = "destination"
        data.attrs["affinity_offsets_zyx"] = [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]
    for storage, channels in (("source", None), ("destination", [2, 1, 0])):
        with pytest.raises(ValueError, match="ABISS"):
            script._stage_hdf5(path, "main", tmp_path / "aff.raw", channels, storage)
        with pytest.raises(ValueError, match="ABISS"):
            script._read_array(path, "main", channels, storage)


def test_zarr_and_crackle_roundtrip(script, tmp_path):
    crackle = pytest.importorskip("crackle")
    zarr = pytest.importorskip("zarr")

    aff = np.random.default_rng(3).random((3, 4, 5, 6), dtype=np.float32)
    zarr_in = tmp_path / "aff.zarr"
    zarr.create_array(zarr_in, data=aff, overwrite=True)
    np.testing.assert_array_equal(script._read_array(zarr_in, None), aff)
    with pytest.raises(KeyError):
        script._read_array(zarr_in, "main")

    seg = np.arange(4 * 5 * 6, dtype=np.uint32).reshape(4, 5, 6)
    ckl_out = tmp_path / "seg.ckl"
    script._write_array(ckl_out, seg, "main")
    np.testing.assert_array_equal(crackle.decompress(ckl_out.read_bytes()), seg)

    zarr_out = tmp_path / "seg.zarr"
    script._write_array(zarr_out, seg, "main")
    np.testing.assert_array_equal(np.asarray(zarr.open(zarr_out, mode="r")), seg)
    with pytest.raises(FileExistsError):
        script._write_array(zarr_out, seg, "main")

    # Group default falls back to "0" (OME-Zarr from deploy/infer), while explicit missing raises KeyError.
    grp = tmp_path / "grp.zarr"
    root = zarr.open_group(grp, mode="w")
    root.create_array("0", data=aff)
    np.testing.assert_array_equal(script._read_array(grp, None), aff)
    with pytest.raises(KeyError):
        script._open_zarr_array(grp, "missing")
    raw = tmp_path / "zarr_aff.raw"
    assert script._stage_hdf5(zarr_in, None, raw, None, "destination") == (8, 7, 6)
    # Single-channel probability streaming matches _probability_edges exactly.
    import h5py

    prob = np.random.default_rng(4).random((1, 4, 5, 6), dtype=np.float32)
    prob_h5 = tmp_path / "prob.h5"
    with h5py.File(prob_h5, "w") as f:
        f["main"] = prob
    raw_p = tmp_path / "prob_aff.raw"
    assert script._stage_hdf5(prob_h5, "main", raw_p, [0], "destination") == (8, 7, 6)
    got = np.memmap(raw_p, dtype="f4", mode="r", shape=(3, 6, 7, 8))[:, 1:-1, 1:-1, 1:-1]
    exp = np.zeros_like(got)
    script._probability_edges(prob[0].T, exp.T)
    np.testing.assert_allclose(got, exp, atol=1e-6)
    with pytest.raises(OSError, match="/dev/shm"):
        script._check_shm_space((10000, 10000, 10000), 4, 1)
