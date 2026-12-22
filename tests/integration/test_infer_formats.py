"""Exercise the assembled worker with real microscopy files and ONNX Runtime."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from scripts.deploy_snapshot import assemble

pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")
tifffile = pytest.importorskip("tifffile", minversion="2025.5.21")
zarr = pytest.importorskip("zarr", minversion="3.1")


@pytest.fixture
def worker(tmp_path, monkeypatch):
    assemble("infer", tmp_path / "worker")
    monkeypatch.syspath_prepend(str(tmp_path / "worker"))
    import infer

    h = onnx.helper
    shape = ["batch", 3, 4, 5, 6]
    graph = h.make_graph(
        [h.make_node("Neg", ["image"], ["logits"])],
        "affinity",
        [h.make_tensor_value_info("image", onnx.TensorProto.FLOAT, shape)],
        [h.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, shape)],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    h.set_model_props(model, {"pytc.affinity": "X-1,Y-1,Z-1"})
    onnx.save(model, tmp_path / "model.onnx")

    def run(source: Path, output: Path, **kwargs):
        infer.run(tmp_path / "model.onnx", source, output, threads=1, batch_size=5, **kwargs)

    return run


@pytest.fixture
def volume():
    data = np.random.default_rng(11).integers(0, 8, size=(3, 9, 8, 11), dtype="u1")
    expected = 1 / (1 + np.exp(data.astype("f4")))
    expected[0, :, :, 0] = expected[1, :, 0, :] = expected[2, 0] = 0
    return data, expected


@pytest.mark.parametrize("extension", [".tif", ".ome.tiff", ".npy", ".h5", ".ome.zarr"])
def test_compressed_tiff_to_each_output(tmp_path, worker, volume, extension):
    data, expected = volume
    path = tmp_path / "rgb.tiff"
    tifffile.imwrite(path, np.moveaxis(data, 0, -1), photometric="rgb", compression="deflate")
    output = tmp_path / ("result" + extension)
    worker(path, output, halo=(2, 1, 1))
    if extension == ".ome.zarr":
        root = zarr.open_group(output, mode="r")
        assert root.attrs["ome"]["version"] == "0.5"
        assert root["0"].metadata.dimension_names == tuple("czyx")
        assert root["0"].attrs["affinity_offsets_zyx"] == [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]
        actual = root["0"][:]
        with pytest.raises(ValueError, match="new directory"):
            worker(path, output)
    elif extension == ".npy":
        actual = np.load(output)
    elif extension == ".h5":
        with h5py.File(output) as f:
            assert f["main"].attrs["edge_storage"] == "destination"
            actual = f["main"][:]
    else:
        with tifffile.TiffFile(output) as f:
            assert f.series[0].axes == "CZYX"
            assert "destination" in f.pages[0].description
            actual = f.asarray()
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    # Every writer also produces a valid input.
    worker(output, tmp_path / "again.npy")
    np.testing.assert_allclose(
        np.load(tmp_path / "again.npy")[:, 1:, 1:, 1:],
        1 / (1 + np.exp(expected[:, 1:, 1:, 1:])),
        atol=1e-6,
    )


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("level", [None, "coarse"])
def test_multiscale_preserves_selected_spacing(tmp_path, worker, volume, version, level):
    data, expected = volume
    path = tmp_path / "in.ome.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=version)
    axes = [{"name": "t", "type": "time"}, {"name": "c", "type": "channel"}]
    axes += [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"]
    levels = []
    for key, spacing in (("fine", 4), ("coarse", 8)):
        values = data if key == (level or "fine") else np.zeros_like(data)
        names = {"dimension_names": tuple("tczyx")} if version == 3 else {}
        root.create_array(key, data=values[None], chunks=(1, 1, 3, 4, 4), **names)
        scale = {"type": "scale", "scale": [1, 1, 30, spacing, spacing]}
        levels.append({"path": key, "coordinateTransformations": [scale]})
    meta = {"multiscales": [{"axes": axes, "datasets": levels}]}
    root.attrs.update({"ome": {"version": "0.5", **meta}} if version == 3 else meta)
    out = tmp_path / "result.zarr"
    worker(path, out, dataset=level)
    result = zarr.open_group(out, mode="r")
    [image] = result.attrs["ome"]["multiscales"]
    assert image["axes"] == axes[1:]
    spacing = 8 if level else 4
    assert image["datasets"][0]["coordinateTransformations"][0]["scale"] == [
        1,
        30,
        spacing,
        spacing,
    ]
    np.testing.assert_allclose(result["0"][:], expected, atol=1e-6)


def test_failed_time_series_leaves_output_intact(tmp_path, worker, volume):
    data, _ = volume
    path = tmp_path / "time.ome.tif"
    tifffile.imwrite(
        path, np.stack([data, data]), metadata={"axes": "TCZYX"}, photometric="minisblack"
    )
    out = tmp_path / "old.npy"
    np.save(out, data)
    with pytest.raises(ValueError, match="time point"):
        worker(path, out)
    np.testing.assert_array_equal(np.load(out), data)


def test_overlapping_hdf5_reads_each_plane_once(tmp_path, worker, volume, monkeypatch):
    data, expected = volume
    src, out = tmp_path / "in.h5", tmp_path / "out.npy"
    with h5py.File(src, "w") as f:
        f.create_dataset("image", data=data, compression="gzip")
    read = h5py.Dataset.read_direct
    planes = []

    def track(ds, dest, source_sel, dest_sel):
        planes.extend(range(*source_sel[1].indices(ds.shape[1])))
        return read(ds, dest, source_sel, dest_sel)

    monkeypatch.setattr(h5py.Dataset, "read_direct", track)
    worker(src, out, dataset="image", overlap=0.75)
    assert planes == list(range(data.shape[1]))
    np.testing.assert_allclose(np.load(out), expected, atol=1e-6)
