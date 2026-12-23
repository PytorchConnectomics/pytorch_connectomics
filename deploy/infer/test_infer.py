"""Real ONNX Runtime parity for snapped windows, halos, channel axes and final partial batches."""

from types import SimpleNamespace

import h5py
import infer
import numpy as np
import pytest


def model(tmp_path, window, channels, *, output_name="logits", sigmoid=False, meta=None):
    import onnx
    from onnx import TensorProto, helper

    shape = ["batch", channels, *window]
    nodes = [helper.make_node("Neg", ["image"], ["neg" if sigmoid else output_name])]
    if sigmoid:
        nodes.append(helper.make_node("Sigmoid", ["neg"], [output_name]))
    graph = helper.make_graph(
        nodes,
        "negate",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, shape)],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    if meta:
        helper.set_model_props(proto, meta)
    path = tmp_path / f"{output_name}.onnx"
    onnx.save(proto, path)
    return infer.open_session(path, "cpu", 1)


@pytest.mark.parametrize(
    ("window", "shape", "channels", "halo"),
    [
        ((4, 5), (7, 11), 1, (2, 1)),
        ((3, 4, 5), (8, 11, 13), 1, (0, 0, 0)),
        ((4, 5, 6), (5, 3, 11), 2, (2, 1, 1)),
        ((4, 5, 6), (1, 3, 2), 1, (0, 0, 0)),
    ],
)
@pytest.mark.parametrize("overlap", [0, 0.5, 0.75])
def test_tiled_output(tmp_path, window, shape, channels, halo, overlap):
    session = model(tmp_path, window, channels)
    data = np.random.default_rng(9).integers(0, 255, size=(channels, *shape), dtype=np.uint8)
    with h5py.File(tmp_path / "vol.h5", "w") as f:
        source = f.create_dataset("input", data=data[0] if channels == 1 else data)
        infer.predict(
            session,
            source,
            f,
            halo=halo,
            batch_size=7,
            overlap=overlap,
            activation="sigmoid",
            divisor=255,
        )
        expected = 1 / (1 + np.exp(data.astype(np.float32) / 255))
        np.testing.assert_allclose(f["main"][:], expected, atol=1e-6)


def test_activation_after_blending_and_bad_values():
    x = np.array([[-3, 2], [5, 7]], dtype="f4")
    out = x.copy()
    infer.activate(out, "scale_sigmoid")
    np.testing.assert_allclose(out, 1 / (1 + np.exp(-0.2 * x)))
    infer.activate(x, "softmax")
    np.testing.assert_allclose(x.sum(0), 1.0)
    with pytest.raises(ValueError, match="Non-finite"):
        infer.activate(np.array([np.nan]), "logits")


def test_rejects_bad_geometry_and_silent_fallback(tmp_path, monkeypatch):
    session = model(tmp_path, (3, 4), 1)
    for kwargs in ({"overlap": 1}, {"batch_size": 0}, {"halo": [-1, 0]}, {"divisor": 0}):
        with pytest.raises(ValueError):
            infer.predict(session, np.zeros((3, 4)), None, **kwargs)
    with pytest.raises(ValueError, match="shape"):
        infer.predict(session, np.zeros((2, 3, 4)), None)
    monkeypatch.setattr(infer.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    monkeypatch.setattr(
        infer.ort,
        "InferenceSession",
        lambda *a, **kw: SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
    )
    with pytest.raises(RuntimeError, match="initialize"):
        infer.open_session(tmp_path / "model.onnx", "cuda", 1)


def test_abiss_applies_sigmoid_and_zeros_only_real_boundaries(tmp_path, monkeypatch):
    session = model(tmp_path, (3, 4, 5), 3)
    monkeypatch.setattr(
        session,
        "get_modelmeta",
        lambda: SimpleNamespace(custom_metadata_map={"pytc.affinity": "X-1,Y-1,Z-1"}),
    )
    x = np.zeros((3, 6, 7, 8), dtype="f4")
    with h5py.File(tmp_path / "out.h5", "w") as f:
        infer.predict(session, x, f, batch_size=4, halo=[1, 2, 2])
        ds = f["main"]
        assert ds.attrs["edge_storage"] == "destination"
        np.testing.assert_array_equal(
            ds.attrs["affinity_offsets_zyx"], [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]
        )
        for channel, axis in enumerate((2, 1, 0)):
            rows = np.moveaxis(ds[channel], axis, 0)
            np.testing.assert_array_equal(rows[0], 0)
            np.testing.assert_array_equal(rows[1:], 0.5)
        with pytest.raises(ValueError, match="ABISS"):
            infer.predict(session, x, f, activation="logits")


def test_baked_sigmoid_skips_double_activation_and_rejects_override(tmp_path):
    session = model(
        tmp_path,
        (3, 4, 5),
        3,
        output_name="probabilities",
        sigmoid=True,
        meta={"pytc.affinity": "X-1,Y-1,Z-1", "pytc.activation": "sigmoid"},
    )
    x = np.full((3, 5, 6, 7), 2.0, dtype="f4")
    with h5py.File(tmp_path / "baked.h5", "w") as f:
        infer.predict(session, x, f, batch_size=2, overlap=0.5)
        ds = f["main"]
        assert ds.attrs["activation"] == "sigmoid" and ds.attrs["edge_storage"] == "destination"
        expected = np.full_like(x, 1 / (1 + np.exp(2.0)))
        expected[0, :, :, 0] = expected[1, :, 0, :] = expected[2, 0] = 0
        np.testing.assert_allclose(ds[:], expected, atol=1e-6)
        with pytest.raises(ValueError, match="already applies sigmoid"):
            infer.predict(session, x, f, activation="sigmoid")
