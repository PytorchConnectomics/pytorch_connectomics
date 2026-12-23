"""Apply a PyTC ONNX graph to HDF5, NPY, TIFF or OME-Zarr in bounded slabs."""

from __future__ import annotations

import argparse
import math
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice, product
from pathlib import Path

import h5py
import numpy as np

ort = None

if __package__:
    from .volumes import create_output, open_input, open_output
else:
    from volumes import create_output, open_input, open_output

_PROVIDERS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}


def open_session(model: Path, provider: str, threads: int, tf32: bool = False):
    global ort
    if ort is None:
        import onnxruntime as _ort

        ort = _ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads or (1 if provider != "cpu" else 0)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    name = _PROVIDERS[provider]
    if name not in ort.get_available_providers():
        raise RuntimeError(f"Unavailable ONNX Runtime provider {name}")
    providers = [(name, {"use_tf32": str(int(tf32))} if provider == "cuda" else {})]
    session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
    if session.get_providers()[0] != name:
        raise RuntimeError(f"Could not initialize {name}. Check the runtime libraries and driver.")
    session.disable_fallback()
    return session


def starts(length: int, window: int, overlap: float) -> list[int]:
    last = length - window
    stride = max(1, int(window * (1 - overlap)))
    return [*range(0, last, stride), last]


def _weights_1d(size: int, mode: str) -> np.ndarray:
    if mode != "bump":
        return np.ones(size, dtype=np.float32)
    u = (np.arange(size, dtype=np.float32) + 1) / (size + 1) * 2 - 1
    k = np.exp(-1.0 / (1.0 - u * u))
    return np.maximum(k / k.max(), np.float32(1e-12)).astype(np.float32)


def weights(window: tuple[int, ...], mode: str) -> np.ndarray:
    weight: np.ndarray = np.ones(window, dtype=np.float32)
    if mode == "bump":
        for axis, size in enumerate(window):
            k = _weights_1d(size, mode)
            weight *= k.reshape([size if i == axis else 1 for i in range(len(window))])
        np.maximum(weight, np.finfo(np.float32).tiny, out=weight)
    return weight


def activate(x: np.ndarray, kind: str) -> None:
    if not np.isfinite(x).all():
        raise ValueError("Non-finite model output")
    if kind in ("sigmoid", "scale_sigmoid"):
        x *= np.float32(-0.2 if kind == "scale_sigmoid" else -1.0)
        with np.errstate(over="ignore"):
            np.exp(x, out=x)
        x += np.float32(1.0)
        np.reciprocal(x, out=x)
    elif kind == "tanh":
        np.tanh(x, out=x)
    elif kind == "softmax":
        x -= x.max(axis=0, keepdims=True)
        np.exp(x, out=x)
        x /= x.sum(axis=0, keepdims=True)


def _advance(buffer: np.ndarray, planes: int) -> None:
    """Slide contiguous channels independently, without an overlapping 4D copy."""
    for channel in buffer:
        channel[:-planes].reshape(-1)[:] = channel[planes:].reshape(-1)


def _load_planes(source, block, ids, pad):
    """Fill the tail of the input slab, reflecting only at volume boundaries."""
    has_channels = source.ndim == block.ndim
    start = ids.min()
    span = slice(start, ids.max() + 1)
    src = (slice(None), span) if has_channels else (span,)
    tail = slice(-len(ids), None)
    reflect = ids[-1] - ids[0] != len(ids) - 1
    pad_sides = any(lo or hi for lo, hi in pad)
    if isinstance(source, h5py.Dataset) and not reflect and not pad_sides:
        dst = (slice(None), tail) if has_channels else (0, tail)
        source.read_direct(block, source_sel=src, dest_sel=dst)
        return
    fresh = source[src]
    if reflect:
        fresh = np.take(fresh, ids - start, axis=int(has_channels))
    if pad_sides:
        fresh = np.pad(fresh, [(0, 0)] * (1 + has_channels) + pad, mode="reflect")
    block[:, tail] = fresh


def _finalize_and_write(
    dest,
    z0: int,
    z1: int,
    slab: np.ndarray,
    inv_axes: tuple[np.ndarray, ...],
    activation: str,
    affinity: str | None,
    first_z: bool,
) -> None:
    for ax, factor in enumerate(inv_axes, start=1):
        shape = [1] * slab.ndim
        shape[ax] = len(factor)
        slab *= factor.reshape(shape)
    activate(slab, activation)
    if affinity:
        slab[0, :, :, 0] = 0
        slab[1, :, 0, :] = 0
        if first_z:
            slab[2, 0] = 0
    if dest.dtype != slab.dtype:
        slab = slab.astype(dest.dtype, copy=False)
    if isinstance(dest, h5py.Dataset):
        for c in range(slab.shape[0]):
            dest[c, z0:z1] = slab[c]
    else:
        dest[:, z0:z1] = slab


def predict(
    session,
    source,
    output,
    *,
    batch_size=1,
    overlap=0.5,
    blending="bump",
    activation="auto",
    divisor=1.0,
    halo=(),
):
    """Flush planes once the following window can no longer contribute to them."""
    [image] = session.get_inputs()
    [out] = session.get_outputs()
    batch, channels, *sizes = image.shape
    window = tuple(sizes)
    meta = session.get_modelmeta().custom_metadata_map
    affinity, baked = meta.get("pytc.affinity"), meta.get("pytc.activation")
    if baked:
        if activation not in {"auto", "none", "logits"}:
            raise ValueError(f"Model already applies {baked}; use --activation auto or none")
        activation = "none"
    if affinity is not None and (
        affinity != "X-1,Y-1,Z-1"
        or len(window) != 3
        or baked not in {None, "sigmoid"}
        or (not baked and activation not in {"auto", "sigmoid"})
    ):
        raise ValueError("ABISS requires 3D X-1, Y-1, Z-1 affinities with sigmoid activation")
    if activation == "auto":
        activation = "sigmoid" if affinity else "logits"
    if (
        image.name != "image"
        or out.name not in {"logits", "probabilities", "output"}
        or image.type != "tensor(float)"
    ):
        raise ValueError("Expected a float32 image input and logits or probabilities output")
    if len(window) not in (2, 3) or not all(
        isinstance(n, int) and n > 0 for n in (channels, *window)
    ):
        raise ValueError("Expected fixed CHW or CZYX model dimensions")
    if isinstance(batch, int) and (batch != 1 or batch_size != 1):
        raise ValueError("Re-export with a dynamic batch axis for batching")
    if batch_size < 1 or not 0 <= overlap < 1 or not math.isfinite(divisor) or divisor <= 0:
        raise ValueError("Expected positive batch/divisor and overlap in [0, 1)")
    spatial = source.shape[-len(window) :]
    prefix = source.shape[: -len(window)]
    if len(spatial) != len(window) or min(spatial) < 1 or (prefix or (1,)) != (channels,):
        raise ValueError(f"Input shape {source.shape} does not match {image.shape}")
    halo = halo or (0,) * len(window)
    if len(halo) != len(window) or min(halo) < 0:
        raise ValueError("Provide one nonnegative halo per spatial axis")
    pad = []
    for n, size, h in zip(spatial, window, halo):
        extra = max(0, size - n - 2 * h)
        pad.append((h + extra // 2, h + extra - extra // 2))
    extent = tuple(n + lo + hi for n, (lo, hi) in zip(spatial, pad))
    axis_starts = [starts(n, w, overlap) for n, w in zip(extent, window)]
    z_starts, *grid = axis_starts
    z_index = np.pad(np.arange(spatial[0]), pad[0], mode="reflect")
    crop = tuple(slice(lo, lo + n) for n, (lo, _) in zip(spatial[1:], pad[1:]))
    depth = window[0]

    axis_k = [_weights_1d(w, blending) for w in window]
    cov_1d = []
    for n, w, st, k1 in zip(extent, window, axis_starts, axis_k):
        cov = np.zeros(n, dtype=np.float32)
        for s in st:
            cov[s : s + w] += k1
        cov_1d.append(np.reciprocal(np.maximum(cov, np.finfo(np.float32).tiny)))
    inv_cov_z = cov_1d[0]
    inv_cov_tail = tuple(c[sl] for c, sl in zip(cov_1d[1:], crop))
    use_kernel = blending == "bump"
    kernel = weights(window, blending) if use_kernel else None
    inv_divisor = np.float32(1.0 / divisor) if divisor != 1 else None

    accum: np.ndarray | None = None
    slab_buf: np.ndarray | None = None
    dest = None
    block = np.empty((channels, depth, *extent[1:]), dtype=source.dtype)
    loaded = 0
    patches = np.empty((batch_size, channels, *window), dtype=np.float32)
    pending_write: Future | None = None

    with ThreadPoolExecutor(max_workers=1) as writer:
        for z, end in zip(z_starts, [*z_starts[1:], extent[0]]):
            _load_planes(source, block, z_index[loaded : z + depth], pad[1:])
            loaded = z + depth
            locations = product(*grid)
            while group := list(islice(locations, batch_size)):
                boxes = [tuple(slice(i, i + w) for i, w in zip(pos, window[1:])) for pos in group]
                inputs = patches[: len(group)]
                for patch, box in zip(inputs, boxes):
                    patch[...] = block[(..., *box)]
                if inv_divisor is not None:
                    inputs *= inv_divisor
                [values] = session.run([out.name], {"image": inputs})
                if len(values) != len(inputs) or values.shape[2:] != window:
                    raise ValueError(f"Expected same-resolution output, got {values.shape}")
                if accum is None:
                    accum = np.zeros((values.shape[1], depth, *extent[1:]), dtype=np.float32)
                    slab_buf = np.empty((values.shape[1], depth, *spatial[1:]), dtype=np.float32)
                    attrs = {"activation": baked or activation}
                    if affinity:
                        if values.shape[1] != 3:
                            raise ValueError("ABISS requires exactly three output channels")
                        attrs["edge_storage"] = "destination"
                        attrs["affinity_offsets_zyx"] = [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]
                    dest = create_output(output, (values.shape[1], *spatial), attrs, source)
                if use_kernel:
                    for value, box in zip(values, boxes):
                        for c in range(value.shape[0]):
                            np.multiply(value[c], kernel, out=value[c])
                            accum[(c, slice(None), *box)] += value[c]
                else:
                    for value, box in zip(values, boxes):
                        accum[(..., *box)] += value
            assert accum is not None and slab_buf is not None and dest is not None
            low = pad[0][0]
            begin, stop = max(z, low), min(end, low + spatial[0])
            if begin < stop:
                if pending_write is not None:
                    pending_write.result()
                    pending_write = None
                n_planes = stop - begin
                slab = slab_buf[:, :n_planes]
                np.copyto(slab, accum[(slice(None), slice(begin - z, stop - z), *crop)])
                inv_axes = (inv_cov_z[begin:stop], *inv_cov_tail)
                same_h5 = (
                    isinstance(source, h5py.Dataset)
                    and isinstance(dest, h5py.Dataset)
                    and source.file == dest.file
                )
                write_args = (
                    dest,
                    begin - low,
                    stop - low,
                    slab,
                    inv_axes,
                    activation,
                    affinity,
                    begin == low,
                )
                if same_h5:
                    _finalize_and_write(*write_args)
                else:
                    pending_write = writer.submit(_finalize_and_write, *write_args)
            advance = end - z
            if end < extent[0]:
                _advance(block, advance)
                _advance(accum, advance)
                accum[:, -advance:] = 0
        if pending_write is not None:
            pending_write.result()


def run(model, source, output, *, dataset=None, provider="cpu", threads=0, tf32=False, **options):
    """Publish the volume only after every slab has been written successfully."""
    if output.resolve().is_relative_to(source.resolve()) or output.resolve() == model.resolve():
        raise ValueError("Output must differ from input and model")
    if output.is_dir():
        raise ValueError("Choose a new directory for Zarr output")
    if tf32 and provider == "cpu":
        raise ValueError("--tf32 requires --provider cuda")
    session = open_session(model, provider, threads, tf32)
    ndim = len(session.get_inputs()[0].shape) - 2
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        partial = Path(tmp) / output.name
        with open_input(source, dataset, ndim) as src, open_output(partial) as dst:
            predict(session, src, dst, **options)
        partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", dest="source", type=Path, required=True)
    parser.add_argument("--dataset", help="HDF5 key or Zarr path (main or finest level)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tf32", action="store_true", help="allow reduced precision on CUDA")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--halo", type=int, nargs="+", help="symmetric reflect padding per axis")
    parser.add_argument("--blending", choices=["constant", "bump"], default="bump")
    parser.add_argument("--divisor", type=float, default=1.0, help="use 255 for uint8 → [0,1]")
    parser.add_argument(
        "--activation",
        choices=["auto", "none", "logits", "sigmoid", "scale_sigmoid", "tanh", "softmax"],
        default="auto",
    )
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
