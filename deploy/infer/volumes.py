"""Local, sliceable inputs and float32 prediction stores for the ONNX worker."""

import json
from contextlib import contextmanager, nullcontext

import h5py
import numpy as np

HDF5 = {".h5", ".hdf5", ".hdf"}


def _formats():
    try:
        import tifffile
        import zarr
    except ImportError as exc:
        raise ImportError(
            "Install zarr and tifffile or rebuild with --build-arg VOLUME_IO=1"
        ) from exc
    return tifffile, zarr


class AxisView:
    """Expose microscopy axes in model order, transposing only the requested slab."""

    def __init__(self, data, axes, ndim, metadata=None):
        self.data, self.dtype = data, data.dtype
        self.axes = axes.lower().translate(str.maketrans("siq", "czz"))
        self.order = "c" + "zyx"[-ndim:]
        sizes = dict(zip(self.axes, data.shape, strict=True))
        if (
            len(sizes) != data.ndim
            or not {"x", "y"} <= sizes.keys()
            or any(n != 1 and a not in self.order for a, n in sizes.items())
        ):
            raise ValueError(f"Unsupported axes {axes} for {data.shape}. Supply one time point.")
        self.shape = tuple(sizes.get(a, 1) for a in self.order)
        self.ndim = len(self.shape)
        self.ngff = metadata

    def __getitem__(self, key):
        selection = dict(zip(self.order, key))
        indices = tuple(selection.get(a, slice(None)) if a in self.order else 0 for a in self.axes)
        slab = self.data[indices]
        present = [a for a in self.axes if a in self.order]
        slab = slab.transpose([present.index(a) for a in self.order if a in present])
        return slab[tuple(slice(None) if a in present else None for a in self.order)]


def _open_zarr(path, dataset, ndim):
    _, zarr = _formats()
    root = zarr.open(path, mode="r")
    if isinstance(root, zarr.Array):
        return root
    scales = root.attrs.get("ome", root.attrs).get("multiscales")
    if not scales:
        return root[dataset or ("main" if "main" in root else "0")]
    [image] = scales
    levels = {d["path"]: d for d in image["datasets"]}
    key = dataset or next(iter(levels))
    axes = image["axes"]
    names = "".join(a["name"].lower() for a in axes)
    transforms = levels[key]["coordinateTransformations"]
    metadata = (dict(zip(names, axes)), transforms, image.get("coordinateTransformations"))
    return AxisView(root[key], names, ndim, metadata)


@contextmanager
def open_input(path, dataset, ndim):
    suffix = path.suffix.lower()
    if suffix in HDF5:
        with h5py.File(path, "r") as f:
            yield f[dataset or "main"]
    elif suffix == ".npy":
        yield np.load(path, mmap_mode="r")
    elif suffix == ".zarr":
        yield _open_zarr(path, dataset, ndim)
    elif suffix in {".tif", ".tiff"}:
        tifffile, zarr = _formats()
        with tifffile.TiffFile(path) as f, f.aszarr(series=0, level=0) as store:
            yield AxisView(zarr.open(store, mode="r"), f.series[0].axes, ndim)
    else:
        raise ValueError(f"Unsupported input format {suffix!r}")


def _multiscale(order, source):
    axes, transforms, global_transforms = getattr(source, "ngff", None) or ({}, [], None)

    def convert(items):
        result = []
        for item in items:
            kind = item["type"]
            values = dict(zip(axes, item[kind], strict=True))
            result.append(
                {"type": kind, kind: [values.get(a, int(kind == "scale")) for a in order]}
            )
        return result

    space = [axes.get(a, {"name": a, "type": "space"}) for a in order[1:]]
    level = convert(transforms) or [{"type": "scale", "scale": [1] * len(order)}]
    image = {
        "axes": [{"name": "c", "type": "channel"}, *space],
        "datasets": [{"path": "0", "coordinateTransformations": level}],
    }
    if global_transforms:
        image["coordinateTransformations"] = convert(global_transforms)
    return {"version": "0.5", "multiscales": [image]}


def create_output(output, shape, attrs, source):
    if isinstance(output, h5py.Group):
        limits = (1, 16, 256, 256) if len(shape) == 4 else (1, 256, 256)
        chunks = tuple(map(min, shape, limits)) if shape[-1] * shape[-2] >= 4096 else None
        dest = output.create_dataset("main", shape, dtype="f4", chunks=chunks)
        dest.attrs.update(attrs)
        return dest
    order = "cyx" if len(shape) == 3 else "czyx"
    suffix = output.suffix.lower()
    if suffix == ".npy":
        return np.lib.format.open_memmap(output, mode="w+", shape=shape, dtype="f4")
    if suffix == ".zarr":
        _, zarr = _formats()
        root = zarr.open_group(output, mode="w", zarr_format=3)
        root.attrs["ome"] = _multiscale(order, source)
        limits = (1, 8, 256, 256) if len(shape) == 4 else (1, 256, 256)
        chunks = tuple(map(min, shape, limits))
        return root.create_array(
            "0",
            shape=shape,
            chunks=chunks,
            dtype="f4",
            dimension_names=tuple(order),
            attributes=attrs,
        )
    if suffix in {".tif", ".tiff"}:
        tifffile, _ = _formats()
        if output.name.lower().endswith((".ome.tif", ".ome.tiff")):
            values = {k: v if isinstance(v, str) else json.dumps(v) for k, v in attrs.items()}
            attrs = {"MapAnnotation": {"Namespace": "pytc", "Value": values}}
        return tifffile.memmap(
            output,
            shape=shape,
            dtype="f4",
            photometric="minisblack",
            metadata={"axes": order.upper(), **attrs},
        )
    raise ValueError(f"Unsupported output format {suffix!r}")


def open_output(path):
    return h5py.File(path, "w") if path.suffix.lower() in HDF5 else nullcontext(path)
