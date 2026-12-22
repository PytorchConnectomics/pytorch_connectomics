#!/usr/bin/env python3
"""Single-volume ABISS runner invoked by ``decode_abiss``.

This script is ABISS-only and errors out when ABISS watershed is unavailable.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Callable, Optional

import h5py
import numpy as np

_ABISS_TAG = "0_0_0_0"

# Which of an edge's two endpoint voxels holds the affinity value. ABISS reads
# "destination"; this repo's `banis` affinity target writes "source".
EDGE_STORAGE_CHOICES = ("destination", "source")


def _parse_threshold(value: str | float) -> tuple[float, bool]:
    raw = str(value).strip()
    percent = raw.endswith("%")
    number = float(raw.removesuffix("%"))
    if not np.isfinite(number) or (percent and not 0 <= number <= 100):
        raise ValueError(f"Invalid threshold {value!r}")
    return number, percent


def _resolve_threshold(
    value: str | float,
    affinities: np.ndarray,
    name: str,
) -> float:
    number, percent = _parse_threshold(value)
    if not percent:
        return number
    absolute = float(np.percentile(affinities, number))
    if not np.isfinite(absolute):
        raise ValueError(f"Non-finite {name} percentile")
    return absolute


def _check_layout(data, channels, edge_storage):
    if "affinity_offsets_zyx" not in data.attrs:
        return
    if (
        edge_storage != "destination"
        or channels not in (None, [0, 1, 2])
        or not np.array_equal(
            data.attrs["affinity_offsets_zyx"], [[0, 0, -1], [0, -1, 0], [-1, 0, 0]]
        )
        or data.attrs.get("edge_storage") != "destination"
        or data.shape[-4] != 3
    ):
        raise ValueError(
            "Expected destination-stored ABISS X-1, Y-1, Z-1 affinities without reordering"
        )


def _open_zarr_array(path: Path, dataset: Optional[str]):
    import zarr

    root = zarr.open(path, mode="r")
    if isinstance(root, zarr.Array):
        if dataset is not None:
            raise KeyError(f"Zarr path {path} is a root array, not a group containing {dataset!r}")
        return root
    if dataset is not None:
        if dataset in root:
            return root[dataset]
        raise KeyError(f"Dataset {dataset!r} not found in Zarr store {path}")
    for key in ("main", "0"):
        if key in root:
            return root[key]
    raise KeyError(f"Neither 'main' nor '0' found in Zarr store {path}")


def _read_array(
    path: Path, dataset: Optional[str], channels=None, edge_storage="destination"
) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in {".h5", ".hdf5"}:
        with h5py.File(path, "r") as f:
            key = dataset or "main"
            _check_layout(f[key], channels, edge_storage)
            return f[key][...]
    if suffix == ".npy":
        return np.load(path, mmap_mode="r")
    if suffix == ".zarr":
        arr = _open_zarr_array(path, dataset)
        _check_layout(arr, channels, edge_storage)
        return np.asarray(arr)
    if suffix in {".tif", ".tiff"}:
        import tifffile

        return np.asarray(tifffile.imread(path))
    raise ValueError(
        f"Unsupported input format '{path.suffix}'. Use .h5/.hdf5, .npy, .zarr, or .tif/.tiff."
    )


def _write_array(path: Path, array: np.ndarray, dataset: str, compression: str = "gzip") -> None:
    suffix = path.suffix.lower()
    if suffix in {".h5", ".hdf5"}:
        with h5py.File(path, "w") as f:
            codec = None if compression == "none" else compression
            kw: dict = {"compression": codec}
            if codec == "gzip":
                kw["compression_opts"] = 1
            if codec is not None and array.ndim == 3 and array.size > 0:
                chunk_z = min(len(array), max(1, (4 << 20) // max(1, array[0].nbytes)))
                kw["chunks"] = (chunk_z, min(array.shape[1], 256), min(array.shape[2], 256))
            if array.flags.c_contiguous:
                f.create_dataset(dataset, data=array, **kw)
                return
            dst = f.create_dataset(dataset, array.shape, dtype=array.dtype, **kw)
            step = kw["chunks"][0] if "chunks" in kw else max(1, (16 << 20) // array[0].nbytes)
            for z in range(0, len(array), step):
                dst[z : z + step] = np.ascontiguousarray(array[z : z + step])
    elif suffix == ".npy":
        np.save(path, array)
    elif suffix in {".ckl", ".crackle"}:
        # Crackle encodes the whole volume in memory (requires ~1x contiguous array RAM).
        import crackle

        path.write_bytes(crackle.compress(np.ascontiguousarray(array)))
    elif suffix == ".zarr":
        import zarr

        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing Zarr path: {path}")
        chunks = tuple(map(min, array.shape, (32, 256, 256))) if array.ndim == 3 else None
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".abiss_zarr_", dir=path.parent) as tmp:
            stage = Path(tmp) / path.name
            dst = zarr.create_array(stage, shape=array.shape, chunks=chunks, dtype=array.dtype)
            step = chunks[0] if chunks else max(1, len(array))
            for z in range(0, len(array), step):
                dst[z : z + step] = np.ascontiguousarray(array[z : z + step])
            stage.rename(path)
    else:
        raise ValueError(f"Unsupported output format {suffix!r}.")


def _parse_int_list(value: str, *, expected_len: Optional[int] = None, name: str) -> list[int]:
    out = [int(x.strip()) for x in value.split(",") if x.strip()]
    if expected_len is not None and len(out) != expected_len:
        raise ValueError(
            f"`{name}` expects exactly {expected_len} comma-separated integers, got {len(out)}."
        )
    return out


def _resolve_ws_binary(abiss_home: Optional[Path], ws_binary: Optional[str]) -> Optional[Path]:
    candidates: list[Path] = []

    if ws_binary:
        candidates.append(Path(ws_binary).expanduser())

    # Try explicit ABISS home first.
    if abiss_home is not None:
        candidates.append(abiss_home / "build" / "ws")

    # Also try PATH.
    path_ws = shutil.which("ws")
    if path_ws:
        candidates.append(Path(path_ws))

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()
    return None


def _select_affinity_channels(
    predictions: np.ndarray, channels: Optional[Iterable[int]]
) -> np.ndarray:
    if channels is None:
        if predictions.shape[0] == 2:
            raise ValueError(
                "Two channels are ambiguous. Select one probability channel explicitly."
            )
        return predictions[:3]
    indices = [int(c) for c in channels]
    if not indices:
        raise ValueError("Select at least one channel")
    if indices == list(range(len(indices))) and len(indices) <= predictions.shape[0]:
        return predictions[: len(indices)]
    return predictions[indices]


def _shift_to_destination_storage(aff_xyzc: np.ndarray) -> np.ndarray:
    """Move source-stored edges to the destination storage ``ws`` expects.

    ``ws`` reads ``aff[x][y][z][0]`` as the edge between ``x-1`` and ``x``
    (``basic_watershed.hpp``: ``negx = aff[x][y][z][0]``, ``posx =
    aff[x+1][y][z][0]``). This repo's ``banis`` affinity target stores each edge
    at its *source* voxel instead, i.e. edge ``(i, i+1)`` at ``i``, so every
    boundary decision would land one voxel off without this shift.

    Channel ``k`` of the ABISS layout is the edge along spatial dim ``k``, so
    each channel shifts by one along its own dim. The exposed face is not a real
    edge, so it is zeroed rather than wrapped.
    """
    shifted = np.zeros_like(aff_xyzc)
    for axis in range(3):
        src = np.moveaxis(aff_xyzc[..., axis], axis, 0)
        dst = np.moveaxis(shifted[..., axis], axis, 0)
        dst[1:] = src[:-1]
    return shifted


def _probability_edges(prob_xyz: np.ndarray, edges_xyzc: np.ndarray) -> None:
    """Write destination-stored edges into zero-initialized storage."""
    for axis in range(3):
        src = np.moveaxis(prob_xyz, axis, 0)
        dst = np.moveaxis(edges_xyzc[..., axis], axis, 0)
        np.minimum(src[:-1], src[1:], out=dst[1:])


def _to_abiss_affinity(
    predictions_czyx: np.ndarray,
    channels: Optional[Iterable[int]],
    edge_storage: str = "destination",
) -> np.ndarray:
    if edge_storage not in EDGE_STORAGE_CHOICES:
        raise ValueError(
            f"`edge_storage` must be one of {EDGE_STORAGE_CHOICES}, got {edge_storage!r}."
        )
    selected = np.asarray(_select_affinity_channels(predictions_czyx, channels), dtype=np.float32)
    if selected.ndim != 4:
        raise ValueError(f"Expected selected affinity predictions to be 4D, got {selected.shape}.")

    n_channels = selected.shape[0]

    if n_channels == 1:
        # Match ABISS cutout conversion for a single probability map.
        pmap_xyz = np.transpose(selected[0], (2, 1, 0))
        aff_xyzc = np.zeros((*pmap_xyz.shape, 3), dtype=np.float32, order="F")
        _probability_edges(pmap_xyz, aff_xyzc)
    else:
        if n_channels < 3:
            raise ValueError(
                "ABISS watershed requires 1 channel (probability) or "
                f">=3 affinity channels; got {n_channels}."
            )
        aff_xyzc = np.transpose(selected[:3], (3, 2, 1, 0))
        if edge_storage == "source":
            aff_xyzc = _shift_to_destination_storage(aff_xyzc)

    # The single-channel branch builds edges as min(p[i-1], p[i]), which is
    # already destination-stored, so `edge_storage` does not apply there.
    return np.asfortranarray(aff_xyzc.astype(np.float32, copy=False))


def _write_affinity_with_halo(
    path: Path, aff_xyzc: np.ndarray, halo: int = 1
) -> tuple[int, int, int]:
    """Write ABISS affinity mmap with symmetric XYZ halo and return written XYZ shape."""
    if halo < 0:
        raise ValueError(f"`halo` must be >= 0, got {halo}.")

    if aff_xyzc.ndim != 4:
        raise ValueError(f"Expected affinity volume (X, Y, Z, C), got shape {aff_xyzc.shape}.")

    xdim, ydim, zdim, n_channels = aff_xyzc.shape
    if n_channels != 3:
        raise ValueError(f"ABISS ws expects 3 affinity channels, got {n_channels}.")

    x_out = xdim + 2 * halo
    y_out = ydim + 2 * halo
    z_out = zdim + 2 * halo
    mmap_shape = (x_out, y_out, z_out, n_channels)

    # ABISS ws writes seg_* from interior voxels, so we provide a 1-voxel halo.
    mm: np.memmap = np.memmap(path, dtype=np.float32, mode="w+", shape=mmap_shape, order="F")
    # A newly truncated mapping already has a zero halo.
    if halo == 0:
        mm[...] = aff_xyzc
    else:
        mm[halo : halo + xdim, halo : halo + ydim, halo : halo + zdim, :] = aff_xyzc
    del mm

    return (x_out, y_out, z_out)


def _check_shm_space(shape_zyx: tuple[int, int, int], seg_itemsize: int, n_outputs: int) -> None:
    z, y, x = shape_zyx
    padded_voxels = (z + 2) * (y + 2) * (x + 2)
    aff_bytes = 3 * padded_voxels * 4
    seg_bytes = max(1, n_outputs) * padded_voxels * seg_itemsize
    required = int((aff_bytes + seg_bytes) * 1.25)
    free = shutil.disk_usage("/dev/shm").free
    if free < required:
        raise OSError(
            f"/dev/shm has {free >> 20} MiB free, need ~{required >> 20} MiB for "
            f"shape {shape_zyx}; omit --use-shm or pass --abiss-workdir on disk."
        )


def _stage_sliceable(
    data, raw: Path, channels: list[int] | None, edge_storage: str
) -> tuple[int, int, int]:
    """Read only selected channels directly into the float32 ABISS mapping."""
    if data.ndim != 4 and not (data.ndim == 5 and data.shape[0] == 1):
        raise ValueError(f"Expected CZYX or 1CZYX, got {data.shape}")
    _check_layout(data, channels, edge_storage)
    c, z, y, x = data.shape[-4:]
    if min(c, z, y, x) == 0 or edge_storage not in EDGE_STORAGE_CHOICES:
        raise ValueError("Invalid affinity dimensions or edge storage")
    prefix = (0,) if data.ndim == 5 else ()
    selected = channels if channels is not None else list(range(min(c, 3)))
    if len(selected) != 1 and len(selected) < 3:
        raise ValueError("Expected one probability or three affinity channels")
    mapped: np.memmap = np.memmap(raw, dtype="f4", mode="w+", shape=(3, z + 2, y + 2, x + 2))
    if len(selected) == 1:
        step = max(1, (16 << 20) // max(1, y * x * 4))
        prev_z: Optional[np.ndarray] = None
        for z0 in range(0, z, step):
            z1 = min(z0 + step, z)
            prob = np.asarray(data[(*prefix, selected[0], slice(z0, z1))], dtype="f4")
            dst_z = slice(z0 + 1, z1 + 1)
            mapped[0, dst_z, 1:-1, 2:-1] = np.minimum(prob[:, :, :-1], prob[:, :, 1:])
            mapped[1, dst_z, 2:-1, 1:-1] = np.minimum(prob[:, :-1, :], prob[:, 1:, :])
            if prev_z is not None:
                mapped[2, z0 + 1, 1:-1, 1:-1] = np.minimum(prev_z, prob[0])
            if z1 - z0 > 1:
                mapped[2, z0 + 2 : z1 + 1, 1:-1, 1:-1] = np.minimum(prob[:-1], prob[1:])
            prev_z = prob[-1]
        return x + 2, y + 2, z + 2
    for axis, channel in enumerate(selected[:3]):
        src = [slice(None)] * 3
        dst = [slice(1, -1)] * 3
        if edge_storage == "source":
            src[2 - axis] = slice(None, -1)
            dst[2 - axis] = slice(2, -1)
            if data.shape[-1 - axis] == 1:
                continue
        if isinstance(data, h5py.Dataset):
            data.read_direct(mapped, source_sel=(*prefix, channel, *src), dest_sel=(axis, *dst))
        else:
            step = max(1, (16 << 20) // max(1, y * x * 4))
            z_end = z - 1 if (edge_storage == "source" and axis == 2) else z
            z_dst_off = 2 if (edge_storage == "source" and axis == 2) else 1
            for z0 in range(0, z_end, step):
                z1 = min(z0 + step, z_end)
                slab = data[(*prefix, channel, slice(z0, z1), src[1], src[2])]
                mapped[axis, z0 + z_dst_off : z1 + z_dst_off, dst[1], dst[2]] = slab
    return x + 2, y + 2, z + 2


def _stage_hdf5(
    path: Path, dataset: Optional[str], raw: Path, channels: list[int] | None, edge_storage: str
) -> tuple[int, int, int]:
    """Stream HDF5 or Zarr channels directly into the float32 ABISS mapping."""
    if path.suffix.lower() == ".zarr":
        return _stage_sliceable(_open_zarr_array(path, dataset), raw, channels, edge_storage)
    with h5py.File(path, "r") as f:
        return _stage_sliceable(f[dataset or "main"], raw, channels, edge_storage)


def _read_segmentation_xyz(
    path: Path, xyz_shape: tuple[int, int, int], halo: int = 1, dtype=np.uint64
) -> np.ndarray:
    """Map cropped and halo-padded ABISS output without copying a full segmentation."""
    for pad in (0, halo):
        shape = tuple(n + 2 * pad for n in xyz_shape)
        if path.stat().st_size == np.prod(shape) * np.dtype(dtype).itemsize:
            data = np.memmap(path, dtype=dtype, mode="r", shape=shape, order="F")
            return data[pad:-pad, pad:-pad, pad:-pad] if pad else data
    raise ValueError(
        f"Unexpected ABISS segmentation file size at {path} for {xyz_shape} and {dtype}"
    )


def _write_abiss_param_file(
    path: Path, xyz_shape: tuple[int, int, int], boundary_flags: list[int], offset: int
) -> None:
    xdim, ydim, zdim = xyz_shape
    flags = " ".join(str(int(v)) for v in boundary_flags)
    path.write_text(f"{xdim} {ydim} {zdim}\n{flags}\n{int(offset)}\n", encoding="utf-8")


def _resolve_seg_dtype(seg_dtype: str, offset: int, xyz_shape: tuple[int, int, int]) -> np.dtype:
    if seg_dtype not in ("uint64", "uint32", "auto"):
        raise ValueError(f"Unknown segmentation dtype: {seg_dtype!r}")
    if seg_dtype == "auto":
        interior = int(xyz_shape[0]) * int(xyz_shape[1]) * int(xyz_shape[2])
        seg_dtype = "uint32" if 0 <= offset and offset + interior <= 2**32 - 1 else "uint64"
    return np.dtype(seg_dtype)


def _run_abiss_ws(
    predictions_czyx: np.ndarray | list[np.ndarray] | Path,
    ws_binary: Path,
    ws_high_threshold: float,
    ws_low_threshold: float,
    ws_size_threshold: int,
    ws_dust_threshold: int,
    boundary_flags: list[int],
    offset: int,
    channels: Optional[list[int]] = None,
    workdir: Optional[Path] = None,
    keep_workdir: bool = False,
    ws_merge_threshold: Optional[float] = None,
    ws_merge_thresholds: Optional[list[float]] = None,
    ws_merge_function: Optional[str] = None,
    edge_storage: str = "destination",
    on_batch_result: Optional[Callable[[int, float, np.ndarray], None]] = None,
    seg_dtype: str = "uint64",
    dataset: Optional[str] = None,
    use_shm: bool = False,
) -> np.ndarray | dict[float, np.ndarray]:
    """Run ws with the selected main-volume dtype (boundary artifacts stay uint64).

    A uint32 overflow raises CalledProcessError before any batch callbacks run.
    Earlier complete thresholds may remain in a persistent workdir on failure.
    A one-element list transfers input ownership; it is consumed before conversion.
    """
    if ws_low_threshold > ws_high_threshold:
        raise ValueError(
            "Expected ws_low_threshold <= ws_high_threshold, got "
            f"{ws_low_threshold} > {ws_high_threshold}."
        )

    # Pop here: popping at the call site leaves the ndarray on CPython's call stack.
    if isinstance(predictions_czyx, list):
        if len(predictions_czyx) != 1:
            raise ValueError("Expected a one-element predictions ownership holder.")
        predictions_czyx = predictions_czyx.pop()
    if workdir is not None:
        ws_dir = workdir.resolve()
        ws_dir.mkdir(parents=True, exist_ok=True)
    else:
        shm_root = None
        if use_shm and Path("/dev/shm").is_dir():
            if isinstance(predictions_czyx, Path):
                if predictions_czyx.suffix.lower() == ".zarr":
                    sh = _open_zarr_array(predictions_czyx, dataset).shape
                else:
                    with h5py.File(predictions_czyx, "r") as f:
                        sh = f[dataset or "main"].shape
            else:
                sh = predictions_czyx.shape
            zyx = (int(sh[-3]), int(sh[-2]), int(sh[-1]))
            est_dt = _resolve_seg_dtype(seg_dtype, offset, (zyx[2], zyx[1], zyx[0]))
            _check_shm_space(zyx, est_dt.itemsize, max(1, len(ws_merge_thresholds or [])))
            shm_root = Path("/dev/shm")
        ws_dir = Path(tempfile.mkdtemp(prefix="abiss_volume_", dir=shm_root))
        if keep_workdir:
            print(f"ABISS workspace: {ws_dir}")
    try:
        aff_raw = ws_dir / "aff.raw"
        param_txt = ws_dir / "param.txt"
        seg_raw = ws_dir / f"seg_{_ABISS_TAG}.data"

        if isinstance(predictions_czyx, Path):
            ws_xyz_shape = _stage_hdf5(predictions_czyx, dataset, aff_raw, channels, edge_storage)
        else:
            aff_xyzc = _to_abiss_affinity(predictions_czyx, channels, edge_storage)
            ws_xyz_shape = _write_affinity_with_halo(aff_raw, aff_xyzc)
            del aff_xyzc
        del predictions_czyx
        x, y, z = ws_xyz_shape
        output_xyz_shape = (x - 2, y - 2, z - 2)
        output_dtype = _resolve_seg_dtype(seg_dtype, offset, output_xyz_shape)
        _write_abiss_param_file(param_txt, ws_xyz_shape, boundary_flags, offset)
        cmd = [
            str(ws_binary),
            str(param_txt),
            str(aff_raw),
            str(ws_high_threshold),
            str(ws_low_threshold),
            str(int(ws_size_threshold)),
            str(int(ws_dust_threshold)),
            _ABISS_TAG,
        ]

        # Optional merge function (e.g. "max", "mean", "p75") must appear
        # before any merge thresholds in the argv list.
        if ws_merge_function is not None:
            cmd.append(str(ws_merge_function))

        thresholds = ws_merge_thresholds or []
        if ws_merge_threshold is not None:
            if thresholds:
                raise ValueError("Choose a single merge threshold or a threshold list")
            thresholds = [ws_merge_threshold]
        cmd.extend(map(str, thresholds))
        if output_dtype == np.dtype(np.uint32):
            cmd.append("--seg-dtype=uint32")

        batch = len(thresholds) > 1
        files = (
            [ws_dir / f"seg_{_ABISS_TAG}_{i}.data" for i in range(len(thresholds))]
            if batch
            else [seg_raw]
        )
        for path in files:
            # Discard only previous generated results. An old mmap can still
            # be held by the caller while this workspace is reused.
            path.unlink(missing_ok=True)
        subprocess.run(cmd, cwd=str(ws_dir), check=True)
        if batch:
            results: dict[float, np.ndarray] = {}
            for i, (mt, path) in enumerate(zip(thresholds, files)):
                seg = _read_segmentation_xyz(path, output_xyz_shape, dtype=output_dtype).T
                if on_batch_result is None:
                    results[round(mt, 10)] = seg
                else:
                    on_batch_result(i, mt, seg)
            return results

        if not seg_raw.exists():
            raise FileNotFoundError(f"ABISS watershed did not produce expected output: {seg_raw}")

        seg_xyz = _read_segmentation_xyz(seg_raw, output_xyz_shape, halo=1, dtype=output_dtype)
        # ABISS stores X,Y,Z. Convert back to Z,Y,X expected by this repository.
        return np.transpose(seg_xyz, (2, 1, 0))
    finally:
        if workdir is None and not keep_workdir:
            shutil.rmtree(ws_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, help="Input predictions file (.h5/.hdf5/.npy/.tif/.tiff/.zarr)"
    )
    parser.add_argument(
        "--output", required=True, help="Output segmentation file (.h5/.hdf5/.npy/.zarr/.ckl)"
    )
    parser.add_argument("--compression", choices=["gzip", "lzf", "none"], default="gzip")
    parser.add_argument(
        "--input-dataset",
        default=None,
        help="Dataset key for HDF5 (default: main) or Zarr group (default: main or 0)",
    )
    parser.add_argument("--output-dataset", default="main", help="Dataset key for HDF5 output")
    parser.add_argument(
        "--seg-dtype",
        choices=("uint64", "uint32", "auto"),
        default="uint64",
        help="Main segmentation dtype; auto uses uint32 when offset + interior voxels fits.",
    )

    parser.add_argument(
        "--abiss-home",
        default=None,
        help="Path to ABISS checkout containing build/ws.",
    )
    parser.add_argument(
        "--channels",
        default=None,
        help="Optional comma-separated channel indices to pass into ABISS affinity conversion.",
    )
    parser.add_argument(
        "--edge-storage",
        choices=EDGE_STORAGE_CHOICES,
        default="destination",
        help=(
            "Which endpoint voxel holds each affinity value in the input. "
            "ABISS reads 'destination' (value at i is the edge i-1 -> i); this "
            "repo's `banis` affinity target writes 'source' (value at i is the "
            "edge i -> i+1) and needs a one-voxel shift. Default: destination."
        ),
    )
    parser.add_argument(
        "--ws-binary",
        default=None,
        help="Optional path to ABISS ws binary. Overrides --abiss-home discovery.",
    )
    parser.add_argument(
        "--ws-high-threshold",
        type=str,
        default="0.5",
        help=("ABISS watershed high threshold. Absolute (e.g. 0.8) or percentile (e.g. 80%%)."),
    )
    parser.add_argument(
        "--ws-low-threshold",
        type=str,
        default="0.5",
        help="ABISS watershed low threshold. Absolute (e.g. 0.01) or percentile (e.g. 1%%).",
    )
    parser.add_argument(
        "--ws-size-threshold",
        type=int,
        default=0,
        help="ABISS watershed size threshold.",
    )
    parser.add_argument(
        "--ws-dust-threshold",
        type=int,
        default=None,
        help="ABISS watershed dust threshold. Default: --ws-size-threshold.",
    )
    parser.add_argument(
        "--ws-merge-threshold",
        type=str,
        default=None,
        help=(
            "Affinity threshold for size-based merging. Absolute or "
            "percentile. Default: --ws-low-threshold."
        ),
    )
    parser.add_argument(
        "--ws-merge-thresholds",
        type=str,
        default=None,
        help="Comma-separated merge thresholds for batch mode. Runs watershed once, "
        "merges with each threshold. Writes {output}_mt{i}.{ext} per threshold.",
    )
    parser.add_argument(
        "--ws-merge-function",
        type=str,
        default=None,
        help=(
            "Edge scoring function for region graph construction. "
            "'max' (default), 'mean', or 'pNN' for Nth percentile "
            "(e.g. 'p75', 'p90'). Percentile scoring is more robust "
            "than max against noisy boundary voxels."
        ),
    )
    parser.add_argument(
        "--abiss-boundary-flags",
        default="1,1,1,1,1,1",
        help="Six boundary flags for ABISS param.txt as comma-separated ints.",
    )
    parser.add_argument(
        "--abiss-offset",
        type=int,
        default=0,
        help="Segment id offset written to ABISS param.txt.",
    )
    parser.add_argument(
        "--abiss-workdir",
        default=None,
        help="Optional persistent workspace path for ABISS intermediate files.",
    )
    parser.add_argument(
        "--keep-abiss-workdir",
        action="store_true",
        help="Keep temporary ABISS workdir for debugging.",
    )
    parser.add_argument(
        "--use-shm",
        action="store_true",
        help="Stage temporary ABISS files in /dev/shm tmpfs when --abiss-workdir is unset.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    if (
        input_path == output_path
        or output_path.is_relative_to(input_path)
        or input_path.is_relative_to(output_path)
    ):
        raise ValueError("Input and output paths must not overlap")
    ws_dust = args.ws_size_threshold if args.ws_dust_threshold is None else args.ws_dust_threshold
    channels = _parse_int_list(args.channels, name="channels") if args.channels else None
    boundary_flags = _parse_int_list(
        args.abiss_boundary_flags,
        expected_len=6,
        name="abiss-boundary-flags",
    )
    abiss_home = Path(args.abiss_home).expanduser().resolve() if args.abiss_home else None
    ws_binary = _resolve_ws_binary(abiss_home, args.ws_binary)
    if ws_binary is None:
        raise FileNotFoundError(
            "ABISS ws binary was not found. "
            "Set --ws-binary or --abiss-home to a valid ABISS checkout."
        )

    thresholds = (
        [float(t) for t in args.ws_merge_thresholds.split(",")] if args.ws_merge_thresholds else []
    )
    if any(not np.isfinite(t) for t in thresholds):
        raise ValueError("Invalid merge threshold")
    values = [args.ws_high_threshold, args.ws_low_threshold, args.ws_merge_threshold]
    needs_pct = any(_parse_threshold(v)[1] for v in values if v is not None)
    source: Path | list[np.ndarray] = input_path
    affinity = np.empty(0)
    if needs_pct or input_path.suffix.lower() not in {".h5", ".hdf5", ".zarr"}:
        predictions = _read_array(input_path, args.input_dataset, channels, args.edge_storage)
        if predictions.ndim == 5 and predictions.shape[0] == 1:
            predictions = predictions[0]
        if predictions.ndim != 4:
            raise ValueError(f"Expected CZYX predictions, got {predictions.shape}")
        if needs_pct:
            affinity = _to_abiss_affinity(predictions, channels, args.edge_storage)
            predictions = affinity.T
            channels, args.edge_storage = None, "destination"
        source = [predictions]
        del predictions
    high = _resolve_threshold(values[0], affinity, "ws_high_threshold")
    low = _resolve_threshold(values[1], affinity, "ws_low_threshold")
    merge = (
        _resolve_threshold(values[2], affinity, "ws_merge_threshold")
        if values[2] is not None
        else None
    )
    del affinity
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def save(i: int, mt: float, seg: np.ndarray) -> None:
        path = output_path.with_stem(f"{output_path.stem}_mt{i}") if thresholds else output_path
        if path.resolve() == input_path:
            raise ValueError("Input and output must differ")
        _write_array(path, seg, args.output_dataset, args.compression)

    result = _run_abiss_ws(
        predictions_czyx=source,
        dataset=args.input_dataset,
        ws_binary=ws_binary,
        ws_high_threshold=high,
        ws_low_threshold=low,
        ws_size_threshold=args.ws_size_threshold,
        ws_dust_threshold=ws_dust,
        boundary_flags=boundary_flags,
        offset=args.abiss_offset,
        channels=channels,
        workdir=Path(args.abiss_workdir) if args.abiss_workdir else None,
        keep_workdir=args.keep_abiss_workdir,
        ws_merge_threshold=merge,
        ws_merge_thresholds=thresholds,
        ws_merge_function=args.ws_merge_function,
        edge_storage=args.edge_storage,
        on_batch_result=save,
        seg_dtype=args.seg_dtype,
        use_shm=args.use_shm,
    )
    if isinstance(result, np.ndarray):
        save(0, 0, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
