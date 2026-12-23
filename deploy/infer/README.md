# Run ONNX inference

Build from the root of `deploy/infer`. The CPU and CUDA images both support
HDF5 and NumPy. Add `--build-arg VOLUME_IO=1` for TIFF and Zarr.

```bash
docker build -t pytc:infer .
docker build --build-arg VOLUME_IO=1 -t pytc:infer-volumes .
docker build --target cuda --build-arg VOLUME_IO=1 -t pytc:infer-cuda .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/data" pytc:infer-volumes \
  --model /data/model.onnx --input /data/image.ome.zarr --output /data/aff.h5 \
  --divisor 255 --halo 16 80 80 --batch-size 2
```

For GPU inference add `--gpus all` and use `pytc:infer-cuda`. The CUDA 13 image
requires an NVIDIA driver and container runtime. It fails if the CUDA provider
cannot initialize. CUDA uses FP32 by default. Check segmentation thresholds
before enabling faster reduced-precision convolutions with `--tf32`.

## Local volumes

Choose input and output independently by extension. The worker reads overlapping
slabs and writes float32 results as CYX or CZYX.

| Format | Input | Output |
|---|---|---|
| `.h5`, `.hdf5`, `.hdf` | Key `main` or `--dataset KEY` | Key `main`, with prediction attributes |
| `.npy` | Memory-mapped array | Memory-mapped array without metadata |
| `.tif`, `.tiff`, including OME-TIFF | First series at full resolution, including Deflate compression | Uncompressed TIFF with axis metadata |
| `.zarr`, `.ome.zarr` | Root array, OME multiscale image, or `--dataset PATH` | New single-level [OME-Zarr 0.5](https://ngff.openmicroscopy.org/0.5/) directory, array `0` |

Use (C)YX or (C)ZYX order for unlabelled arrays. TIFF and OME-Zarr axes are
reordered per slab, including TIFF RGB samples. Supply one time point. The image
supports TIFF codecs available in tifffile without the extra imagecodecs package.

For [OME-Zarr 0.4](https://ngff.openmicroscopy.org/0.4/) and 0.5 the default
is the finest level listed in the metadata. Set `--dataset 1` to select a
level named `1`. OME-Zarr to OME-Zarr keeps spatial units, scales and translations.
Other conversions use pixel coordinates. Existing output directories are refused.

The graph must map float32 `image` to same-resolution `logits`, `probabilities`
or `output`. Match the halo and normalization to the model. The example uses
uint8 input and 32×160×160 patches. The default divisor is 1. Activation follows
blending. Tagged ABISS graphs produce sigmoid probabilities for X−1, Y−1, Z−1
with missing neighbors zeroed. Graphs exported with `--activation` carry
`pytc.activation` metadata so `--activation auto` (or `none`) skips double
activation. Untagged graphs emit logits unless you set `--activation`. Use `.h5`
to pass tagged predictions directly to the CPU ABISS worker.
