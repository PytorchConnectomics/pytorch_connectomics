# Decode affinities on CPU

Build from the root of `deploy/decode`. The image includes the pinned ABISS
watershed and its runtime libraries, Python, NumPy and h5py.

```bash
docker build -t pytc:decode .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/data" pytc:decode \
  --input /data/aff.h5 --output /data/seg.h5 --edge-storage destination \
  --ws-high-threshold 0.965 --ws-low-threshold 0.001 --ws-size-threshold 100 \
  --ws-dust-threshold 50 --ws-merge-threshold 0.02 --ws-merge-function max \
  --compression none --seg-dtype auto
```

These are example thresholds. Tune them for your data. Input key `main` contains
CZYX probabilities for X−1, Y−1, Z−1. Leave the channel order and edge storage
unchanged for tagged ABISS predictions. The segmentation uses ZYX order.

Absolute thresholds allow direct HDF5 reads into the halo-padded ABISS file.
Percentiles require a full-volume read. Input also accepts `.npy`, `.tif`/`.tiff`,
and `.zarr` (when `tifffile`/`zarr` are installed); output accepts `.h5`, `.npy`,
`.zarr`, and `.ckl` (when `crackle-codec` is installed). For large volumes, put
`--abiss-workdir` on local scratch (or pass `--use-shm` for `/dev/shm` tmpfs
staging) and give each job its own directory. Explicit work directories persist
after exit. The default temporary directory is cleaned up automatically.
