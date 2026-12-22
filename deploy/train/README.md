# Train a 3D affinity model

Build from the root of `deploy/train`. The default MedNeXt-S recipe runs pure PyTorch
DDP (no Lightning or OmegaConf) with CUDA 13, BF16, fused AdamW, EMA and native PyTorch
augmentation. Each rank reads one image and label volume into memory once and samples
paired random crops.

```bash
docker build -t pytc:train .
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/data:/data" pytc:train \
  --image /data/image.h5 --label /data/label.h5 --output /data/run
```

Use HDF5 key `main` (or `--image-key`/`--label-key`), `.tif`/`.tiff` (e.g. SNEMI
volumes), or `.npy`. Supply a uint8 ZYX or CZYX image and an integer ZYX label
volume, with 0 for background and −1 for ignored voxels. Use `--host-cache` if the
volumes fit RAM but exceed GPU memory. Set `--devices N` for single-node DDP. Resume
with `--resume /data/run/last.ckpt`.

The [recipe](affinity.yaml) uses three destination-stored edges, X−1, Y−1, Z−1.
It compiles the MedNeXt depthwise convolutions for long GPU runs. For short
experiments use `--eager` to skip compiler startup. CPU runs always use eager mode.
The same weights export as standard ONNX convolutions.
The positive distances in the YAML are in ZYX order. ABISS resume checks the
checkpoint tag. Use a self-contained `--config` for single-head MedNeXt
with the same affinity layout or a binary target. Export `last.ckpt` on the
development branch with the training YAML and `scripts/export_onnx.py --weights ema --abiss --check`.
