# Deploy an ABISS affinity model

Development and ONNX export live on `master`. Each deployment branch builds from its own root.
Keep data and checkpoints outside the Docker build context.

| Branch | Input | Output |
|---|---|---|
| [deploy/train](train/README.md) | Image and instance labels | PyTorch checkpoint with EMA (ONNX-compatible) |
| [deploy/infer](infer/README.md) | ONNX graph and image | HDF5, NPY, TIFF or OME-Zarr predictions |
| [deploy/decode](decode/README.md) | HDF5, NPY, TIFF or Zarr affinities | CPU ABISS segmentation (HDF5, NPY, Zarr or Crackle) |

To reproduce the branch contents from this checkout, use a fresh directory per role.
The generator copies an allowlist of files and leaves Git untouched.

```bash
out=$(mktemp -d)
for role in train infer decode; do
  conda run -n pytc python scripts/deploy_snapshot.py "$role" "$out/$role"
  docker build -t "pytc:$role" "$out/$role"
done
docker build --target cuda -t pytc:infer-cuda "$out/infer"
```

Train using the [example recipe](train/affinity.yaml). Export once in a development
environment containing PyTorch, the model implementation, `onnx` and `onnxruntime`.
Use the same YAML you trained with and a trusted checkpoint.

```bash
conda run -n pytc python scripts/export_onnx.py --config deploy/train/affinity.yaml \
  --checkpoint data/run/last.ckpt --weights ema --abiss --check --output data/model.onnx
```

Add `--fp16` for faster CUDA inference. The network then runs in half precision with
float32 input and output. Check the segmentation against the FP32 graph first.

The graph accepts float32 NCDHW input with dynamic batch and fixed spatial dimensions.
By default (`--activation auto`), `export_onnx.py` bakes the model's activation
(`sigmoid` for `--abiss`) into the ONNX graph and records `pytc.activation`, so
`deploy/infer` skips double activation automatically under `--activation auto` (pass
`--activation none` at export to emit raw logits instead). Channels 0, 1, 2
compare the current voxel to X−1, Y−1, Z−1 respectively. Training masks each missing
neighbor. Inference zeros those faces once per volume. ABISS reads the result directly.

The exporter checks the configured layout and can prune auxiliary output channels on
supported heads. For older untagged checkpoints, the original training YAML is the only
record of edge direction. Never substitute an ABISS YAML for a source-stored model.
