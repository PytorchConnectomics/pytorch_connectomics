# PyTC training, inference and decoding containers

This container packages the checked-out PyTorch Connectomics source on the
official PyTorch 2.14.1 image with CUDA 13.0 and cuDNN 9. It targets Google
Cloud VMs, whose images ship NVIDIA driver 580. CUDA 13 needs a Turing or newer
GPU (T4, A100, L4, Blackwell); pass a CUDA 12.6 base for V100 or P100.

Building `gpu-train` installs the full specialized connectomics stack (`edt`,
`fill-voids`, `fastmorph`, `connected-components-3d`, `fastremap`, `kimimaro`,
`crackle-codec`, `mahotas`, ABISS `ws`/`ws64`/`acme`/`agg`, `pytc-bench`,
`optuna`, `scipy`, `scikit-image`, `opencv-python-headless`, `tifffile`)
without retired `monai`/`nnunet_mednext`/`waterz` packages, and runs one
training step of every tutorial on synthetic data so a missing library or
unsupported operator fails the build.

The image contains code and dependencies only. Keep datasets, checkpoints, and
credentials outside the image and attach them at runtime.

## Build targets

| Target | Use |
|---|---|
| `gpu-infer` | Native GPU prediction with the compiler required by `torch.compile` |
| `gpu-train` | Native training with TensorBoard |
| `cpu-decode` | ABISS watershed and NumPy evaluation with `pytc-bench` |
| `full` | Standard installation with MONAI and SciPy |

```bash
docker build -f docker/Dockerfile --target gpu-train -t pytc:train .
docker build -f docker/Dockerfile --target gpu-infer -t pytc:infer .
```

## Separate GPU and CPU workers

Build the GPU dependencies once. The `gpu-runtime` target runs the source
checkout mounted at launch, so changes to training code or YAML only require
a new source archive. Rebuild when dependencies or the base image change.

```bash
docker build -f docker/Dockerfile --target gpu-runtime -t pytc:snemi-gpu .
mkdir -p datasets/SNEMI outputs
docker run --rm --gpus all --ipc=host \
  --volume "$PWD:/workspace:ro" \
  --volume "$PWD/datasets/SNEMI:/workspace/datasets/SNEMI:ro" \
  --volume "$PWD/outputs:/workspace/outputs" \
  pytc:snemi-gpu python scripts/check_install.py --gpu
```

Create both directories before the read-only mount. Give container UID 1000
write access to the output directory. Replace the check command with the
[training or raw inference command](../INSTALLATION.md#gpu-training-and-raw-inference).
For a GCS-based launcher, export the tagged image and its digest once per
dependency revision. Reuse those objects across runs.

```bash
docker image save pytc:snemi-gpu | gzip -1 > pytc-snemi-gpu.tar.gz
sha256sum pytc-snemi-gpu.tar.gz > image.sha256
```

Build the decoder independently on a CPU worker. It reads a CZYX affinity
volume with X, Y, Z as the first three channels under the HDF5 key `main`.
The example uses the destination-stored edges and thresholds in
`tutorials/neuron_snemi/neuron_snemi.yaml`. Give UID 1000 write access to
the directory holding the output.

```bash
docker build -f docker/Dockerfile \
  --target cpu-decode -t pytc:cpu-decode .
docker run --rm --volume "$PWD/outputs:/data" pytc:cpu-decode \
  --input /data/affinities.h5 --output /data/segmentation.h5 \
  --edge-storage destination --ws-high-threshold 0.965 --ws-low-threshold 0.001 \
  --ws-size-threshold 100 --ws-dust-threshold 50 --ws-merge-threshold 0.02 \
  --ws-merge-function max
```

## Host requirements

- Linux x86-64 with an NVIDIA GPU and a compatible NVIDIA driver.
- Docker 23 or newer.
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  configured for Docker.

Verify GPU passthrough before building PyTC:

```bash
docker run --rm --gpus all \
  nvidia/cuda:12.6.3-base-ubuntu22.04 nvidia-smi
```

## Build

Run the build from the repository root, not from `docker/`, so the checked-out
source is included in the image:

```bash
docker build \
  --file docker/Dockerfile \
  --tag pytc:gpu \
  --build-arg PYTC_UID="$(id -u)" \
  --build-arg PYTC_GID="$(id -g)" \
  .
```

The PyTorch base is pinned by version and digest for reproducibility. Override
it only with an official `pytorch/pytorch` image whose Python version satisfies
`pyproject.toml` and whose CUDA version is supported by the host driver:

```bash
docker build \
  --file docker/Dockerfile \
  --tag pytc:gpu \
  --build-arg PYTORCH_IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime \
  .
```

## Verify

```bash
docker run --rm --gpus all pytc:gpu \
  python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'

docker run --rm --gpus all --ipc=host pytc:gpu \
  python scripts/main.py --demo
```

The first command must print `True` for CUDA availability.

## Train with host-mounted data

Mount input data read-only and mount the output directory read-write. Using
`--ipc=host` prevents PyTorch DataLoader workers from exhausting Docker's small
default shared-memory allocation.

```bash
mkdir -p data outputs

docker run --rm \
  --gpus all \
  --ipc=host \
  --volume "$PWD/data:/data:ro" \
  --volume "$PWD/outputs:/workspace/outputs" \
  pytc:gpu \
  python scripts/main.py \
    --config tutorials/mito_lucchi++/mito_lucchi++.yaml \
    --mode train \
    data.train.image=/data/train.h5 \
    data.train.label=/data/label.h5 \
    save_path=/workspace/outputs/run-001 \
    system.num_gpus=1
```

Change the tutorial and data overrides for the target dataset. Use
`system.num_gpus=-1` to make all GPUs passed through by `--gpus` available to
Lightning.

For an interactive shell:

```bash
docker run --rm -it --gpus all --ipc=host \
  --volume "$PWD/data:/data:ro" \
  --volume "$PWD/outputs:/workspace/outputs" \
  pytc:gpu bash
```

## Google Cloud Storage workflow

Attach a user-managed service account to the GPU VM and grant it only the
bucket-level permissions it needs. Do not copy a service-account JSON key into
the image.

For HDF5 and other randomly accessed volumes, stage data on Persistent Disk or
Local SSD before starting the container:

```bash
mkdir -p data outputs
gcloud storage rsync gs://INPUT_BUCKET/TRAINING_DATA ./data --recursive
```

Run training with the bind mounts shown above, then upload the durable outputs:

```bash
gcloud storage rsync ./outputs gs://OUTPUT_BUCKET/TRAINING_RUNS/run-001 --recursive
```

For data that is too large to stage, mount the bucket on the host with Cloud
Storage FUSE and enable file caching, then bind-mount that directory into the
container. Keep the FUSE mount and Google Cloud authentication on the host.

## Publishing for repeated jobs

Tag and push the tested image to Artifact Registry when it will be reused by
multiple VMs or a Vertex AI Custom Job. Do not use a floating `latest` base tag;
update the pinned PyTorch image deliberately and rerun the verification steps.
