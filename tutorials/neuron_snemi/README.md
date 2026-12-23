# SNEMI3D neuron segmentation

## Results

Adapted Rand error on the SNEMI3D test volume. Lower is better.

| Method | Views averaged | Adapted Rand error |
|---|---:|---:|
| Lee et al. [1] | 16 | **0.02576** |
| **This tutorial**, MedNeXt-S + ABISS + R6 | 16 | [0.02730](https://github.com/PytorchConnectomics/pytc-bench/blob/5648fc9a6130a7373943ee6ee894ea44840d46c4/README.md#recorded-snemi3d-result-2026-12-19) |
| Lee et al. [1] | 1 | 0.03332 |
| **This tutorial**, MedNeXt-S + ABISS + R6 | 1 | 0.03778 |
| Human estimate, reported in [1] | – | 0.05998 |
| DeepEM3D (DIVE) [2], reported in [1] | 16 × 3 models | 0.06015 |

Our configuration was selected from several that were tested on this volume, so its score is
retrospective. We scored the challenge crop `[25:75, 97:928, 97:928]` ourselves; the other rows
are leaderboard scores published in [1].

## Overview

Use [neuron_snemi.yaml](neuron_snemi.yaml) to train MedNeXt-S XY E1 or
test the [released EMA checkpoint and ONNX model](https://huggingface.co/pytc/tutorial/tree/0172b92c42cefcc5519ca9b67abc2c2f4420b68b/neuron_snemi).
The model predicts which voxels belong to the same neuron. ABISS groups
them into segments, then two R6 passes reconnect fragments.

| Stage | What to expect |
|---|---|
| Data | `datasets/SNEMI/` contains `train-input.tif`, `train-labels.tif`, `test-input.tif` and `test-labels.h5`. |
| Training | Two CUDA GPUs, 20 patches of 32 × 160 × 160 voxels per GPU, 80 epochs × 200 updates. The run uses all 100 training sections. |
| Testing | One CUDA GPU and about 45 GB of host RAM in the reference run. Use the step 16,000 EMA checkpoint to compare with the recorded result. |

Follow the [GPU installation guide](../../INSTALLATION.md#gpu-training-and-raw-inference)
for prerequisites. Complete setup and download the data, then choose **A or B**.
Both paths use the same decoder and evaluator.

<!-- Begin steps from scripts/tutorial.py -->

## Set up SNEMI3D on a GPU

Run from the repository root. If you already have PyTC with MedNeXt, activate that environment and run the last two commands to install pytc-bench 0.2.0 and check the GPU.

```bash
python install.py --install-type gpu --env-name pytc-gpu
conda activate pytc-gpu
python -m pip install --upgrade "pytc-bench @ git+https://github.com/PytorchConnectomics/pytc-bench@6785119ec38d8ee652c443af9da96ea822eff1aa"
python scripts/check_install.py --gpu
```

## Get the SNEMI3D data

The downloader extracts the public archive under `datasets/`.

```bash
python scripts/validate_tutorial_configs.py --glob 'tutorials/neuron_snemi/neuron_snemi.yaml'
python scripts/download_data.py snemi
```

## Option A — download the SNEMI3D checkpoint

For testing without training, download the checkpoint and confirm the checksum prints `OK`.

```bash
mkdir -p outputs/pretrained
curl -fL 'https://huggingface.co/pytc/tutorial/resolve/0172b92c42cefcc5519ca9b67abc2c2f4420b68b/neuron_snemi/neuron_snemi.ckpt' \
  -o outputs/pretrained/neuron_snemi.ckpt
echo 'd39b20cb7867d6bd3c3c00d757bd063c784bfb618ba47036d13cec36dc49d903  outputs/pretrained/neuron_snemi.ckpt' | sha256sum -c -
```

## Option B — train on SNEMI3D from scratch

Training saves `outputs/neuron_snemi/<timestamp>/checkpoints/last.ckpt`. To test your model, use that file as `--checkpoint` in the test command.

```bash
python scripts/main.py --config tutorials/neuron_snemi/neuron_snemi.yaml --mode train
```

## Build ABISS once

Install CMake, a C++20 compiler, OpenMP, TBB and the Boost iostreams and system libraries first.

```bash
git clone https://github.com/PytorchConnectomics/abiss.git
git -C abiss checkout 4f484fce8698735b5b7ffb0c64cc7b65baa8f3c4
cmake -S abiss -B abiss/build -DCMAKE_BUILD_TYPE=Release \
  -DEXTRACT_SIZE=ON -DCMAKE_DISABLE_FIND_PACKAGE_absl=TRUE
cmake --build abiss/build --target ws acme agg -j 3
```

## Predict and segment

Use a fresh output directory. This runner combines 16 views per window, runs ABISS at 0.20 and applies two R6 merge passes. It reads only the test image.

```bash
python scripts/reproduce_snemi.py \
  --config tutorials/neuron_snemi/neuron_snemi.yaml \
  --checkpoint outputs/pretrained/neuron_snemi.ckpt \
  --abiss-build abiss/build --output-dir outputs/snemi-xy
```

## Score the fixed segmentation

For a retrospective comparison, give `pytc-bench` the final prediction and reference. It reports adapted Rand error, precision, recall and both file hashes. Choose a new JSON path for each comparison.

```bash
pytc-bench compare snemi \
  --pred outputs/snemi-xy/test-input.h5 \
  --reference datasets/SNEMI/test-labels.h5 \
  --out outputs/snemi-xy/metrics.json
```

To [use a coding agent](../README.md#print-a-command-or-an-agent-prompt), print a prompt with `python scripts/tutorial.py snemi test --prompt`.

<!-- End tutorial steps -->

## Check the outputs

- `outputs/snemi-xy/affinities.h5` stores six probability maps. To retry
  decoding, pass `--affinities outputs/snemi-xy/affinities.h5` in place of
  `--config` and `--checkpoint` and choose a fresh output directory.
- `outputs/snemi-xy/test-input.h5` stores the final segmentation in `main`
  (ZYX). The 16-view reference run produced 1,976 nonzero segments (0.027302
  adapted Rand error); passing `--views 1` produced 1,734 nonzero segments
  (0.037776 adapted Rand error, 0.957542 precision, 0.966953 recall).
- `outputs/snemi-xy/metrics.json` records the comparison on the
  `[25:75, 97:928, 97:928]` crop. Keep the reference out of model selection.
  For an official challenge submission, follow the
  [pytc-bench submission instructions](https://github.com/PytorchConnectomics/pytc-bench#snemi).
- Pass `--views 1` to `scripts/reproduce_snemi.py` for single-view inference,
  or `--tta-activation {before_tta,after_tta,none}` (matching
  `inference.test_time_augmentation.activation_mode`) to control whether
  sigmoid runs per view before TTA (default), once after TTA logit averaging,
  or is skipped when a network already applies sigmoid.

See the [method and ONNX notes](https://pytorchconnectomics.github.io/pytorch_connectomics/tutorials/neuron/snemi3d.html)
for the window normalization, affinity stitching and sigmoid ONNX format.

## References

1. Lee K, Zung J, Li P, Jain V, Seung HS. *Superhuman Accuracy on the SNEMI3D Connectomics Challenge.* 2017. [arXiv:1706.00120](https://arxiv.org/abs/1706.00120)
2. Zeng T, Wu B, Ji S. *DeepEM3D: approaching human-level performance on 3D anisotropic EM image segmentation.* Bioinformatics 33(16), 2017. [doi:10.1093/bioinformatics/btx188](https://doi.org/10.1093/bioinformatics/btx188)
3. Kasthuri N, et al. *Saturated Reconstruction of a Volume of Neocortex.* Cell 162(3), 2015. [doi:10.1016/j.cell.2015.06.054](https://doi.org/10.1016/j.cell.2015.06.054) (source of the SNEMI3D volume)
4. Roy S, et al. *MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation.* 2023. [arXiv:2303.09975](https://arxiv.org/abs/2303.09975)
5. Lu R, Zlateski A, Seung HS. *Large-scale image segmentation based on distributed clustering algorithms.* 2021. [arXiv:2106.10795](https://arxiv.org/abs/2106.10795) (ABISS)
