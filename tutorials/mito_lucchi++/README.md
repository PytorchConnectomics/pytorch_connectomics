# Lucchi++ mitochondria segmentation

## Results

Foreground Jaccard (intersection over union) on the Lucchi++ test volume. Higher is better.

| Method | Jaccard |
|---|---:|
| **This tutorial**, 3D MedNeXt-S, 8 views | **0.935** |
| 3D Residual U-Net [1], best run (mean ± SD over runs) | 0.926 (0.919 ± 0.005) |
| 2D U-Net + Z-filtering [2] | 0.900 |
| 2D U-Net [2] | 0.888 |

Our score is one released checkpoint, so compare it with the best run in [1]. Shifting the
reference labels by one pixel gives only 0.898 (dilated) or 0.919 (eroded) [1], so small
differences near the top may reflect label precision.

## Overview

[mito_lucchi++.yaml](mito_lucchi++.yaml) trains a 3D MedNeXt-S to predict
mitochondria in 5 nm isotropic electron microscopy images. The test command
reports Jaccard (intersection over union) for the foreground mask.

| Stage | What to expect |
|---|---|
| Data | `datasets/lucchi++/` contains `train_im.h5`, `train_mito.h5`, `test_im.h5` and `test_mito.h5`. |
| Training | All visible GPUs, four 112³ patches per GPU, 150 epochs × 1,000 steps. |
| Testing | The [released model](https://huggingface.co/pytc/tutorial/tree/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/mito_lucchi%2B%2B) is a step 49,000 checkpoint. A new full training run will produce different weights. |

Check the [GPU prerequisites](../../INSTALLATION.md#gpu-training-and-raw-inference),
then set up PyTC, get the data and choose **A or B**.

<!-- Begin steps from scripts/tutorial.py -->

## Set up Lucchi++ on a GPU

Run from the repository root. If you already have PyTC with MedNeXt, activate that environment and run the last two commands to install pytc-bench 0.2.0 and check the GPU.

```bash
python install.py --install-type gpu --env-name pytc-gpu
conda activate pytc-gpu
python -m pip install --upgrade "pytc-bench @ git+https://github.com/PytorchConnectomics/pytc-bench@6785119ec38d8ee652c443af9da96ea822eff1aa"
python scripts/check_install.py --gpu
```

## Get the Lucchi++ data

The downloader extracts the public archive under `datasets/`.

```bash
python scripts/validate_tutorial_configs.py --glob 'tutorials/mito_lucchi++/mito_lucchi++.yaml'
python scripts/download_data.py lucchi++
```

## Option A — download the Lucchi++ checkpoint

For testing without training, download the checkpoint and confirm the checksum prints `OK`.

```bash
mkdir -p outputs/pretrained
curl -fL 'https://huggingface.co/pytc/tutorial/resolve/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/mito_lucchi%2B%2B/mednext-S_jaccard0.935.ckpt' \
  -o outputs/pretrained/mito_lucchi++.ckpt
echo '1bcaf85ed79e9becf21bfba255d1777e74513c3ee08eac6ea30eae7aa7d9a2dd  outputs/pretrained/mito_lucchi++.ckpt' | sha256sum -c -
```

## Option B — train on Lucchi++ from scratch

Training saves `outputs/mito_lucchi++/<timestamp>/checkpoints/last.ckpt`. To test your model, use that file as `--checkpoint` in the test command.

```bash
python scripts/main.py --config tutorials/mito_lucchi++/mito_lucchi++.yaml --mode train
```

## Test the model

PyTC runs the configured inference and evaluation stages. See the printed output directory for results.

```bash
python scripts/main.py --config tutorials/mito_lucchi++/mito_lucchi++.yaml \
  --mode test --checkpoint outputs/pretrained/mito_lucchi++.ckpt
```

To [use a coding agent](../README.md#print-a-command-or-an-agent-prompt), print a prompt with `python scripts/tutorial.py lucchi++ test --prompt`.

<!-- End tutorial steps -->

## Check the outputs

The test command averages eight flipped views and compares the prediction
with `test_mito.h5`. Look for `test_jaccard` in the terminal and
`test_im/eval_prediction_x8.txt` in the printed test directory. A local
`last.ckpt` puts the results in `test_last/` inside its training run.

See the [Lucchi++ method notes](https://pytorchconnectomics.github.io/pytorch_connectomics/tutorials/mito/lucchi.html)
for the dataset source, archive checksum, optimizer, GPU overrides and
monitoring commands.

## References

1. Franco-Barranco D, Muñoz-Barrutia A, Arganda-Carreras I. *Stable Deep Neural Network Architectures for Mitochondria Segmentation on Electron Microscopy Volumes.* Neuroinformatics 20(2), 2021. [doi:10.1007/s12021-021-09556-1](https://doi.org/10.1007/s12021-021-09556-1)
2. Casser V, Kang K, Pfister H, Haehn D. *Fast Mitochondria Detection for Connectomics.* MIDL 2020. [PMLR 121](https://proceedings.mlr.press/v121/casser20a.html) (Lucchi++ labels)
3. Lucchi A, Smith K, Achanta R, Knott G, Fua P. *Supervoxel-Based Segmentation of Mitochondria in EM Image Stacks With Learned Shape Features.* IEEE TMI 31(2), 2012. [doi:10.1109/TMI.2011.2171705](https://doi.org/10.1109/TMI.2011.2171705) (original images)
4. Roy S, et al. *MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation.* 2023. [arXiv:2303.09975](https://arxiv.org/abs/2303.09975)
