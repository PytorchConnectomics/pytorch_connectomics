# EMNeuron neuron segmentation

## Results

Adapted Rand error / variation of information on the three SegNeuron evaluation volumes from
sources outside the training data. Lower is better, and **bold** marks the best in each row.

| Volume | SegNeuron [1] | Superhuman U-Net [2], pretrained and reported in [1] | Ours, ABISS only | Ours, ABISS + PyTC agglomeration |
|---|---|---|---|---|
| Harris | 0.1170 / 1.0221 | 0.0934 / 0.8314 | 0.0869 / 0.9371 | **0.0826** / **0.8145** |
| Ionsem | **0.1022** / **0.8655** | 0.1295 / 0.9674 | 0.1174 / 1.0246 | 0.1086 / 0.9600 |
| MicronsB | 0.1531 / 0.7719 | 0.1647 / 0.8479 | 0.0959 / 0.6050 | **0.0934** / **0.5591** |
| Mean | 0.1241 / 0.8865 | 0.1292 / 0.8822 | 0.1001 / 0.8556 | **0.0949** / **0.7779** |

The *ABISS only* settings were fixed before these volumes were scored, so 0.1001 is the
benchmark result. The agglomeration steps were designed after their errors had been
examined, with thresholds set on the tuning chunks. Treat 0.0949 as a retrospective
result until it is confirmed on new volumes. Ionsem is still worse than SegNeuron.
All columns use the paper's metric convention.

## Overview

Use [neuron_segneuron.yaml](neuron_segneuron.yaml) to segment neurons in a new EM
volume with the [released EMA checkpoint](https://huggingface.co/pytc/tutorial/tree/fdd1539749ab4f68da2e78382d5c5ad4971b2638/neuron_segneuron)
or to train the model. It learned from [EMNeuron](https://huggingface.co/datasets/yanchaoz/EMNeuron),
the ten labeled EM sources of [SegNeuron](https://github.com/yanchaoz/SegNeuron) (MICCAI 2024).
Retino2D-MedNeXt-L normalizes the contrast of each section, then predicts which voxels
belong to the same neuron. ABISS groups them into segments and PyTC agglomeration
joins the fragments.

| Stage | What to expect |
|---|---|
| Data | `datasets/EMNeuron/` contains `train/` (308 chunks), `tune/` (10 chunks, one per source) and `val/` (SegNeuron's 8 evaluation volumes). |
| Training | Two CUDA GPUs, 8 patches of 32 × 128 × 128 voxels per GPU, 200,000 steps. The reference run took 25 hours. |
| Testing | One CUDA GPU for prediction. Decoding runs on the CPU. |

Follow the [GPU installation guide](../../INSTALLATION.md#gpu-training-and-raw-inference)
for prerequisites. Complete setup, then choose **A or B**. Both paths use the same decoder.

<!-- Begin steps from scripts/tutorial.py -->

## Set up EMNeuron on a GPU

Run from the repository root. If you already have PyTC with MedNeXt, activate that environment and run the last two commands to install pytc-bench 0.2.0 and check the GPU.

```bash
python install.py --install-type gpu --env-name pytc-gpu
conda activate pytc-gpu
python -m pip install --upgrade "pytc-bench @ git+https://github.com/PytorchConnectomics/pytc-bench@6785119ec38d8ee652c443af9da96ea822eff1aa"
python scripts/check_install.py --gpu
```

## Get the EMNeuron data

The download has two RAR archives, about 11 GB extracted, so install `unrar` first. The converter writes `train/`, `tune/` and `val/` under `datasets/EMNeuron/`. Skip this step to segment your own volume.

```bash
hf download yanchaoz/EMNeuron --repo-type dataset \
  --revision 62df92b933550cc2a5d3849fe8543191c356f2d4 --local-dir datasets/EMNeuron_raw
(cd datasets/EMNeuron_raw && unrar x labeled.rar && unrar x valid.rar)
python scripts/prepare_emneuron.py --src datasets/EMNeuron_raw --out datasets/EMNeuron
```

## Option A — download the EMNeuron checkpoint

For testing without training, download the checkpoint and confirm the checksum prints `OK`.

```bash
mkdir -p outputs/pretrained
curl -fL 'https://huggingface.co/pytc/tutorial/resolve/fdd1539749ab4f68da2e78382d5c5ad4971b2638/neuron_segneuron/neuron_segneuron.ckpt' \
  -o outputs/pretrained/neuron_segneuron.ckpt
echo 'fedaf36f77921eabc266c039bbf26f00ffde8fde42e4efe7bc1e495701c9ffda  outputs/pretrained/neuron_segneuron.ckpt' | sha256sum -c -
```

## Option B — train on EMNeuron from scratch

Training saves `outputs/neuron_segneuron/<timestamp>/checkpoints/step=00200000.ckpt`. To test your model, use that file as `--checkpoint` in the test command.

```bash
python scripts/main.py --config tutorials/neuron_segneuron/neuron_segneuron.yaml --mode train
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

Use a fresh output directory. Pass one or more uint8 ZYX volumes with dark membranes, at about 6–9 nm in x and y and 8–50 nm in z. The runner averages 16 views, then runs ABISS and PyTC agglomeration. It reads only the images.

```bash
python scripts/segment_emneuron.py \
  datasets/EMNeuron/val/{Harris,Ionsem,MicronsB}_img.h5 \
  --config tutorials/neuron_segneuron/neuron_segneuron.yaml \
  --checkpoint outputs/pretrained/neuron_segneuron.ckpt \
  --abiss-home abiss --output-dir outputs/emneuron
```

## Score the fixed segmentation

The scorer reports adapted Rand error and variation of information as SegNeuron computes them (`vi_old` uses the paper's normalization).

```bash
for v in Harris Ionsem MicronsB; do
  python scripts/evaluate_emneuron.py --volume $v \
    --seg outputs/emneuron/${v}_seg.h5 \
    --gt datasets/EMNeuron_raw/valid/OutofDistribution/$v/label.tif \
    --out outputs/emneuron/scores.tsv
done
```

To [use a coding agent](../README.md#print-a-command-or-an-agent-prompt), print a prompt with `python scripts/tutorial.py emneuron test --prompt`.

<!-- End tutorial steps -->

## Check the outputs

- `outputs/emneuron/<name>_seg.h5` stores the segmentation in `main` (ZYX). The
  reference run produced 14,493 segments for Harris, 47,383 for Ionsem and 14,789
  for MicronsB.
- `outputs/emneuron/<name>_aff.h5` stores the X, Y and Z affinities. To retry
  decoding, pass these files with `--from-affinities` in place of `--checkpoint`
  and choose a fresh output directory.
- If neurons merge on your volume, raise the `threshold` of `agglomerate_guarded`
  in the YAML (0.4). Lower it if they split.

## Fine-tune on your own volumes

[finetune.yaml](finetune.yaml) starts from the released weights. Download them with option A,
then put pairs of `<name>_img.h5` (uint8 EM, ZYX, dark membranes) and `<name>_seg.h5` (one ID
per neuron, 0 for background, -1 to ignore) in a training and a validation folder.

```bash
python scripts/main.py --config tutorials/neuron_segneuron/finetune.yaml --mode train \
  train.data.train.path=/path/to/train train.data.val.path=/path/to/val
```

Training stops at once if the weights do not match the network. The learning rate and the
20,000 steps are starting points, not tuned values. To segment with the result, pass
`outputs/neuron_segneuron_finetune/<timestamp>/checkpoints/last.ckpt` as `--checkpoint` in
[Predict and segment](#predict-and-segment).

## ONNX network

`neuron_segneuron.onnx` in the same Hugging Face folder holds the network only. It takes
uint8 EM divided by 255, as float32 `image` patches of shape `[N, 1, 32, 128, 128]`, and
returns raw `logits` of shape `[N, 6, 32, 128, 128]`. Apply sigmoid. Channels 0–2 are the
X, Y and Z affinities that the decoder uses. Window stitching, view averaging and decoding
run outside the graph.

## References

1. Zhang Y, Guo J, Zhai H, Liu J, Han H. *SegNeuron: 3D Neuron Instance Segmentation in Any EM Volume with a Generalist Model.* MICCAI 2024. [doi:10.1007/978-3-031-72111-3_55](https://doi.org/10.1007/978-3-031-72111-3_55)
2. Lee K, Zung J, Li P, Jain V, Seung HS. *Superhuman Accuracy on the SNEMI3D Connectomics Challenge.* 2017. [arXiv:1706.00120](https://arxiv.org/abs/1706.00120)
3. Roy S, et al. *MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation.* 2023. [arXiv:2303.09975](https://arxiv.org/abs/2303.09975)
4. Lu R, Zlateski A, Seung HS. *Large-scale image segmentation based on distributed clustering algorithms.* 2021. [arXiv:2106.10795](https://arxiv.org/abs/2106.10795) (ABISS)
