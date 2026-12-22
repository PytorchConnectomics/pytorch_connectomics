# EMNeuron neuron segmentation

Use [neuron_segneuron.yaml](neuron_segneuron.yaml) to segment neurons in a new EM
volume with the [released EMA checkpoint](https://huggingface.co/pytc/tutorial/tree/0379195c0584c49f0183371cb55167acb6c4cad0/neuron_segneuron)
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
| Result | 0.0949 mean adapted Rand error on the three volumes from sources outside the training data, against 0.1241 for SegNeuron. See [the results](#results) for how this decoder was chosen. |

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
curl -fL 'https://huggingface.co/pytc/tutorial/resolve/0379195c0584c49f0183371cb55167acb6c4cad0/neuron_segneuron/neuron_segneuron.ckpt' \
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

## Results

Adapted Rand error / variation of information in the SegNeuron paper's convention.
Lower is better, and **bold** marks the best in each row.

| Volume | SegNeuron | ABISS only | ABISS + PyTC agglomeration |
|---|---|---|---|
| Harris | 0.1170 / 1.0221 | 0.0869 / 0.9371 | **0.0826** / **0.8145** |
| Ionsem | **0.1022** / **0.8655** | 0.1174 / 1.0246 | 0.1086 / 0.9600 |
| MicronsB | 0.1531 / 0.7719 | 0.0959 / 0.6050 | **0.0934** / **0.5591** |
| Mean | 0.1241 / 0.8865 | 0.1001 / 0.8556 | **0.0949** / **0.7779** |

The *ABISS only* settings were fixed before these volumes were scored, so 0.1001 is the
benchmark result. The agglomeration steps were designed after their errors had been
examined, with thresholds set on the tuning chunks. Treat 0.0949 as a retrospective
result until it is confirmed on new volumes. Ionsem is still worse than SegNeuron.

## Earlier BANIS+ model

`banis_emneuron_200k.ckpt` stays available, and [predict.sh](predict.sh) and
[finetune.sh](finetune.sh) still use it with [banis+.yaml](banis+.yaml). See the
[earlier guide](https://github.com/PytorchConnectomics/pytorch_connectomics/blob/414d28c2/tutorials/neuron_segneuron/README.md)
for its commands and results.
