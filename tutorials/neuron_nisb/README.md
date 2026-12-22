# NISB tutorials (base)

## Results

NISB *base* test cube (`seed101`, 416 skeletons), from the
[NISB leaderboard](https://structuralneurobiologylab.github.io/nisb/) [1] as of 2026-12-22.

| Method | NERL (%) ↑ | VOI ↓ | Notes |
|---|---:|---:|---|
| [NeuroWeave](https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101) | **64.9** | **1.70** | 1 run, pretrained, additional training data |
| [NeuroWeave-Base](https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101) | 62.5 | 1.83 | 1 run, pretrained |
| **This tutorial**, [`base_banis+.yaml`](base_banis+.yaml) | 59.6 ± 1.1 | 1.91 ± 0.12 | 3 runs, trained from scratch ([checkpoint](https://huggingface.co/pytc/tutorial/tree/main/neuron_nisb)) |
| BANIS-L [1] | 43.0 ± 1.9 | 2.35 ± 0.02 | official baseline |
| BANIS-S [1] | 24.4 ± 1.4 | 3.46 ± 0.05 | official baseline |

The leaderboard reports mean ± 95% confidence interval.

## Overview

The images are synthetic EM at 9 × 9 × 20 nm. Both configs predict six affinity channels with
MedNeXt-L (kernel 3) [2] and decode them with connected components (cc3d).

| Config | Training |
|---|---|
| `base_banis.yaml` | [BANIS](https://github.com/StructuralNeurobiologyLab/banis) recipe, 50k steps |
| `base_banis+.yaml` | adds PerChannelBCE, EMA and label erosion 2, 200k steps |

Both configs are two `_base_` lines plus an experiment name: the model/schedule
recipe comes from the shared, dataset-free `../banis.yaml` / `../banis+.yaml`,
and the NISB data paths and decode-threshold sweep come from `dataset.yaml`.
Change the recipe for every dataset in `../banis*.yaml`; change NISB paths in
`dataset.yaml`.

## Reproduce `base_banis+` (59.6% NERL)

Run the released checkpoint through the val-tuned decode threshold and score
NERL on the `seed101` test split.

### 0. Train the model (optional)

To reproduce the checkpoint from scratch, download the full benchmark dataset
(including `train/`; see step 1), then run the 200k-step seed-42 training
configuration:

```bash
DATA=/path/to/nisb/base
python scripts/main.py --config tutorials/neuron_nisb/base_banis+.yaml \
    --mode train \
    train.data.train.path=$DATA/train/ \
    train.data.val.path=$DATA/val/
```

Checkpoints are written below `outputs/nisb_base_banis+/`.

### 1. Download the benchmark data (val + test only)

Inference needs only `val/seed100` (decode-threshold tuning) and
`test/seed101` (evaluation) — the large `train/` split is **not** required, so
fetch just those two subfolders:

```bash
DATA=/path/to/nisb/base
EP=https://s3.nexus.mpcdf.mpg.de:443
aws s3 sync --endpoint-url $EP --no-sign-request s3://nisb/base/val/  $DATA/val/
aws s3 sync --endpoint-url $EP --no-sign-request s3://nisb/base/test/ $DATA/test/
```

(Drop the `val/`/`test/` suffix — `s3://nisb/base/` — to also pull `train/` for
training from scratch.)

### 2. Download the pretrained checkpoint

```bash
pip install -U huggingface_hub          # provides the `hf` CLI
hf download pytc/tutorial neuron_nisb/base_banis+_seed42.ckpt --local-dir checkpoints
```

### 3. Tune the decode threshold on val, then evaluate on test

A single `tune-test` run grid-sweeps the cc3d threshold on `val/seed100`
(selects `0.66`), applies it to `test/seed101`, decodes, and scores NERL:

```bash
python scripts/main.py --config tutorials/neuron_nisb/base_banis+.yaml \
    --mode tune-test \
    --checkpoint checkpoints/neuron_nisb/base_banis+_seed42.ckpt \
    tune.data.val.path=$DATA/val/seed100/ \
    tune.data.val.skeleton=$DATA/val/seed100/skeleton.pkl \
    test.data.test.path=$DATA/test/seed101/ \
    test.data.test.skeleton=$DATA/test/seed101/skeleton.pkl
```

Expect a val-selected `threshold: 0.66`, then `[seed101] NERL: ~0.596`. Budget
several hours on one GPU + a high-memory node: `tune-test` runs a full-volume
val inference, a 21-point threshold sweep on val, then a test inference + decode.

**Notes**
- Replace `/path/to/nisb/base` in the config or use the path overrides above.
- `--mode tune` alone stops after the val sweep (prints the best threshold);
  `--mode test` alone decodes at the config default (`0.75`). Use `tune-test`
  to chain val-selection into the test decode — the per-step decode threshold is
  **not** settable via a CLI override, so re-tuning is how you change it.
- Decoding is **mask-free by default**. An optional border/background affinity
  mask (`test.decoding.affinity_mask_path`, `border=32px` / `bg≤30`) recovers
  ~0.5 NERL point (60.1% vs 59.6%) but is specific to the `seed101` volume; see
  the comment in `base_banis.yaml` to enable it.

## References

1. Rieger F, et al. *NISB: Neuron Instance Segmentation Benchmark.* 2024. [doi:10.17617/1.r2mm-1h33](https://doi.org/10.17617/1.r2mm-1h33) (benchmark, leaderboard and [BANIS](https://github.com/StructuralNeurobiologyLab/banis) baseline)
2. Roy S, et al. *MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation.* 2023. [arXiv:2303.09975](https://arxiv.org/abs/2303.09975)
