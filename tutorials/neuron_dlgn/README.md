# Mouse dLGN: decode an affinity prediction with ABISS and tune it without ground truth

## Results

**Reviewed tuning crops.** The supplied 20k-step checkpoint reaches a mean nERL of **0.71818**
over eight crops at `t=0.6`, with zero sampled background. The threshold was chosen on these
same crops. [Reproduce this score](#reproduce-the-20k-checkpoint-evaluation-on-the-dlgn-tuning-crops).

**Without ground truth.** Merge and split proxies for two Kuan lab affinity versions on the
[quick-start box](#quick-start). [How to read them](#choosing-thresholds-without-ground-truth).

`v4` (`.../morgan/aff`) and `midaff` (`.../morgan/aff_midaff_o2_15`), the full default sweep,
scored by `evaluate`. A few rows (suspicious volume in µm³; continuity at radius 0.2-0.35 /
0.35-0.5 / 0.5-1 µm):

| affinity | ws high | t | segments | suspicious n / µm³ | good axons | continuity |
|---|---|---|---|---|---|---|
| v4 | 0.99 | 0.3 | 10234 | 218 / 110.39 | 69 | 0.705 / 0.918 / 1.000 |
| v4 | 0.99 | 0.4 | 9157 | 247 / 119.11 | 70 | 0.709 / 0.926 / 1.000 |
| v4 | 0.999 | 0.5 | 7619 | 357 / 182.75 | 51 | 0.665 / 0.939 / 1.000 |
| midaff | 0.999 | 0.3 | 18326 | 305 / 123.32 | 24 | 0.496 / 0.650 / 0.838 |
| midaff | 0.999 | 0.5 | 14730 | 285 / 160.85 | 39 | 0.614 / 0.772 / 0.837 |

v4 at ws high 0.99, t 0.3 had the fewest merge signs of all 20 settings and continuity at or
above its 0.999 / 0.5 setting for processes of radius 0.2 µm and up; it was chosen and is
published at `gs://yale-dlgn/c20_x09_y10_z07/seg_v4_h0.99_t0.3`. midaff got no better from ws
high 0.99 (its largest segment grew from 13.05 to 22.77 µm³). These rows come from the lab's
run of the same decoder. This script reproduces them: on the quick-start box, `seg_h0.99_t0.3.h5`
and `seg_h0.99_t0.5.h5` have the same partition and background, voxel for voxel, as that run's
files, and `evaluate` gives the same numbers (10234 segments, 218 suspicious, 110.39 µm³ at t 0.3;
7327, 318, 178.67 µm³ at t 0.5).

No prior-art scores are listed, because these crops and proxies are specific to this guide. The
volume is from Morgan and Lichtman [1] and the watershed is ABISS [2].

## Overview

Turn a precomputed affinity layer of the Morgan et al. (2020) mouse LGN volume
([BossDB `morgan2020/lgn`](https://bossdb.org/project/morgan2020)) into a neuron segmentation,
sweep the decoder thresholds, score each result with PyTC's no-ground-truth morphology metric,
and publish the setting you choose as a neuroglancer layer.

Everything runs on CPU in one script, [`decode_aff.py`](decode_aff.py):

| step | does | writes |
|---|---|---|
| `fetch` | reads a box of the affinity layer (3 channels, uint8) and, with `--em`, the EM | `aff.h5`, `em.h5`, `box.json` |
| `decode` | ABISS watershed fragments, PyTC mean-affinity agglomeration at each threshold, small-segment clean-up | `frag_h<H>.h5`, `seg_h<H>_t<t>.h5`, `decode.json` |
| `evaluate` | PyTC morphology analysis of every `seg_*.h5`; one table of merge and split proxies | `eval/`, `sweep.json`, `$OUT/sweep.md` |
| `publish` | one segmentation -> precomputed layer at the box's position | the layer |

## Install

The `pytc` environment (see the top-level README) plus `cloud-volume` and a built
checkout of the PytorchConnectomics [ABISS fork](https://github.com/PytorchConnectomics/abiss)
(`build/ws` inside it). The reference decodes were made with this fork at `4f484fc`. Use
it to reproduce them. A replay with seung-lab/abiss produced more fragments and a lower score.

```bash
conda activate pytc
pip install cloud-volume
git clone https://github.com/PytorchConnectomics/abiss && cd abiss
git checkout 4f484fce8698735b5b7ffb0c64cc7b65baa8f3c4
mkdir build && cd build && cmake .. && make && cd ../..
export ABISS_HOME=$(realpath abiss)       # or pass --abiss-home to decode
```

Run the script from this directory inside the PyTC checkout, or set `PYTC_ROOT` to the checkout.

## Quick start

The box below is the 20 µm chunk `x09_y10_z07`'s overlap with the SegNeuron8 centre crop:
1024 x 1024 x 288 voxels at 8 x 8 x 30 nm (8.2 x 8.2 x 8.6 µm). The coordinates are given at
4 x 4 x 30 nm, as neuroglancer shows them, and converted by `--bbox-resolution`.

```bash
AFF=precomputed://https://neuroglancer.kuanlab.yale.edu/data/marmoset/morgan/aff   # your layer
OUT=runs/dlgn_v4

python decode_aff.py fetch --aff $AFF --bbox 84992 69120 4800 87040 71168 5088 \
    --bbox-resolution 4 4 30 --em --out $OUT
python decode_aff.py decode --out $OUT          # ws high 0.99, 0.999 x t 0.3 ... 0.7 = 10 segs
python decode_aff.py evaluate --out $OUT        # prints $OUT/sweep.md
python decode_aff.py publish --out $OUT --seg seg_h0.99_t0.3.h5 \
    --layer gs://YOUR_BUCKET/dlgn/seg_v4_h0.99_t0.3
```

On one BC CPU node (8 cores), `fetch` plus `decode --ws-high 0.99 --thresholds 0.3,0.5` took
10 min and peaked at 36 GB; `evaluate` takes about 2.5-3 min per segmentation. The full default
sweep (10 segmentations) plus `evaluate` took about one hour per affinity layer. Ask for 96 GB.

## Your affinity layer

`fetch` expects:

- **3 channels, uint8**, 255 = affinity 1.0, readable by CloudVolume at the requested
  `--resolution` (default 8 8 30).
- **Channel order** given by `--channel-order` (default `zyx`: channel 0 is the z affinity).
  `fetch` reorders to x, y, z for ABISS.
- **Edge storage "destination"**: the value at voxel *i* is the affinity between *i* and its
  -1 neighbour along that axis (offsets -1, -1, -1). This is ABISS's convention and the one the
  Kuan lab layers above are assumed to follow. A model trained with PyTC's `banis` target
  stores the edge at the other end (*i* to *i* + 1) and needs a one-voxel shift first.

The whole box is held in memory; a 2048² x 288 box needs about four times the memory of the
quick-start box.

## Choosing thresholds without ground truth

`decode` has two knobs:

- **`--ws-high`**: the ABISS watershed's high threshold. Affinities above it are treated as
  certainly inside one object when seeding the fragments; a lower value gives fewer, larger
  fragments.
- **`--thresholds`** `t`: mean-affinity agglomeration (`agglomerate_mean_affinity`) merges
  neighbouring fragments while their mean boundary affinity is above `1 - t`, re-scoring edges
  after every merge. Higher `t` merges more.

The low watershed threshold (0.001), the fragment size (1000 voxels merged at mean affinity
0.05) and the final minimum segment size (`--crumb 1000`) are fixed. Keep the low threshold tiny:
agglomeration skips label 0, so voxels the watershed leaves at 0 stay unlabelled.

`evaluate` reports, per segmentation:

- **Merge proxy**: how many segments PyTC flags `suspicious_geometry` (more than one significant
  component, or a multistrand profile) and their total volume. Lower is better.
- **Split proxy**: length-weighted continuity per radius bin (how much of a process's length a
  single segment covers; 1 = whole). Higher is better.
- **front**: `*` on rows where no other row has both less suspicious volume and higher mean
  continuity.

The script does not pick. Open the rows on the front in neuroglancer and choose. Both proxies
can be fooled: two axons merged end to end can look like one clean axon, and a box tuned this
way is a development set, so its numbers are optimistic. To compare two models, run the same
sweep on each and compare each one's best row.

## Reproduce the 20k checkpoint evaluation on the dLGN tuning crops

The eight shared tuning crops have ZYX shape `(128, 512, 512)` at 8×8×30 nm in XYZ.
In the shared `tune_crops/` folder, `tNN/em.h5` is the crop image, `tNN/crop.json` gives its
absolute voxel bounds, and `gt_reviewed_v1/tNN/skeleton.pkl` is the reviewed reference.
The checkpoint is `models/snft_8nm_20k.ckpt`. The ready-to-score decode directory is
`decoding_8nm/step_020000/`.

### Score the supplied decodes

Run from the PyTC checkout in its configured environment. Install the pinned optional ERL
evaluator if needed.

```bash
pip install 'git+https://github.com/PytorchConnectomics/em_erl.git@b1504f2c3edbece34efc417c395432692d54e14d'
T=/path/to/tune_crops
python tutorials/neuron_dlgn/score_tune_crops.py \
  --gt "$T/gt_reviewed_v1" --decodes "$T/decoding_8nm/step_020000" \
  --merge-threshold 3 --out runs/dlgn_20k/evaluation_mt3.json
```

A predicted segment counts as merged when it contains at least three sampled vertices from
each of two distinct biological cells. ERL still measures runs within connected skeleton
pieces. The win criterion is highest mean nERL over the eight crops, with at most 1% of GT
vertices on background in every crop. The same `h=0.999` sweep from `t=0.3` to `t=0.7`
is scored for each model. The supplied 20k decode peaks at **0.71818** at **`t=0.6`** with
zero sampled background. The score applies to the reviewed subset of the sparse tracing.

### Regenerate affinities and decodes

For the original inference and decode implementation, use PyTC commit
`1598f3a19f89f9ffd95bd5f063534959cb026a5d` in a separate checkout with its dependencies,
a GPU, and the ABISS fork build at `4f484fc` described above. The first block runs in that checkout.
Use the updated tutorial checkout for scoring.

```bash
T=/path/to/tune_crops
RUN="$(realpath -m runs/dlgn_20k_replay)"
export ABISS_HOME=/path/to/abiss
mkdir -p "$RUN/input"
for c in t01 t02 t03 t04 t05 t06 t07 t08; do
  ln -s "$T/$c/em.h5" "$RUN/input/${c}_img.h5"
done
(cd tutorials/neuron_segneuron && TTA=0 GPUS=1 DECODER=abiss MERGE=0.6 bash predict.sh \
  "$T/models/snft_8nm_20k.ckpt" "$RUN/input" "$RUN/pred")

for c in t01 t02 t03 t04 t05 t06 t07 t08; do
  read -r -a bbox <<< "$(python -c 'import json,sys; b=json.load(open(sys.argv[1]))["bbox_8nm"]; print(*(lo for lo,hi in b), *(hi for lo,hi in b))' "$T/$c/crop.json")"
  python tutorials/neuron_dlgn/decode_aff.py fetch --aff "$RUN/pred/${c}_aff.h5" \
    --channel-order xyz --bbox "${bbox[@]}" --out "$RUN/sweep/$c"
  python tutorials/neuron_dlgn/decode_aff.py decode --out "$RUN/sweep/$c" \
    --ws-high 0.999 --thresholds 0.3,0.4,0.5,0.6,0.7
done
```

From the updated PyTC checkout, set `RUN` to that same output path and rerun the score command
with `--decodes "$RUN/sweep"`. The sweep uses the XYZ destination-stored affinities emitted
by that commit's `predict.sh`. Its `*_seg.h5` files are a separate ABISS decode.

## References

1. Morgan JL, Lichtman JW. *An Individual Interneuron Participates in Many Kinds of Inhibition and Innervates Much of the Mouse Visual Thalamus.* Neuron 106(3), 2020. [doi:10.1016/j.neuron.2020.02.001](https://doi.org/10.1016/j.neuron.2020.02.001) (EM volume)
2. Lu R, Zlateski A, Seung HS. *Large-scale image segmentation based on distributed clustering algorithms.* 2021. [arXiv:2106.10795](https://arxiv.org/abs/2106.10795) (ABISS)
