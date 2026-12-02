# Marmoset dLGN: decode an affinity prediction with ABISS and tune it without ground truth

Turn a precomputed affinity layer of the Morgan et al. (2020) marmoset LGN volume
([BossDB `morgan2020/lgn`](https://bossdb.org/project/morgan2020)) into a neuron segmentation,
sweep the decoder thresholds, score each result with PyTC's no-ground-truth morphology metric,
and publish the setting you choose as a neuroglancer layer.

Everything runs on CPU in one script, [`decode_aff.py`](decode_aff.py):

| step | does | writes |
|---|---|---|
| `fetch` | reads a box of the affinity layer (3 channels, uint8) and, with `--em`, the EM | `aff.h5`, `em.h5`, `box.json` |
| `decode` | ABISS watershed fragments, waterz mean-affinity agglomeration at each threshold, small-segment clean-up | `frag_h<H>.h5`, `seg_h<H>_t<t>.h5`, `decode.json` |
| `evaluate` | PyTC morphology analysis of every `seg_*.h5`; one table of merge and split proxies | `eval/`, `sweep.json`, `sweep.md` |
| `publish` | one segmentation -> precomputed layer at the box's position | the layer |

## Install

The `pytc` environment (see the top-level README) plus `waterz`, `cloud-volume` and a built
[ABISS](https://github.com/seung-lab/abiss) checkout (`build/ws` inside it):

```bash
conda activate pytc
pip install waterz cloud-volume
export ABISS_HOME=/path/to/abiss          # or pass --abiss-home to decode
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
python decode_aff.py evaluate --out $OUT        # prints sweep.md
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
- **`--thresholds`** `t`: waterz merges neighbouring fragments while their mean boundary
  affinity is above `1 - t`, re-scoring edges after every merge. Higher `t` merges more.

The low watershed threshold (0.001), the fragment size (1000 voxels merged at mean affinity
0.05) and the final minimum segment size (`--crumb 1000`) are fixed. Keep the low threshold tiny:
waterz's region graph skips label 0, so voxels the watershed leaves at 0 stay unlabelled.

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

## Example: two Kuan lab affinity versions on the quick-start box

`v4` (`.../morgan/aff`) and `midaff` (`.../morgan/aff_midaff_o2_15`), the full default sweep,
scored as above. A few rows (suspicious volume in µm³; continuity at radius 0.2-0.35 /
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

## Model selection on the tune crops (sparse skeletons)

The tune set is 8 boxes of 512 x 512 x 128 voxels at 8 x 8 x 30 nm where the Kuan lab's sparse
tracing holds many cells (`tune_crops/` in the shared Dropbox folder: per crop `em.h5`,
`skeleton.pkl`, `crop.json` with the box). For each model:

1. Predict affinities on each crop's `em.h5` and save them as `aff_tNN.h5`: dataset `main`,
   shape (3, 128, 512, 512), uint8 or float in [0, 1], same box as the crop. Mind the edge
   convention above (`--channel-order`, destination storage).
2. Decode, sweep and score each crop, then pool the crops:

```bash
pip install git+https://github.com/PytorchConnectomics/em_erl     # for nerl
T=/path/to/tune_crops; M=mymodel
for c in t01 t02 t03 t04 t05 t06 t07 t08; do
  B=$(python -c "import json;b=json.load(open('$T/$c/crop.json'))['bbox_8nm'];print(*[v[0] for v in b],*[v[1] for v in b])")
  python decode_aff.py fetch    --aff aff_$c.h5 --bbox $B --out runs/$M/$c
  python decode_aff.py decode   --out runs/$M/$c
  python decode_aff.py evaluate --out runs/$M/$c                      # no-GT merge / split proxies
  python decode_aff.py nerl     --out runs/$M/$c --skeleton $T/$c/skeleton.pkl --merge-threshold 0
done
python decode_aff.py collect --out runs/$M --runs runs/$M/t0*         # runs/$M/collect.md
```

**Use `--merge-threshold 0` on these crops.** em_erl's default (50 nodes, set for whole-volume
skeletons) counts a merge only when a segment holds at least 50 nodes of each of two skeletons; a
skeleton piece inside a 4 µm crop has about 5 to 12 nodes, so at the default nERL almost never sees
a merge. Measured on the 8 crops (2026-12-01): one segment for the whole crop scored mean nERL 0.750
at the default, above every real decode (0.646 best), and 0 at threshold 0. At 0 (same as 1) a
segment touching nodes of two skeleton pieces is a merge. Pieces of one cell cut apart by the crop
are separate skeletons here, so joining them through untraced tissue also counts as a merge.

`collect.md` lists (splits + merges) per mm of skeleton summed over the crops, sorted on it, with
mean nERL. Compare models and settings by mean nERL: the per-mm sum weighs one merge like one
split edge (splits are counted per skeleton edge, merges once per extra cell), so merging
everything also scores well on it. Only merges between two traced cells are visible. Checked on crop t01 with synthetic controls (2026-12-01): segments painted from
the skeleton ids give nERL 1.0 and 0 errors; one segment for everything gives 19 merges; one segment
per node gives 616 splits (every edge).
