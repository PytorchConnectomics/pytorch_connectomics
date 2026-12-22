# Low-res MICrONS segmentation at 256 x 256 x 320 nm

## Results

Pending: nothing has been trained. Run `overfit.yaml` first; train `banis+.yaml` only once the
overfit crops decode back to their labels. The reference segmentations are the public
automatic ones of MICrONS [1] and H01 [2].

## Overview

BANIS+ trained on downsampled MICrONS (phase 1 and phase 2) images against the public automatic
segmentation on the same grid. At this resolution a thin neurite is smaller than a voxel, so the
learnable target is the soma, the nucleus region and the thick proximal dendrites; the use is
telling cell types (neuron vs glia, excitatory vs inhibitory) from a cheap whole-volume pass.

| YAML | Deep learning | Decoding |
|---|---|---|
| `overfit.yaml` | `banis+.yaml` for 5k steps on one aligned crop per volume, tested on the same crops | ABISS ws |
| `banis+.yaml` | BANIS+ (MedNeXt-S/k3, 6-channel ABISS-layout affinity, class-balanced BCE, EMA, erosion 1, 128 cube, 200k steps) with the MedNeXt speed knobs | ABISS ws |
| `banis+_aff1-5.yaml` | `banis+.yaml` with affinities at 1 and 5 voxels (erosion 1 kept), on 256^3 cubes of phase 1, minnie65, minnie35 and H01 | ABISS ws |

## Data

The volumes are not public downloads in this layout. They are cut by the research workbench job
`projects/seg120nm-2611/scripts/valid_region.py`:

- `align` finds the integer offset between each downsampled image and its segmentation (FFT
  cross-correlation of a label "interior" map with image maps, checked block by block and, where
  a nucleus label volume exists, by nuclei lying inside one segment), estimates the region where
  both are non-zero, and writes `overfit/<volume>_img.h5`, `_seg.h5` (160 x 640 x 640) and an
  overlay PNG.
- `export` cuts 256^3 train cubes from that region into `train/`: eight on its quarter points
  and one on its centre per volume (five for phase 1, which is thin in z). The benchmark's test
  set is the whole region, train cubes included; the configs here validate on the centre cubes.

Images are uint8, labels uint32 relabelled per cube with 0 as background. Point the three
`path:` entries of `dataset.yaml` (or a run-local config that inherits it) at the folders.

### Four-volume cubes (`banis+_aff1-5.yaml`)

`prepare_data.py` in this folder writes what that config reads:

- `clahe` writes a contrast-equalised copy of an image volume once (per section: percentile
  stretch of the non-zero pixels, then CLAHE with clip limit 4 and about 128-pixel tiles; zeros
  kept). The minnie65 and minnie35 downsamples span only a few tens of grey levels and need it;
  phase 1 and H01 were equalised at the source and are used as they are.
- `cubes` cuts 256^3 image/label cubes per volume on one grid: `<volume>_q0..q7` on the quarter
  points of the region image and labels share (`q0..q3` for phase 1, which is thin in z) and
  `<volume>_ctr` on its centre. `banis+_aff1-5.yaml` trains on all of them and has no validation split.

## Recipe

`banis+.yaml` inherits `../neuron_segneuron/banis+.yaml`, so the affinities are in ABISS's layout
(channels x, y, z; edge (i-1, i) stored at voxel i) and go to `decode_abiss` unchanged. The
changes are in its header: MedNeXt-S, the 128 cube with 10-voxel long-range offsets on every axis
(near-isotropic voxels), label erosion 1, and `aug_light` in place of section-defect
augmentation sized for 4-8 nm pixels.

## Overfit check

```bash
python scripts/main.py --config tutorials/neuron_seg256nm/overfit.yaml
python scripts/main.py --config tutorials/neuron_seg256nm/overfit.yaml --mode test \
    --checkpoint <run>/checkpoints/last.ckpt
python scripts/evaluate_emneuron.py --abiss-home /path/to/abiss --volume <volume> \
    --pred <the affinity file the test run wrote for that volume> --gt /path/to/seg256nm/overfit/<volume>_seg.h5 \
    --out overfit_scores.tsv
```

A pair that is mis-registered, a wrong affinity layout or a broken target shows up as a training
loss that will not fall or as predicted boundaries offset from the labels. The score is against
the uneroded labels, so it is bounded by what erosion 1 leaves: read it next to the same decode
of the ground-truth affinities, not against zero.

## References

1. The MICrONS Consortium. *Functional connectomics spanning multiple areas of mouse visual cortex.* Nature 640, 2025. [doi:10.1038/s41586-025-08790-w](https://doi.org/10.1038/s41586-025-08790-w)
2. Shapson-Coe A, et al. *A petavoxel fragment of human cerebral cortex reconstructed at nanoscale resolution.* Science 384, 2024. [doi:10.1126/science.adk4858](https://doi.org/10.1126/science.adk4858) (H01)
3. Roy S, et al. *MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation.* 2023. [arXiv:2303.09975](https://arxiv.org/abs/2303.09975)
4. Lu R, Zlateski A, Seung HS. *Large-scale image segmentation based on distributed clustering algorithms.* 2021. [arXiv:2106.10795](https://arxiv.org/abs/2106.10795) (ABISS)
