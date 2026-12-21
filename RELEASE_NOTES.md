# PyTorch Connectomics v6 refactor

The public package separates training, inference, decoding, evaluation and tuning.
The installed `pytc` command and `scripts/main.py` share runtime dispatch. Try
`pytc --demo` for a CPU smoke test or `pytc-download --list` to browse datasets.

## Packaging and decoding

- Python 3.11 and 3.12 are supported. `pytc-bench` supplies adapted Rand and NERL.
  Joint adapted Rand and VOI scoring computes counts in slabs with NumPy.
- The default ABISS command accepts a configured `abiss_home` or `PYTC_ABISS_HOME`.
  With neither set, the runner looks for `ws` on `PATH`. A custom command using
  `{abiss_home}` still requires a home directory.
- If Numba is unavailable, requests for graph-based affinity decoding preserve
  individual edges with the six-neighbor connectivity graph in cc3d.

## What you need to change

### Config keys that now fail at load

None of these was read by any code, so deleting the key from your YAML changes no result.
A saved run `config.yaml` that contains one of them also fails to load until the key is
deleted.

| Removed key | Note |
|---|---|
| `monitor.logging.scalar` (whole block) | All losses are logged regardless |
| `monitor.logging.prediction_saving` | |
| `data.dataloader.reject_sampling` | `syn_cremi.yaml` set it and never did rejection sampling |
| `data.label_transform.skeleton_distance`, `boundary_thickness`, `edge_mode` | |
| `tune.save_cache_suffix` and the other `tune.save_*` fields | |
| `inference.system`, TTA `flip_combinations`, TTA `transforms` | |
| Inference alias fields | Use `inference.model`, `inference.execution`, `inference.window` |

### Settings that now raise instead of giving a grid-dependent segmentation

Chunked affinity decode (`inference.chunking`, `output_mode: decoded`) raises when:

- `stitching.threshold` differs from the `decode_affinity_cc` threshold;
- `stitching.edge_offset` differs from the decode edge offset;
- `stitching.min_contact` is not 1;
- `halo` is 0 on an axis that is split into more than one chunk.

Each of these made the result depend on where chunk faces fell.

### Defaults that changed

- **External weights load strictly.** A checkpoint whose keys do not match the model
  raises. Before, a wrong key prefix ran the whole test on random weights and exited 0.
  Set `model.external_weights_strict: false` to get the old behaviour.
- **Chunked predictions stitch as an HDF5 virtual dataset** (`inference.chunking.stitch:
  virtual`). No voxel is copied, but the chunk directory must stay next to the file. Use
  `stitch: copy` for a self-contained file.
- **Cached predictions carry provenance** (SHA-256 of the weights plus the config that
  affects values). A mismatch triggers recomputation. The loader warns when
  a legacy cache has no recorded provenance.
- **Chunked resume checks the run config.** Resuming a chunked run started before this
  release raises `BlockRunConfigMismatch`; restart it.
- **Test-time binary metrics are pooled binary scores** for every config. Multi-channel
  models used to feed binarized masks into a multiclass aggregator, so the epoch value
  disagreed with the per-volume file.
- **Compression.** Raw predictions are written gzip with byte-shuffle (lossless, read
  transparently by h5py). The stitched segmentation from chunked decode is always gzip.
  `inference.save_compression` is now honoured; it was ignored.
- **BANIS recipes decode with the `slab` backend** of `decode_affinity_cc` (same labels
  as `numba`).
- **Lazy volume readers cache decompressed chunks**, up to 1 GiB of extra memory per
  open volume.

### Python imports that moved

There are no compatibility re-exports; import from the new owner.

| Was | Now |
|---|---|
| `runtime` output naming, torch safe globals | `utils/output_naming.py`, `utils/torch_safe_globals.py` |
| `training/lightning/test_pipeline.py`, `prediction_cache.py`, `test_metrics.py` | `runtime/test_runner.py`, `test_stages.py`, `test_context.py`, `prediction_cache.py`, `test_metrics.py` |
| `training/lightning/callbacks.py` | `training/lightning/callbacks/` package (same names) |
| `training/lightning/data_factory.py` (one file) | plus `split_wiring`, `data_builders`, `aux_precompute`, `demo_data`, `patch_geometry` |
| `data/augmentation/transforms.py` | `spatial.py`, `intensity.py`, `artifact_sim.py` |
| `data/processing/distance.py` | `edt.py`, `skeleton_edt.py` |
| `data/processing/transforms.py` | `transforms/{targets,masks,weights}.py` |
| Decode step and graph specs | `utils/decode_spec.py` |
| Three private union-find copies | `utils/union_find.py` |

`trainer.test` on a `ConnectomicsModule` needs `attach_test_runner(module)` from
`connectomics.runtime.test_runner` first; `scripts/main.py` does this for you.

Checkpoints that pickled a removed config class (for example `SavePredictionConfig`)
no longer load with `--checkpoint`. Extract the state dict and pass it as
`model.external_weights_path`.

## Wrong results that are fixed

- **Label ids above 2^24 were merged.** Lazy readers and the test step cast integer
  labels to float32. Labels now stay integer.
- **Chunk seams ignored the selected affinity channels**, so seam merging could use a
  different edge than the chunk interior.
- **A stale cached prediction was reused after the weights changed.** Provenance now
  decides a cache hit.
- **A cached run under a test-time transpose scored 1/3 where the cold run scored 1.0.**
  Cold, cached and decode-only runs now give the same scores.
- **Decode-only reapplied `inference.prediction_transform`** to a file the pipeline had
  already transformed. A stamped file is left as written; an unstamped file is still
  transformed.
- **Decode-only with an affinity crop rejected correctly cropped files.**
- **`save_all_heads` with merged heads dropped the remaining heads.**
- **Tuning trials were reported as timeouts** when the result was larger than the pipe
  buffer. Tune `logging.verbose`, `logging.show_progress_bar` and `pruner.enabled` were
  silently ignored and are now honoured.
- **Validation and test resize left `label_aux` at its original size** while image,
  label and mask were resized.
- **DDP sharding of chunked raw inference** used a different condition than chunked
  inference itself.

## Performance

These figures come from the original refactor benchmarks on one L40S with 12 CPUs.
Each configuration ran once. Treat differences under about 5% as noise.

| What | Before | After |
|---|---|---|
| Evaluation, 1024x1024x512 crop (adapted Rand + VOI) | 75 s | 17 s |
| Raw prediction write, 3.0 GiB float16 | 137 s, 2.21 GiB | 85 s, 1.81 GiB |
| Stitching 108 chunk files, 3000x3000x1350 volume | 43 min | no copy (virtual dataset) |
| `decode_affinity_cc`, 1500x1500x1350 (`numba` to `slab`) | 210 s | 23 s |
| Adapted Rand + VOI table, 256^3 | 0.82 s | 0.31 s |
| Instance matching, 256^3 | 1.17 s, 198 MiB | 0.16 s, 113 MiB |
| Adapted Rand oracle, 256^3 | 0.32 s, 448 MiB | 0.15 s, 113 MiB |
| Crop test, shared forward for merged heads (wall) | 379 s | 334 s |

The profiled crop test took 471 s at the start of the work. That run had profiler and
CUDA-sync overhead, so it is not directly comparable with the 334 s above.

New opt-in: `inference.window.face_windows: false` skips the boundary windows. On the
crop, inference took 164 s instead of 270 s and adapted Rand error moved from 0.2066 to
0.2082. The default keeps them on.

## Structure

- **Import graph is closed.** `_ALLOWED_PACKAGE_IMPORTS` in
  `tests/unit/test_v3_guardrails.py` lists every allowed package edge and has no
  exceptions. Nothing below `runtime/` imports it.
- **Decoding and evaluation import without torch, MONAI or Lightning.** A CPU decode or
  scoring job needs no deep-learning stack. Evaluation metrics are numpy, computed once
  per volume.
- **Decode-only and cached-prediction runs use `run_prediction_replay`**, a plain loop
  with no Trainer and no placeholder network.
- **Test orchestration lives in `runtime/`**, so `training` no longer imports inference,
  decoding or evaluation.
- **Tune config is typed** (`logging`, `sampler`, `pruner`, `optimization`, parameter
  specs).
- **Large modules were split without rewriting their bodies:** `data_factory`,
  augmentation and processing transforms, `inference/tta.py`, `inference/lazy.py`,
  `decoding/tuning/optuna_tuner.py`, Lightning callbacks.
## Reference crop results

- Reference crop (BANIS, 1024x1024x512 of NISB seed101): adapted Rand error 0.206635
  before the refactor and 0.206634 after; VOI split 1.3089, merge 1.2803. Cold, cached
  and decode-only runs agree. Inference itself varies in the sixth decimal between runs.
