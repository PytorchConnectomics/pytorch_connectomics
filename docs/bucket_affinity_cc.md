# Bucket-backed affinity segmentation

This experimental test-mode path runs one immutable volume through independent
workers. Each worker uses the same checkpoint and resolved configuration.
Workers share a TensorStore key-value prefix, claim ranges, and participate in
the merge and publication stages. A local file URI exercises the same code
without cloud credentials. A petabyte-scale result and cloud costs have yet
to be measured.

## Configuration

Use the existing `cloud` extra and a trained affinity model. Merge these
settings into the corresponding sections of a working test config. Keep the
model's own normalization, patch geometry, overlap, channel selection, edge
offset and threshold. Example values below assume model-space ZYX arrays,
source-stored affinities, and XYZ resolution in nm.

```yaml
data:
  dataloader:
    profile: lazy
  test:
    image: ["file:///data/example.zarr"]
inference:
  execution:
    strategy: chunked
  chunking:
    output_mode: decoded
    chunk_size: [256, 512, 512]
    halo: [32, 64, 64]
    store_uri: file:///path/to/example/run-001
    source_revision: example-immutable-snapshot-001
    precomputed_resolution: [4, 4, 40]
    precomputed_chunk_size: [128, 128, 64]
decoding:
  enabled: true
  steps:
    - name: decode_affinity_cc
      kwargs:
        backend: slab
        threshold: 0.75
        edge_offset: 0
evaluation:
  enabled: false
```

Use a dedicated empty prefix per volume and configuration. The revision is a
caller-supplied identity covering the input, mask, and evaluation labels. Use
immutable snapshots. The worker does not inspect object generations across
the input dataset. Keep the checkpoint path and bytes consistent on each
worker. Use the same software revision on every worker.

```bash
python scripts/main.py --mode test --config /path/to/config.yaml --checkpoint /path/to/model.ckpt
```

For GCS, use `gs://bucket/path/to/image.zarr` for a Zarr v2 array and
`gs://bucket/unique-run-prefix` for results. Local HDF5 inputs also work.
Run independent processes with one device each. Leave DDP, static shard
arguments, ROI filtering, prediction replay and multi-head merging off.
Local runtime logs may use worker-local storage. No queue service is needed.
A scheduler must replace terminated workers or restart the same command.

Choose inference chunk dimensions divisible by reversed XYZ storage tile
dimensions. Each split axis needs at least one halo voxel for CC, and model
context may require more. Validate the halo on a crop. The output origin is
zero in the cropped model frame. The layer records no registration transform.

## Recovery and outputs

- `run.json` pins the grid, model provenance, source revision, decode settings
  and layer layout. A mismatch fails before claiming work.
- `state/` stores range leases and committed attempt pointers. Each block
  commits by conditional generation update. A worker renews its five-minute
  lease while computing. A late worker cannot replace the winning pointer.
  Incomplete attempts can remain under `attempts/`. Keep committed attempts
  and stage summaries throughout the run.
- The octree joins the three split planes per node. A uint64 label stores
  the original block ordinal in the upper 32 bits and its local ID in the
  lower 32 bits. Zero is background. IDs can be sparse and differ between
  grids. Compare partitions. Avoid allocating arrays indexed by maximum ID.
- Large seam tables spill to local temporary SQLite storage. Size local
  scratch for the largest split planes. A preempted worker may repeat its
  current merge node. The top merge remains a single task. Workload skew
  and I/O amplification need profiling.
- `segmentation/info` publishes the compressed uint64 Neuroglancer Precomputed
  layer after all tile writes complete. Earlier tiles alone do not indicate
  completion. Keep the prefix immutable after publication.
- For aligned, single-channel instance truth, set `data.test.label` and use
  `evaluation.enabled=true` with metrics `[adapted_rand, voi]`. The evaluator
  sums sparse pair counts and both marginals across blocks before computing
  scores. Results are in `evaluation/scores.json`. Truth must match the
  final output shape after transforms and contain foreground.

## Local checks

```bash
conda run -n pytc python -m pytest -q tests/unit/test_bucket_cc.py tests/unit/test_chunked_inference.py tests/unit/test_chunked_processor.py
```

Before scaling, compare a representative crop against the original single-machine
path, including foreground support, one-to-one label correspondence and scores.
Record peak RAM and scratch, requests and bytes per stage, retries, elapsed time
and cost. A local emulator cannot establish GCS throughput or failure behavior.
