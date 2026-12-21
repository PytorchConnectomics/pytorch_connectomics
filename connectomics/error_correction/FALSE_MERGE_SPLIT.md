# Targeted false-merge proposals

`false_merge_split.py` splits selected parents into fragments, builds a physical
contact graph, and re-agglomerates it with explicit constraints. It uses existing
segmentations and affinities; there is no training or hosted model call. It writes
new artifacts without editing the input segmentation or CAVE state.

This experimental method failed a soma control in an early run. Check both
the intended separation and preservation of correctly joined segments.

## Run and inspect

Use `false_merge_split.example.yaml` as a sample configuration. Both false
merge `mt0800:3463` and correct soma `mt0800:5891` receive the same algorithm. The
control is processed, not exempted from splitting. Paths are explicit, relative
paths resolve from the working directory, and an existing output directory is
never overwritten. Quote segment IDs in YAML to preserve their exact integers.

From the PyTC checkout, the command inside a scheduled job is:

```bash
conda run -n pytc python -m connectomics.error_correction.false_merge_split \
  --config connectomics/error_correction/false_merge_split.example.yaml
```

The implementation scans/copies the segmentation in Z blocks and loads affinities
only in each selected parent's bounding box plus a halo. Fragment generation and
geometry are dense within that ROI: a full-cube parent still needs substantial
RAM. `max_roi_voxels` refuses oversized ROIs; it is a voxel limit, not an accurate
memory estimator. The example can cover the full 379×755×756 S3 cube. Resource
sizing must account for several dense arrays and EDT/watershed working memory.

Outputs:

- `seg.h5/main`: uint64 operational labels on the input grid. The largest resolved
  proposal keeps its parent ID; other resolved proposals get deterministic unused
  IDs above the input maximum. **Unresolved voxels retain their original parent ID
  only as a baseline placeholder**, not an inferred attachment. Read the mandatory
  `unresolved` mask with this dataset; do not score or interpret `main` alone.
- `seg.h5/object_assignment`: proposed object IDs, with zero at unresolved voxels.
  Zero here can mean unknown ownership or true background; `main` and `unresolved`
  distinguish them. No tissue is deleted. Unselected labels stay unchanged.
- `parent_<id>.h5`: initial `fragments` and final local `pieces`, with bounding-box
  origin and spacing attributes. `pieces`, `piece_to_global` and `unresolved_pieces`
  are always saved when there are unresolved pieces, even if `save_intermediates`
  disables the larger initial-fragment artifact. The exact proposal partition is
  retained independently of object assignment.
- `report.json`: completion marker, resolved configuration, code revision/dirty
  flag, segmentation dataset hash, affinity ROI hashes, graph decisions,
  enclosure measurements, mappings to global children, voxel counts, persisted
  constraint checks, and control results. Global IDs are decimal strings. Schema 2
  requires status-aware interpretation; `pieces` still counts algorithmic proposals,
  while `emission` distinguishes resolved proposals and unresolved components.

Failed computation removes only the newly created output directory. Failed
**control checks** preserve the artifacts and return CLI exit code 2, so a failed
soma control is visible to the scheduler and can be inspected. Exit code 0 means
software checks and any specified controls passed; it does not establish that
both biological joins were corrected.

## Array API and stages

The modules live entirely in decoding; none imports evaluation, skeleton GT, or
project experiment wrappers.

1. `split_fragments.normalize_affinities`: accepts uint8 divided by 255 or finite
   floating probabilities in [0,1]. Exactly three CZYX channels, positive Z/Y/X
   offsets of one voxel, with edge `(p,p+axis)` stored at **source p**. No BANIS
   compressed-sigmoid restoration, implicit channel reversal, or six-channel
   substitution is performed.
2. `split_fragments.split_fragments`: `tubes` forms 4-connected plane pieces and
   propagates them forward/backward along the selected axis; final units are
   6-connected track-pair components. `watershed` is the 3D affinity-seeded
   baseline. Both use minimum incident affinity to find seeds, then actual
   watershed assignment. Each seedless connected component gets a fallback
   marker, so thresholding never deletes tissue. `min_seed_voxels` filters seeds,
   not output voxels. Large boutons do not independently trigger a cut.
3. `split_graph.contacts`: sums affinity×physical face area and face area on
   adjacent fragment pairs, respecting anisotropic ZYX spacing.
4. `split_graph.agglomerate`: dynamic area-weighted average linkage, deterministic
   tie breaking, explicit must-link closure, and component-wide cannot-link
   propagation at every union. Constraints also apply to the high-threshold
   pre-clustering step. Contradictions are errors, never silently ignored.
5. `split_enclosure.nucleus_enclosure_links`: optional, provisional links after
   pre-clustering makes units large enough for geometry. Interior candidates require
   sufficiently round, thick geometry, a unique larger same-parent host across background
   gaps, enough occupied shell support, and coverage of the candidate surface by
   the host within the physical shell radius. Unrelated labels, competing hosts,
   or insufficient evidence cause abstention. An explicit cannot-link overrides a
   geometric proposal. A surface-coverage guard rejects a merely adjacent host.
6. `false_merge_split.split_target`: combines these stages on an array ROI.
   `run(SplitConfig)` performs file I/O and verifies the persisted global result.
7. `split_emission.plan_emission`: assigns object-proposal IDs and marks small
   pieces unresolved. This changes representation, not the local partition or
   contact decisions. The example explicitly uses `min_resolved_voxels: 1000`,
   the diagnostic cutoff in the first-run feedback; API default zero disables it.
   It is not a biological minimum-object size. Explicit point-constraint endpoints
   retain their identities even in small pieces. No nearest-neighbor union follows
   from size or fallback-seed counts.

Pre-clustering merges are retained during the final stage, so the premerge
threshold must be at least the final threshold. These are experimental operating
parameters, not calibrated confidence probabilities. The example's 0.90/0.85
values come from the prototype; physical-area weighting differs from that prototype's
face-count weighting and need not reproduce its old numbers exactly.

## Observed surface at volume boundaries

### Dendrites crossing inside the volume

The targeted splitter also accepts `fragments.mode: dendrite_crossings` and a
`dendrite_skeletons` NPZ path. For each target, supply `<id>_v` (native-grid
voxel centres in ZYX micrometres, relative to the lower face of voxel zero)
and `<id>_e` (integer pairs indexing those vertices). For `split_target`, pass
`skeleton=(vertices_zyx, edges)` with integer **ROI-local voxel indices**.

The detector uses pruned skeleton junctions and nearby paired branch points
to find four arms in a 1.25–2.75 µm shell of the actual mask. It requires two
through-trajectories of at least 135°, axes separated by at least 35°, and a
15° pairing margin. It traces two disjoint six-connected paths through the
foreground and assigns the remaining contact voxels by seeded watershed.
The local partition must preserve the four arm identities, two connected
children, and every foreground voxel. It abstains on insufficient true-face
context, unresolved exterior reconnections, or an impossible routing.
The accepted boundary is protected during affinity agglomeration. Explicit
review constraints still apply. Candidate sites, the paired distal voxels and
the decision are recorded under `fragment_stats.sites`, in target-ROI ZYX.
Use `bbox_zyx` to convert these to global voxel coordinates for proofreading.

This mode tests crossing geometry. A genuine four-way arbor can meet the same
criteria, so inspect proposals against the image before adopting them.

### Dendrites joined at a volume face

Use `border_bridges` to inspect joins whose missing arms fall outside the sampled
volume. Supply the full mask of the target within its bounding box, the native
voxel spacing in nm and the six flags in Z−, Z+, Y−, Y+, X−, X+ order.

```python
from connectomics.error_correction.dendrite_border import border_bridges

records, previews = border_bridges(
    mask, voxel_nm_zyx, volume_boundary_faces, min_core_voxels=300
)
```

The default screen peels 250, 500 and 1,000 nm from one face at a time. Choose
the minimum core size for the native sampling. Each record gives the remaining
core sizes at each depth. Each two-child preview partitions the observed
foreground of one connected component. Add its `origin_zyx` to the input crop
origin to place the preview. Add the record's `contact_zyx` directly to the
input crop origin to find a voxel on the proposed cut.

For a face-only inspection, load the full tangential field of view and a slab
along the inward normal. Mark only its true outer face. For example, the first
30 Z planes of a 63 nm dataset give about 1.9 µm of context at Z−. The child
sizes then describe the slab. A child reaching the 30th plane may reconnect
outside the inspected region. For sparse foreground coordinates,
`sparse_border_bridges` accepts sorted C-order indices and the slab shape, and
returns parent-voxel indices and corresponding child values for each preview.

A returning shaft or a genuine branch at the face can produce a stable split.
Use these masks for site-level review before accepting a cut.

### Nucleus enclosure

The default `enclosure.boundary_mode: abstain` retains the original rule. The
example explicitly selects DW's approved `observed` option. The file writer derives
six true-volume-face flags from the global ROI bounds; the array API requires that
context explicitly. An arbitrary cropped ROI still abstains and needs enlargement.

For a candidate cut by a true volume face, artificial cut-plane faces are excluded.
Natural boundary samples are also excluded when their physical search neighborhood
extends beyond observed data. At least `min_observed_surface_fraction: 0.5` of the
observed natural boundary must retain full context. This new adequacy guard is
explicit, not fitted to the soma control, and does not estimate the missing surface.
The host fraction, host surface fraction and occupancy thresholds remain unchanged;
their denominators are the eligible observed evidence only.

Clipped covariance/elongation is recorded as censored and is not a whole-shape gate.
Observed volume and padded-mask radius still must pass their existing conservative
lower-bound tests. The output is an observed enclosure proposal, not recognition
of a round nucleus or a complete cell. Reports expose the cut faces, eligible and
censored surface counts, and every applied or skipped gate.

## Audit an existing run without loading volumes

`split_audit` composes the recorded mappings and reconstructs merge events from
the saved contact graph. Explicit initial fragment IDs are graph probes, not
automatically selected anatomical terminals:

```bash
conda run -n pytc python -m connectomics.error_correction.split_audit \
  --report /path/to/trial001/report.json --parent 3463 --fragments 1 264
```

The first-run audit found that a weak direct contact was outweighed during
pre-clustering, before the final 0.85 threshold. The observed-surface change does
not by itself repair that mechanism. The audit also checks whether small pieces
have no graph edges or remain adjacent through below-threshold contacts; fallback
counts alone cannot establish the provenance of individual final fragments.

## Reviewed constraints

Two integer ZYX points in the **input volume grid** can specify one relation.
For example, after confirming that the points lie in distinct pieces:

```yaml
constraints:
  - parent: '42'
    relation: cannot_link
    points_zyx: [[10, 20, 30], [10, 20, 40]]
```

`must_link` is also supported. Points must belong to their declared parent. A
cannot-link inside a single initial fragment fails explicitly: this stage cannot
invent a finer cut inside that fragment. Select a verified pair of interior seeds for each constraint.

The final HDF5 is reread to verify background/non-target preservation, exact
per-parent support, and the equality/inequality of all constrained endpoints.
Nothing is filled into membrane background, and no dust voxel is removed.

## Acceptance and limitations

For the flagship experiment, inspect both reported joins in 3463 and require
5891's largest resolved child share ≥0.95, then check for new false splits visually.
The numerator excludes unresolved voxels; the denominator includes **every original
parent voxel**. A placeholder that shares the original parent ID cannot raise this
score. `emission.raw_largest_child_share` preserves the pre-abstention proposal
statistic. Neither a large resolved proposal nor a passing control is independent
biological validation. Test
unchanged rules on the cerebellum development crops with their current review
metadata. Prior user feedback makes 32x_1 and 32x_2 development data, not a newly
held-out claim. Do not tune thresholds until one named control passes and then
report that as independent validation.

Enclosure is disabled in the API defaults and explicitly enabled in the example.
It is a geometric hypothesis, not a nucleus classifier. The prototype's recorded shell
was shared across cytoplasm clusters; a strict single-host rule may abstain.
Do not lower its threshold just to meet the control. There is no automatic
end-only attachment rule, one-nucleus-per-cell assumption, glia/axon class ban,
or deletion of dust bridges in this version. No-membrane merges can remain
ambiguous; unresolved decisions need additional evidence.
