NISB
======

.. include:: _intro.rst

This tutorial reproduces the BANIS ``train_base_long`` neuron-segmentation
result on the NISB dataset using
``tutorials/neuron_nisb/base_banis.yaml``. The target is a 9 nm, 6-channel
affinity model (MedNeXt-L / kernel 3) trained for 50 k steps on
128-cube patches, decoded with affinity-threshold connected components,
and evaluated with the NERL skeleton metric.

Reference:

- Codebase: `StructuralNeurobiologyLab/banis
  <https://github.com/StructuralNeurobiologyLab/banis>`_ — the upstream
  BANIS pipeline this configuration mirrors. Affinity offset semantics
  (``affinity_mode: banis``, source-voxel storage, ``edge_offset: 0``),
  patched-inference geometry (128³ windows, 50 % overlap,
  ``snap_to_edge`` boundary handling, distance-transform blending), and
  the ``train_base_long`` schedule are all matched against this repo.

The same directory holds three configs to run:

- ``base_banis.yaml`` — the BANIS recipe (this page).
- ``base_banis+.yaml`` — adds class-balanced BCE per channel, EMA and
  label erosion 2, and trains for 200 k steps. The released checkpoint
  uses it. See the `tutorial README
  <https://github.com/PytorchConnectomics/pytorch_connectomics/tree/master/tutorials/neuron_nisb>`_
  for its results and download.
- ``base_banis+_cropped.yaml`` — the same, trained only inside the box
  that holds labels.

The model and schedule come from ``tutorials/banis.yaml`` and
``tutorials/banis+.yaml``. The data paths and the threshold sweep come
from ``dataset.yaml``.

Goal
----

The config sets:

- 9 nm isotropic-XY input, ``[128, 128, 128]`` patches.
- 6-channel affinity target: short-range ``(1, 0, 0) / (0, 1, 0) / (0, 0, 1)``
  plus long-range at 10 voxels, in source-voxel BANIS convention.
- MedNeXt-L, kernel size 3, ``WeightedBCEWithLogitsLoss``, no deep
  supervision.
- AdamW @ ``lr=1e-3``, ``weight_decay=0.01``, cosine to ``min_lr=0``
  over 50 000 steps, ``precision=16-mixed``, ``batch_size=4`` per GPU.
- Sliding-window inference with 128-cube windows, 50 % overlap,
  distance-transform blending, snap-to-edge boundary handling. Output is
  ``float16``.
- Decoder: ``decode_affinity_cc`` (slab backend) at threshold 0.75, with the
  short-range affinities (channels 0-2) only.
- Metric: ``nerl`` against ``skeleton.pkl``.

These settings live in ``tutorials/banis.yaml``, which
``tutorials/neuron_nisb/base_banis.yaml`` inherits.

1 - Get the data
^^^^^^^^^^^^^^^^^^

The NISB ``base`` split uses this directory layout.

.. code-block:: text

    /path/to/nisb/base/
        train/seed{0..N}/data.zarr
        val/seed100/data.zarr
        test/seed101/data.zarr  +  skeleton.pkl

Each ``data.zarr`` is XYZ-ordered (matching upstream BANIS); the config
keeps it that way and the decoder consumes channels in axis-0, axis-1,
axis-2 order. ``skeleton.pkl`` is required for NERL evaluation on
``test/seed101``.

Edit the paths in ``dataset.yaml`` (under the ``train:``, ``test:``, and
``tune:`` sections) to point at your local copy.

2 - Run training
^^^^^^^^^^^^^^^^^^

.. code-block:: bash

    conda activate pytc
    python scripts/main.py --config tutorials/neuron_nisb/base_banis.yaml

The config sets ``system.num_gpus: -1`` and ``system.num_workers: -1``,
so PyTC will fan out across every visible GPU and use the auto-planned
worker count. Override at the CLI if needed:

.. code-block:: bash

    python scripts/main.py --config tutorials/neuron_nisb/base_banis.yaml \
        system.num_gpus=4 data.dataloader.batch_size=2

The training schedule is **step-based**, not epoch-based:

- ``max_steps: 50000``, ``n_steps_per_epoch: 5000``,
  ``val_check_interval: 5000`` — validation every 5 k steps.
- ``val_steps_per_epoch: 100`` — matches BANIS
  ``limit_val_batches=100``.
- Cosine LR over 50 k steps to 0.
- The three best checkpoints by validation loss and the last one go to
  ``outputs/nisb_base_banis/<timestamp>/checkpoints/``.

Monitor with TensorBoard:

.. code-block:: bash

    just tensorboard nisb_base_banis

3 - Inference, decoding, evaluation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run the combined ``test`` mode with the trained checkpoint. This invokes
the inference, decoding, and evaluation stages back-to-back:

.. code-block:: bash

    python scripts/main.py --config tutorials/neuron_nisb/base_banis.yaml \
        --mode test \
        --checkpoint outputs/nisb_base_banis/<timestamp>/checkpoints/last.ckpt

What happens, in order:

1. **Inference** (``connectomics.inference.stage``). Runs the BANIS-style
   sliding-window: 128³ windows, 50 % overlap, ``snap_to_edge``
   boundary handling, distance-transform blending, ``sw_device=cuda``,
   ``output_device=cpu``. Saves the three short-range affinity channels as
   ``test_im_prediction.h5`` under
   ``outputs/nisb_base_banis/<timestamp>/results_step=<N>/``. Output
   dtype is ``float16``.
2. **Decoding** (``connectomics.decoding.stage``). Optionally masks
   the affinities by ``affinity_mask_path``, then runs
   ``decode_affinity_cc`` via the slab backend at threshold 0.75 with
   ``edge_offset: 0`` (BANIS source-voxel convention).
3. **Evaluation** (``connectomics.evaluation.stage``). Computes NERL
   against ``test/seed101/skeleton.pkl`` and writes the metrics file
   alongside the segmentation.

The affinity mask is off by default. Set ``decoding.affinity_mask_path``
to zero the affinities at border and background voxels before decoding.

4 - Tune the decoder threshold
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The decoder threshold (0.75 in the canonical config) is the most
impactful single parameter. ``--mode tune`` runs an Optuna grid search on
the validation seed (``seed100``) using the ``numba`` backend:

.. code-block:: bash

    python scripts/main.py --config tutorials/neuron_nisb/base_banis.yaml \
        --mode tune \
        --checkpoint outputs/nisb_base_banis/<timestamp>/checkpoints/last.ckpt

Configuration (under the ``tune:`` block):

- Grid sampler, 21 trials.
- Search space: ``threshold ∈ [0.5, 0.9]`` step 0.02.
- Single objective: maximize ``nerl``.
- Study persisted as ``nisb_base_banis_cc_tuning``;
  ``load_if_exists: true`` so subsequent runs append trials.

5 - Reference behavior
^^^^^^^^^^^^^^^^^^^^^^^^

A few sanity-check signals during reproduction:

- **Training loss** (``train_loss_total_epoch``) should drop fastest early;
  the cosine LR makes the late phase a slow refinement.
- **Validation loss** is reported at 5 k-step intervals. The default
  checkpoint monitor is ``val_loss_total`` (mode ``min``), top-3 saved.
- **Inference speed** with ``sw_batch_size: 8``, 50 % overlap, and
  ``output_dtype: float16`` is the dominant cost; expect minutes per
  ``seed`` volume on a single A100/H100, hours on a single L40S.
- **Decode threshold** has a clean unimodal curve over ``[0.5, 0.9]``
  on validation NERL; the canonical 0.75 is a reasonable starting
  point but worth re-running ``--mode tune`` per checkpoint.

For the underlying mechanics (affinity learning, watershed-style
post-processing), see :doc:`snemi3d` — the same affinity-then-decode
pipeline applies.
