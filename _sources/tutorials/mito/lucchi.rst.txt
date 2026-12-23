Lucchi++ (Semantic Segmentation)
==================================

Use ``tutorials/mito_lucchi++/mito_lucchi++.yaml`` to predict a binary
mitochondria mask in the Lucchi++ EM volume. PyTC measures the overlap
with the reference mask using Jaccard (intersection over union).

The dataset was released by Lucchi et al. and is isotropic at 5 nm
across all three axes, so the recipe uses a fully-3D MedNeXt with
isotropic 112³ patches.

Start from a PyTC checkout with Git, Conda, curl and a CUDA GPU.
See the `YAML and quick start <https://github.com/PytorchConnectomics/pytorch_connectomics/tree/master/tutorials/mito_lucchi%2B%2B>`_.
Choose **A** for a quick test with the step 49,000 checkpoint or **B** to
train a new model for 150,000 steps using all visible GPUs.

.. Begin steps from scripts/tutorial.py

Set up Lucchi++ on a GPU
------------------------

Run from the repository root. If you already have PyTC with MedNeXt, activate that environment and run the last two commands to install pytc-bench 0.2.0 and check the GPU.

.. code-block:: bash

   python install.py --install-type gpu --env-name pytc-gpu
   conda activate pytc-gpu
   python -m pip install --upgrade "pytc-bench @ git+https://github.com/PytorchConnectomics/pytc-bench@6785119ec38d8ee652c443af9da96ea822eff1aa"
   python scripts/check_install.py --gpu

Get the Lucchi++ data
---------------------

The downloader extracts the public archive under ``datasets/``.

.. code-block:: bash

   python scripts/validate_tutorial_configs.py --glob 'tutorials/mito_lucchi++/mito_lucchi++.yaml'
   python scripts/download_data.py lucchi++

Option A — download the Lucchi++ checkpoint
-------------------------------------------

For testing without training, download the checkpoint and confirm the checksum prints ``OK``.

.. code-block:: bash

   mkdir -p outputs/pretrained
   curl -fL 'https://huggingface.co/pytc/tutorial/resolve/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/mito_lucchi%2B%2B/mednext-S_jaccard0.935.ckpt' \
     -o outputs/pretrained/mito_lucchi++.ckpt
   echo '1bcaf85ed79e9becf21bfba255d1777e74513c3ee08eac6ea30eae7aa7d9a2dd  outputs/pretrained/mito_lucchi++.ckpt' | sha256sum -c -

Option B — train on Lucchi++ from scratch
-----------------------------------------

Training saves ``outputs/mito_lucchi++/<timestamp>/checkpoints/last.ckpt``. To test your model, use that file as ``--checkpoint`` in the test command.

.. code-block:: bash

   python scripts/main.py --config tutorials/mito_lucchi++/mito_lucchi++.yaml --mode train

Test the model
--------------

PyTC runs the configured inference and evaluation stages. See the printed output directory for results.

.. code-block:: bash

   python scripts/main.py --config tutorials/mito_lucchi++/mito_lucchi++.yaml \
     --mode test --checkpoint outputs/pretrained/mito_lucchi++.ckpt

To :doc:`use a coding agent <../running>`, print a prompt with ``python scripts/tutorial.py lucchi++ test --prompt``.

.. End tutorial steps

Read the results
----------------

Each 112³ window overlaps its neighbors by 50%. PyTC averages eight
flipped views, blends the predictions, then computes foreground Jaccard
against ``datasets/lucchi++/test_mito.h5``. Look for ``test_jaccard`` in the
terminal and ``test_im/eval_prediction_x8.txt`` in the printed test directory.
For a local ``last.ckpt``, that directory is ``test_last/`` in the training run.

Training and inference settings
-------------------------------

- **Input** ``[112, 112, 112]`` patches, isotropic 5 × 5 × 5 nm.
- **Model** MedNeXt-S, kernel size 3, 3D, no deep supervision.
- **Pipeline** ``pipeline_profile: binary`` (single foreground channel).
- **Dataloader** cached profile, batch size 4, ``aug_strong``
  augmentation profile.
- **Optimization** ``warmup_cosine_lr`` profile, AdamW @
  ``lr=1e-3``, ``weight_decay=0.01``, 150 epochs × 1000 steps,
  ``precision=16-mixed``, gradient clip 1.0.
- **Inference** sliding window 112³ with 50 % overlap, bump blending,
  ``sw_batch_size=8``, TTA enabled with all-axis flips.
- **Metric** ``jaccard``.

For example, append ``system.num_gpus=4 data.dataloader.batch_size=4``
to the training command to set the device count and per-GPU batch size.
To examine prediction without flip averaging, append
``inference.test_time_augmentation.enabled=false`` to the test command.

To monitor loss and image previews, start TensorBoard from the repository root.

.. code-block:: bash

    just tensorboard mito_lucchi++

Data and manual download
------------------------

Casser et al. relabeled the Lucchi 2012 dataset to produce Lucchi++.
You can also download the 211 MiB archive from the
`PyTC model repository <https://huggingface.co/pytc/tutorial/tree/main/mito_lucchi%2B%2B>`_.

.. code-block:: bash

   mkdir -p datasets/lucchi++
   curl -fL 'https://huggingface.co/pytc/tutorial/resolve/main/mito_lucchi%2B%2B/lucchi%2B%2B.zip' \
     -o datasets/lucchi++/lucchi++.zip
   unzip datasets/lucchi++/lucchi++.zip -d datasets/lucchi++

The archive SHA-256 is
``d6c29c25db29780f068b40edf27918ad4af8a1ce7d699f043ed91c6b012a0637``.
After extraction, check for these four files.

.. code-block:: text

    datasets/lucchi++/
        train_im.h5
        train_mito.h5
        test_im.h5
        test_mito.h5

The config reads from ``datasets/lucchi++/`` relative to the repo
root. Edit the ``train.data.train`` and ``test.data.test`` blocks in
``tutorials/mito_lucchi++/mito_lucchi++.yaml`` if you stage data
elsewhere.

For the upstream description see the
`EPFL CVLab page <https://www.epfl.ch/labs/cvlab/data/data-em/>`_.

Reference behavior
------------------

- **Training loss** drops sharply through the warmup (~5 epochs), then
  descends slowly through cosine decay. With MedNeXt-S on 112³
  isotropic patches the loss usually plateaus after epoch ~80.
- **Inference** is fast on Lucchi++ (165 × 1024 × 768 test volume)
  with TTA: tens of seconds on an A100/H100, low single-digit minutes
  on an L40S.
- **Jaccard / IoU** depends on the checkpoint and the use of test-time
  augmentation. Record both when comparing results.

For a multi-task variant that adds a signed distance transform head,
see ``tutorials/mito_betaseg.yaml`` for an example on another dataset.
