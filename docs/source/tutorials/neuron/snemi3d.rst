SNEMI3D neuron segmentation
===========================

The SNEMI3D challenge uses electron microscopy with 30 nm section spacing
and 6 nm in-plane pixels. The XY E1 model processes the two finest MedNeXt-S
levels independently in each section, including normalization, downsampling
and upsampling. The coarser blocks combine sections in 3D.

The `recorded result <https://github.com/PytorchConnectomics/pytc-bench/blob/5648fc9a6130a7373943ee6ee894ea44840d46c4/README.md#recorded-snemi3d-result-2026-12-19>`_
is **0.027302 adapted Rand error** on the challenge test crop. This is a
retrospective result selected from multiple configurations compared on that
test volume. Use the released checkpoint and the full recipe below for
this comparison.

Start in a PyTC checkout with Git, Conda, curl and a CUDA GPU.
See the `YAML and quick start <https://github.com/PytorchConnectomics/pytorch_connectomics/tree/master/tutorials/neuron_snemi>`_.
Choose **A** for the released model or **B** for training. Both paths
use the same decoder. Inference requires one GPU and peaked at about
45 GB of host memory in the reference run.

Training uses all 100 labeled training sections, 20 patches per GPU on two
GPUs and 80 epochs of 200 updates. The model predicts 12 DeepEM affinities
with balanced binary cross-entropy and no deep supervision. The published
checkpoint contains the step 16,000 exponential moving average (EMA) weights
and omits optimizer state.

.. Begin steps from scripts/tutorial.py

Set up SNEMI3D on a GPU
-----------------------

Run from the repository root. If you already have PyTC with MedNeXt, activate that environment and run the last two commands to install pytc-bench 0.2.0 and check the GPU.

.. code-block:: bash

   python install.py --install-type gpu --env-name pytc-gpu
   conda activate pytc-gpu
   python -m pip install --upgrade "pytc-bench @ git+https://github.com/PytorchConnectomics/pytc-bench@6785119ec38d8ee652c443af9da96ea822eff1aa"
   python scripts/check_install.py --gpu

Get the SNEMI3D data
--------------------

The downloader extracts the public archive under ``datasets/``.

.. code-block:: bash

   python scripts/validate_tutorial_configs.py --glob 'tutorials/neuron_snemi/neuron_snemi.yaml'
   python scripts/download_data.py snemi

Option A — download the SNEMI3D checkpoint
------------------------------------------

For testing without training, download the checkpoint and confirm the checksum prints ``OK``.

.. code-block:: bash

   mkdir -p outputs/pretrained
   curl -fL 'https://huggingface.co/pytc/tutorial/resolve/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/neuron_snemi/neuron_snemi.ckpt' \
     -o outputs/pretrained/neuron_snemi.ckpt
   echo 'd39b20cb7867d6bd3c3c00d757bd063c784bfb618ba47036d13cec36dc49d903  outputs/pretrained/neuron_snemi.ckpt' | sha256sum -c -

Option B — train on SNEMI3D from scratch
----------------------------------------

Training saves ``outputs/neuron_snemi/<timestamp>/checkpoints/last.ckpt``. To test your model, use that file as ``--checkpoint`` in the test command.

.. code-block:: bash

   python scripts/main.py --config tutorials/neuron_snemi/neuron_snemi.yaml --mode train

Build ABISS once
----------------

Install CMake, a C++20 compiler, OpenMP, TBB and the Boost iostreams and system libraries first.

.. code-block:: bash

   git clone https://github.com/PytorchConnectomics/abiss.git
   git -C abiss checkout 4f484fce8698735b5b7ffb0c64cc7b65baa8f3c4
   cmake -S abiss -B abiss/build -DCMAKE_BUILD_TYPE=Release \
     -DEXTRACT_SIZE=ON -DCMAKE_DISABLE_FIND_PACKAGE_absl=TRUE
   cmake --build abiss/build --target ws acme agg -j 3

Predict and segment
-------------------

Use a fresh output directory. This runner combines 16 views per window, runs ABISS at 0.20 and applies two R6 merge passes. It reads only the test image.

.. code-block:: bash

   python scripts/reproduce_snemi.py \
     --config tutorials/neuron_snemi/neuron_snemi.yaml \
     --checkpoint outputs/pretrained/neuron_snemi.ckpt \
     --abiss-build abiss/build --output-dir outputs/snemi-xy

Score the fixed segmentation
----------------------------

For a retrospective comparison, give ``pytc-bench`` the final prediction and reference. It reports adapted Rand error, precision, recall and both file hashes. Choose a new JSON path for each comparison.

.. code-block:: bash

   pytc-bench compare snemi \
     --pred outputs/snemi-xy/test-input.h5 \
     --reference datasets/SNEMI/test-labels.h5 \
     --out outputs/snemi-xy/metrics.json

To :doc:`use a coding agent <../running>`, print a prompt with ``python scripts/tutorial.py snemi test --prompt``.

.. End tutorial steps

How the segmentation is built
-----------------------------

The script rescales each 32 × 160 × 160 window to [0, 1] and combines
16 views. Overlapping windows contribute to an edge only when both
endpoints are present. The script saves six affinity channels in
``affinities.h5`` in X1, Y1, Z1, X3, Y3, Z3 order. ABISS runs watershed,
region graph extraction and agglomeration at 0.20 using the three unit
offsets. The R6 rule then reconnects interior fragments to large segments
that touch the volume boundary. A second pass recomputes contacts.

The output ``test-input.h5`` contains the full uint32 segmentation in ZYX
order under ``main``. The recorded run had 2,053 nonzero segments after
ABISS and 1,976 after R6. If decoding fails, reuse the saved predictions.

.. code-block:: bash

   python scripts/reproduce_snemi.py --affinities outputs/snemi-xy/affinities.h5 \
       --abiss-build abiss/build --output-dir outputs/snemi-retry

Check a fixed prediction
------------------------

``pytc-bench compare`` reads the two full-size HDF5 files under key ``main``.
It applies the SNEMI card's ``gc`` crop, ``[25:75, 97:928, 97:928]`` in ZYX,
and records a local retrospective comparison in ``metrics.json``.
The recorded precision was 0.976999 and recall was 0.968435. Floating-point
differences across hardware and libraries can change merges.

Keep reference labels out of model and parameter selection.
``pytc-bench eval`` reserves the held-out test split for the external
evaluator. Follow the `submission instructions <https://github.com/PytorchConnectomics/pytc-bench#snemi>`_
for an official challenge result.

ONNX inference
--------------

The `ONNX model <https://huggingface.co/pytc/tutorial/resolve/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/neuron_snemi/neuron_snemi.onnx>`_
accepts normalized float32 ``image`` patches of shape ``[N, 1, 32, 160, 160]``
and returns raw ``logits`` of shape ``[N, 12, 32, 160, 160]``. Apply sigmoid
to obtain probabilities. The graph covers the network only. Window
normalization, stitching, view averaging and decoding run outside the graph.
