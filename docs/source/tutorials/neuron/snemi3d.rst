SNEMI3D neuron segmentation
===========================

The SNEMI3D challenge uses electron microscopy with 30 nm section spacing
and 6 nm in-plane pixels. The XY E1 model processes the two finest MedNeXt-S
levels independently in each section, including normalization, downsampling
and upsampling. The coarser blocks combine sections in 3D.

The `recorded result <https://github.com/PytorchConnectomics/pytc-bench/blob/2a1285cac5748e5852f8967422a1848605eda1ad/README.md#recorded-snemi3d-result-2026-12-19>`_
is **0.027302 adapted Rand error** on the challenge test crop. This is a
retrospective result selected from multiple configurations compared on that
test volume. Use the released checkpoint and the full recipe below for
this comparison.

Get the model and data
----------------------

Run these commands from a PyTC checkout with the GPU training dependencies
installed, including MedNeXt. The public data archive includes the test
image and a separate label file. Prediction and decoding use the image alone.

.. code-block:: bash

   python scripts/download_data.py snemi
   curl -fL https://huggingface.co/pytc/tutorial/resolve/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/neuron_snemi/neuron_snemi.ckpt -o neuron_snemi.ckpt
   echo 'd39b20cb7867d6bd3c3c00d757bd063c784bfb618ba47036d13cec36dc49d903  neuron_snemi.ckpt' | sha256sum -c -

Build the decoder
-----------------

The three ABISS executables need CMake, a C++20 compiler, OpenMP, TBB and
Boost (iostreams and system). Enable size extraction so that the region
graph includes the counts required by the agglomerator.

.. code-block:: bash

   git clone https://github.com/PytorchConnectomics/abiss.git
   git -C abiss checkout 4f484fce8698735b5b7ffb0c64cc7b65baa8f3c4
   cmake -S abiss -B abiss/build -DCMAKE_BUILD_TYPE=Release -DEXTRACT_SIZE=ON -DCMAKE_DISABLE_FIND_PACKAGE_absl=TRUE
   cmake --build abiss/build --target ws acme agg -j 3

Predict and segment
-------------------

Use a CUDA GPU for the full volume. The original prediction process peaked
at about 45 GB of host memory. Leave space for the saved affinities and
ABISS temporary files in the output directory.

.. code-block:: bash

   python scripts/reproduce_snemi.py \
       --config tutorials/neuron_snemi/neuron_snemi.yaml \
       --checkpoint neuron_snemi.ckpt --abiss-build abiss/build \
       --output-dir outputs/snemi-xy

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

For a local retrospective comparison with the reference labels, run the
separate evaluator once the prediction is fixed. The challenge crop is
``[25:75, 97:928, 97:928]`` in ZYX. The recorded precision was 0.976999
and recall was 0.968435. Floating-point differences across hardware and
libraries can change merges. Keep test labels out of model and parameter
selection.

.. code-block:: bash

   python scripts/evaluate_snemi3d.py outputs/snemi-xy/test-input.h5 \
       --ground-truth datasets/SNEMI/test-labels.h5 --crop challenge \
       --output outputs/snemi-xy/metrics.tsv --fail-on-skip

Train or use ONNX
-----------------

Training uses all 100 labeled training sections, 20 patches per GPU on two
GPUs and 80 epochs of 200 updates. The model predicts 12 DeepEM affinities
with balanced binary cross-entropy and no deep supervision. The published
checkpoint contains the step 16,000 exponential moving average (EMA) weights
and omits optimizer state.

.. code-block:: bash

   python scripts/main.py --config tutorials/neuron_snemi/neuron_snemi.yaml --mode train

The `ONNX model <https://huggingface.co/pytc/tutorial/resolve/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/neuron_snemi/neuron_snemi.onnx>`_
accepts normalized float32 ``image`` patches of shape ``[N, 1, 32, 160, 160]``
and returns raw ``logits`` of shape ``[N, 12, 32, 160, 160]``. Apply sigmoid
to obtain probabilities. The graph covers the network only. Window
normalization, stitching, view averaging and decoding run outside the graph.
