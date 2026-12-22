EMNeuron neuron segmentation
============================

This model segments neurons in EM volumes from new sources. It learned from
`EMNeuron <https://huggingface.co/datasets/yanchaoz/EMNeuron>`_, the ten labeled
sources of `SegNeuron <https://github.com/yanchaoz/SegNeuron>`_, at 6--9 nm in
plane and 8--50 nm between sections.

Retino2D-MedNeXt-L normalizes the contrast of each section with local divisive
normalization and two 2D convolutions, then applies a 3D MedNeXt-L. ABISS turns the
affinities into segments. PyTC then attaches enclosed and small fragments and joins
segments by mean affinity. Two large segments join only when each is the other's
clear best match.

On the three evaluation volumes from sources outside the training data, the mean
adapted Rand error is **0.1001** with ABISS alone, fixed before scoring, and
**0.0949** with the full decoder, against 0.1241 for SegNeuron. The full decoder was
designed after examining errors on those volumes, so its result is retrospective.
See the `results by volume <https://github.com/PytorchConnectomics/pytorch_connectomics/tree/master/tutorials/neuron_segneuron#results>`_.

Start in a PyTC checkout with Git, Conda, curl and a CUDA GPU.
Choose **A** for the released model or **B** for training. Both paths
use the same decoder.

.. Begin steps from scripts/tutorial.py

Set up EMNeuron on a GPU
------------------------

Run from the repository root. If you already have PyTC with MedNeXt, activate that environment and run the last two commands to install pytc-bench 0.2.0 and check the GPU.

.. code-block:: bash

   python install.py --install-type gpu --env-name pytc-gpu
   conda activate pytc-gpu
   python -m pip install --upgrade "pytc-bench @ git+https://github.com/PytorchConnectomics/pytc-bench@6785119ec38d8ee652c443af9da96ea822eff1aa"
   python scripts/check_install.py --gpu

Get the EMNeuron data
---------------------

The download has two RAR archives, about 11 GB extracted, so install ``unrar`` first. The converter writes ``train/``, ``tune/`` and ``val/`` under ``datasets/EMNeuron/``. Skip this step to segment your own volume.

.. code-block:: bash

   hf download yanchaoz/EMNeuron --repo-type dataset \
     --revision 62df92b933550cc2a5d3849fe8543191c356f2d4 --local-dir datasets/EMNeuron_raw
   (cd datasets/EMNeuron_raw && unrar x labeled.rar && unrar x valid.rar)
   python scripts/prepare_emneuron.py --src datasets/EMNeuron_raw --out datasets/EMNeuron

Option A — download the EMNeuron checkpoint
-------------------------------------------

For testing without training, download the checkpoint and confirm the checksum prints ``OK``.

.. code-block:: bash

   mkdir -p outputs/pretrained
   curl -fL 'https://huggingface.co/pytc/tutorial/resolve/0379195c0584c49f0183371cb55167acb6c4cad0/neuron_segneuron/neuron_segneuron.ckpt' \
     -o outputs/pretrained/neuron_segneuron.ckpt
   echo 'fedaf36f77921eabc266c039bbf26f00ffde8fde42e4efe7bc1e495701c9ffda  outputs/pretrained/neuron_segneuron.ckpt' | sha256sum -c -

Option B — train on EMNeuron from scratch
-----------------------------------------

Training saves ``outputs/neuron_segneuron/<timestamp>/checkpoints/step=00200000.ckpt``. To test your model, use that file as ``--checkpoint`` in the test command.

.. code-block:: bash

   python scripts/main.py --config tutorials/neuron_segneuron/neuron_segneuron.yaml --mode train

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

Use a fresh output directory. Pass one or more uint8 ZYX volumes with dark membranes, at about 6–9 nm in x and y and 8–50 nm in z. The runner averages 16 views, then runs ABISS and PyTC agglomeration. It reads only the images.

.. code-block:: bash

   python scripts/segment_emneuron.py \
     datasets/EMNeuron/val/{Harris,Ionsem,MicronsB}_img.h5 \
     --config tutorials/neuron_segneuron/neuron_segneuron.yaml \
     --checkpoint outputs/pretrained/neuron_segneuron.ckpt \
     --abiss-home abiss --output-dir outputs/emneuron

Score the fixed segmentation
----------------------------

The scorer reports adapted Rand error and variation of information as SegNeuron computes them (``vi_old`` uses the paper's normalization).

.. code-block:: bash

   for v in Harris Ionsem MicronsB; do
     python scripts/evaluate_emneuron.py --volume $v \
       --seg outputs/emneuron/${v}_seg.h5 \
       --gt datasets/EMNeuron_raw/valid/OutofDistribution/$v/label.tif \
       --out outputs/emneuron/scores.tsv
   done

To :doc:`use a coding agent <../running>`, print a prompt with ``python scripts/tutorial.py emneuron test --prompt``.

.. End tutorial steps
