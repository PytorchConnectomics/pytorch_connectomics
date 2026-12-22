Installation
============

Run the following commands from a checkout of PyTorch Connectomics.
The installer creates a conda environment named ``pytc`` and selects a
PyTorch build for the host. Use Linux, macOS or WSL2 on Windows.

.. code-block:: bash

    python install.py
    conda run -n pytc python scripts/check_install.py
    conda run -n pytc python scripts/main.py --demo

The demo trains a small MedNeXt on synthetic data. The default model for
new configurations is MedNeXt-S. Both are included in the package.

Development
-----------

Use ``python install.py --install-type dev`` to include testing and analysis
tools. For an existing environment with Python 3.10 through 3.12 and a
compatible PyTorch installation, install the checkout directly.

.. code-block:: bash

    python -m pip install -e .
    python scripts/check_install.py --no-gpu-run

The version constraints and extras are defined in ``pyproject.toml``.
Use ``python -m pip install -e '.[analysis]'`` for optional image processing
and evaluation tools. The ``full`` extra provides additional readers,
logging, tuning and visualization tools.

GPU training
------------

Run ``nvidia-smi`` on the training host to check the driver. If the home
directory has limited space, choose a conda environment directory on a
data filesystem. To run from a source checkout using the GPU profile, use
a separate environment and keep the checkout available.

.. code-block:: bash

    python install.py --install-type gpu --env-name pytc-gpu
    conda run -n pytc-gpu python scripts/check_install.py --gpu

Deployment
----------

Each deployment branch builds a container from its own root. The
``deploy/train`` branch trains MedNeXt using PyTorch. Export the checkpoint
on the development branch with ``scripts/export_onnx.py``. Use
``deploy/infer`` for ONNX Runtime on CPU or CUDA and ``deploy/decode``
for CPU-only ABISS decoding.

See ``deploy/README.md`` for the worker commands and ``INSTALLATION.md``
for troubleshooting. The :doc:`configuration guide <config>` covers YAML
configuration and command-line overrides.
