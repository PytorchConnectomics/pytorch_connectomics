# SNEMI3D neuron segmentation

[neuron_snemi.yaml](neuron_snemi.yaml) configures the XY E1 model, a MedNeXt-S
network that processes the two finest levels one section at a time.

- [Download the PyTorch checkpoint and ONNX model](https://huggingface.co/pytc/tutorial/tree/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/neuron_snemi).
- [Reproduce the segmentation](../../docs/source/tutorials/neuron/snemi3d.rst) from data download through decoding and evaluation.

The [recorded result](https://github.com/PytorchConnectomics/pytc-bench/blob/5648fc9a6130a7373943ee6ee894ea44840d46c4/README.md#recorded-snemi3d-result-2026-12-19)
was **0.027302 adapted Rand error** on the challenge test crop. This result was
selected retrospectively from several configurations tested on that volume.
