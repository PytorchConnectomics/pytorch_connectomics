# PyTorch Connectomics Documentation

Sphinx documentation source for PyTorch Connectomics (published at
https://connectomics.readthedocs.io from `.readthedocs.yaml`).

## Quick Start

```bash
conda activate pytc
pip install -e .
pip install -r docs/requirements.txt

cd docs
make html              # build into docs/build/html/index.html
make clean && make html
make linkcheck         # check external/internal links
```

For live-reload, structure, API autodoc conventions, and troubleshooting, see
[UPDATING_DOCS.md](UPDATING_DOCS.md).

## Links

- **Live Docs**: https://connectomics.readthedocs.io
- **GitHub**: https://github.com/PytorchConnectomics/pytorch_connectomics
- **Paper**: https://arxiv.org/abs/2112.05754
