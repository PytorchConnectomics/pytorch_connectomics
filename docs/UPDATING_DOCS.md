# Updating PyTorch Connectomics Documentation

Sphinx documentation workflow for PyTorch Connectomics v2.0+.

## Layout

```text
docs/
├── README.md                    # Quick-start build pointer
├── UPDATING_DOCS.md             # This workflow guide
├── Makefile                     # Sphinx build targets (html, clean, linkcheck)
├── requirements.txt             # Sphinx + pytorch-sphinx-theme dependencies
└── source/
    ├── conf.py                  # Sphinx configuration
    ├── index.rst                # Main documentation index & toctree
    ├── notes/                   # Guides: installation, config, dataloading, axis_order, malis, faq
    ├── tutorials/               # neuron/, mito/, synapse/, artifact.rst, wrinkle.rst
    ├── modules/                 # API autosummary: data, lightning, metrics, model, utils
    ├── external/                # neuroglancer.rst
    ├── about/                   # team.rst
    ├── _static/                 # CSS and images
    └── _templates/              # Jinja/HTML theme templates
```

ReadTheDocs builds automatically on push using `.readthedocs.yaml` and
`docs/requirements.txt`.

## Prerequisites & Build

```bash
conda activate pytc
pip install -e .                 # required for Sphinx autodoc (`import connectomics`)
pip install -r docs/requirements.txt

cd docs
make clean && make html          # outputs to docs/build/html/index.html
make html 2>&1 | grep -i warning # verify zero warnings
make linkcheck                   # verify links
```

Optional local preview & watch mode:

```bash
pip install sphinx-autobuild
cd docs && sphinx-autobuild source build/html    # http://127.0.0.1:8000
# or serve a built tree:
cd docs/build/html && python3 -m http.server 8000
```

## Adding or Updating Pages

1. Add or edit `.rst` files under `source/notes/`, `source/tutorials/`, or
   `source/modules/`.
2. Register new pages in `source/index.rst` under the matching `.. toctree::`
   block (omit the `.rst` suffix).
3. For API pages, document public symbols in Python docstrings and expose them
   via `.. autosummary::` under `source/modules/`. Use accurate Sphinx roles:
   - `:func:`connectomics.models.build.build_model``
   - `:func:`connectomics.config.load_config``
   - `:mod:`connectomics.training.lightning``
4. Keep code snippets aligned with current v2/v3 entry points
   (`scripts/main.py --config tutorials/minimal.yaml`, `pytc`, and Hydra/OmegaConf
   YAML schemas under `connectomics/config/`).

## Common Build Issues

- **Module not found**: run `pip install -e .` inside the active `pytc` env.
- **Theme not found**: run `pip install -r docs/requirements.txt`.
- **Broken cross-references**: fix the target role/path or add third-party
  exclusions to `nitpick_ignore` in `source/conf.py`.
- **Stale autosummary stubs**: run `make clean && rm -rf source/generated/ && make html`.

## Pre-Commit Checklist

- [ ] `cd docs && make clean && make html` succeeds without new warnings
- [ ] `make linkcheck` has no broken links
- [ ] New pages are listed in `source/index.rst` and match actual files in `source/`
- [ ] Code/CLI examples match current `connectomics/` APIs and `tutorials/` configs
- [ ] `python3 scripts/lint_agent_docs.py` passes
