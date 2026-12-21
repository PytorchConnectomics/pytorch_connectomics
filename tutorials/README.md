# Tutorial configs

Run a workflow from the repository root after installing PyTC and obtaining its data:

```bash
python scripts/main.py --config tutorials/mito_lucchi++/mito_lucchi++.yaml
```

| Workflow | Config | Model upload (`pytc/tutorial`) |
|---|---|---|
| Synthetic CPU demo | `tutorials/minimal.yaml` (`pytc --demo`) | — (demo) |
| Lucchi++ mitochondria | `tutorials/mito_lucchi++/mito_lucchi++.yaml` | [`mito_lucchi++/`](https://huggingface.co/pytc/tutorial/tree/main/mito_lucchi%2B%2B) (uploaded) |
| MitoEM human, rat, joint | `tutorials/mitoEM/H.yaml`, `tutorials/mitoEM/R.yaml`, `tutorials/mitoEM/HR.yaml` | `mitoEM/` (pending) |
| MitoLab mitochondria | `tutorials/mito_mitolab.yaml` | `mito_mitolab/` (pending) |
| BetaSeg mitochondria | `tutorials/mito_betaseg.yaml` | `mito_betaseg/` (pending) |
| [SNEMI3D neurons](../docs/source/tutorials/neuron/snemi3d.rst) | [`tutorials/neuron_snemi/neuron_snemi.yaml`](neuron_snemi/neuron_snemi.yaml) | [EMA checkpoint and ONNX](https://huggingface.co/pytc/tutorial/tree/d30a3e9b212a59fc219bf2a72e727f0c48365a7c/neuron_snemi) |
| NISB neurons | `tutorials/neuron_nisb/base_banis.yaml`, `tutorials/neuron_nisb/base_banis+.yaml` | [`neuron_nisb/`](https://huggingface.co/pytc/tutorial/tree/main/neuron_nisb) (uploaded) |
| EMNeuron neurons (SegNeuron split) | `tutorials/neuron_segneuron/banis+.yaml` | [`neuron_segneuron/`](https://huggingface.co/pytc/tutorial/tree/main/neuron_segneuron) (uploaded) |
| Marmoset dLGN: decode and tune a precomputed affinity layer | `tutorials/neuron_dlgn/decode_aff.py` (script, see its README) | — (decode-only) |
| NucMM nuclei | `tutorials/nuc_nucmm-z.yaml` | `nuc_nucmm-z/` (pending) |
| CREMI synapses | `tutorials/syn_cremi.yaml` | `syn_cremi/` (pending) |
| Vesicles | `tutorials/vesicle_xm.yaml` | `vesicle_xm/` (pending) |
| External ABISS decoding | `tutorials/basics/decoding_abiss.yaml` | — (decode-only) |
| waterz decoding | `tutorials/waterz_decoding.yaml` | — (decode-only) |

- **Model uploads:** Upload trained tutorial checkpoints to
  [`https://huggingface.co/pytc/tutorial/tree/main`](https://huggingface.co/pytc/tutorial/tree/main)
  under the matching tutorial folder above.
- **Data & evaluation management:** Managed in
  [`pytc-bench`](https://github.com/PytorchConnectomics/pytc-bench).

Use `python scripts/download_data.py --list` for available public downloads.
Downloader layouts are relative to `datasets/`; replace `/path/to/` placeholders
in other workflows with your local data and external-tool locations.

Shared recipes `tutorials/banis.yaml`, `tutorials/banis+.yaml`,
`tutorials/mitoEM/common.yaml`, and `tutorials/neuron_nisb/dataset.yaml` supply
base settings and are composed by their dataset workflows.

## Config composition

`_base_` accepts a path or a list of paths, resolved relative to the current YAML.
Top-level recipes inherit `connectomics/config/all_profiles.yaml` for the shared
section registries in `connectomics/config/profiles/` and list templates in
`connectomics/config/templates/`. Select section profiles at `*.profile` and
list templates with `template:`. Explicit keys override profile values; explicit
lists replace profile lists.

## Validation

The validator checks every tutorial YAML by default, including shared recipes.
It rejects unknown or removed schema keys and absolute paths outside `/path/to/`.
No workflow is exempt from loading and runtime-coherence checks.

```bash
python scripts/validate_tutorial_configs.py
python scripts/validate_tutorial_configs.py --glob 'tutorials/*.yaml' --glob 'tutorials/**/*.yaml'
```

Supplying `--glob` replaces the default patterns.
