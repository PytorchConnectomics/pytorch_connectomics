# PyTC tutorials

For a complete example, start with [SNEMI3D](neuron_snemi/README.md),
[EMNeuron](neuron_segneuron/README.md) or [Lucchi++](mito_lucchi++/README.md). Each guide covers data, pretrained
weights, training from scratch, and testing. See the
[online guide](https://pytorchconnectomics.github.io/pytorch_connectomics/tutorials/running.html)
for a walkthrough.

## Print a command or an agent prompt

These three tutorials share a command generator. It prints the available
stages, a Bash example, or a prompt suitable for any coding agent.

```bash
python scripts/tutorial.py snemi
python scripts/tutorial.py lucchi++ train
python scripts/tutorial.py snemi test --prompt
```

Running the printer leaves datasets and models untouched.
Lucchi++ evaluates during `test`. For SNEMI3D, run `decoder` once to build
ABISS, then use `test` to segment and `score` for the final comparison.

## Catalog

Run a workflow from the repository root after installing PyTC and obtaining its data:

```bash
python scripts/main.py --config tutorials/mito_lucchi++/mito_lucchi++.yaml
```

| Workflow | Config | Model upload (`pytc/tutorial`) |
|---|---|---|
| Synthetic CPU demo | `tutorials/minimal.yaml` (`pytc --demo`) | — (demo) |
| [Lucchi++ mitochondria](mito_lucchi++/README.md) | [`tutorials/mito_lucchi++/mito_lucchi++.yaml`](mito_lucchi++/mito_lucchi++.yaml) | [MedNeXt-S](https://huggingface.co/pytc/tutorial/tree/main/mito_lucchi%2B%2B) |
| MitoEM human, rat, joint | `tutorials/mitoEM/H.yaml`, `tutorials/mitoEM/R.yaml`, `tutorials/mitoEM/HR.yaml` | `mitoEM/` (pending) |
| MitoLab mitochondria | `tutorials/mito_mitolab.yaml` | `mito_mitolab/` (pending) |
| BetaSeg mitochondria | `tutorials/mito_betaseg.yaml` | `mito_betaseg/` (pending) |
| [SNEMI3D neurons](neuron_snemi/README.md) | [`tutorials/neuron_snemi/neuron_snemi.yaml`](neuron_snemi/neuron_snemi.yaml) | [EMA checkpoint and ONNX](https://huggingface.co/pytc/tutorial/tree/0172b92c42cefcc5519ca9b67abc2c2f4420b68b/neuron_snemi) |
| NISB neurons | `tutorials/neuron_nisb/base_banis.yaml`, `tutorials/neuron_nisb/base_banis+.yaml` | [`neuron_nisb/`](https://huggingface.co/pytc/tutorial/tree/main/neuron_nisb) (uploaded) |
| [EMNeuron neurons](neuron_segneuron/README.md) | [`tutorials/neuron_segneuron/neuron_segneuron.yaml`](neuron_segneuron/neuron_segneuron.yaml) | [EMA checkpoint and ONNX](https://huggingface.co/pytc/tutorial/tree/fdd1539749ab4f68da2e78382d5c5ad4971b2638/neuron_segneuron) |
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

## Add a tutorial to the generator

Keep model parameters, data paths and training schedules in the YAML.
Register the download key, display name, config, Sphinx page, checkpoint
filename and SHA-256 in [`scripts/tutorial.py`](../scripts/tutorial.py).
The default test uses PyTC's `--mode test`. Supply a custom test function
only for a pipeline with additional steps, as in SNEMI3D.

Copy the begin and end markers from the Lucchi++ README and Sphinx page.
Write dataset-specific notes outside them. Run `python scripts/tutorial.py --write`
to fill both sections and `python scripts/tutorial.py --check` to detect drift.
The [shared prompt](../prompts/RUN_TUTORIAL.md) uses the same step definitions.
