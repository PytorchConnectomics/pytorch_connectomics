# AGENTS.md

Execution contract for PyTorch Connectomics (PyTC). `CLAUDE.md` is a quick command pointer; follow this file when they differ.

## Project & Stack

Public EM segmentation library and public workflows.
- **Lightning** (training, DDP, precision, callbacks, checkpoints), **MONAI** (transforms, models, losses, metrics), **Hydra/OmegaConf** strict dataclass schemas.
- **CLIs**: `pytc-demo`, `pytc` (`connectomics/cli.py`), `pytc-download` (`connectomics/data/download.py`); `scripts/main.py` is a thin shim; dispatch lives in `connectomics/runtime/`.

## Refactor Contract

Public v6 contracts
- **One owner**: delete duplicate import paths, facades, and shims.
- **Strict config**: unknown keys and removed fields raise; no `getattr(cfg.x, "old_field", default)` ghost reads.
- **Stage separation**: `train -> infer -> decode -> evaluate -> tune` (test mode wraps stage APIs).
- **Explicit public API**: keep `__all__` intentional; update API snapshot tests on export changes.
- **No hidden orchestration** in `scripts/main.py`; put dispatch in `runtime/` or the owning package.

## Package Ownership & Boundaries

- `connectomics/config/`: schema, YAML load, profiles/templates, stage resolution (no domain imports)
- `connectomics/utils/`: cross-domain primitives only (zero `connectomics.*` imports)
- `connectomics/data/`: IO, datasets, transforms, augmentation, targets, sampling, splitting
- `connectomics/chunked/`: chunk grid, halo, manifest, chunked processor & skeleton
- `connectomics/models/`: architecture registry, model/loss factories, loss metadata, regularization
- `connectomics/metrics/`: reusable metrics only (no file-backed evaluation)
- `connectomics/training/`: Lightning modules, datamodules, callbacks, optimizers, schedulers, losses
- `connectomics/inference/`: volume prediction, TTA, sliding-window/chunked raw artifacts
- `connectomics/decoding/`: prediction -> seg/synapse artifacts, decoder registry, postprocessing
- `connectomics/evaluation/`: file-backed metrics, NERL/ERL, reports (no Lightning private methods)
- `connectomics/runtime/`: CLI setup, preflight, dispatch, checkpoints, naming, sharding, tuning
- `connectomics/playbooks/`: cube decode playbooks (`cube_decode.py`)

- `connectomics/augment/` handles native augmentation.
- `connectomics/error_correction/` owns segmentation repair.

Guardrails: `tests/unit/test_v2_boundaries.py`, `tests/unit/test_v3_guardrails.py`, `tests/unit/test_no_lab_references.py`, `tests/unit/test_doc_references.py`, `tests/unit/test_agent_docs.py`.

## Config Rules

- Tutorial YAMLs `_base_` `connectomics/config/all_profiles.yaml`; section registries live in `connectomics/config/profiles/*.yaml` (`*.profile`).
- Decoding lists use `template:` from `connectomics/config/templates/*.yaml` (no `decoding_profile` or `- profile: decoding_*`).
- Explicit keys/lists override profiles. Keep top-level `inference`, `decoding`, `evaluation` separate; example absolute paths start with `/path/to/`.
- All tutorial YAMLs must pass `scripts/validate_tutorial_configs.py`.

## Environment, Verification & Git Safety

Use `conda run -n pytc ...`; never install into `base` or add unapproved runtime deps. Run focused checks and report skipped ones:

```bash
conda run -n pytc python scripts/main.py --demo
conda run -n pytc pytest -q
conda run -n pytc python scripts/validate_tutorial_configs.py --glob 'tutorials/*.yaml' --glob 'tutorials/**/*.yaml'
python3 scripts/lint_agent_docs.py
conda run -n pytc ruff check <changed_py_files>
conda run -n pytc ruff format --check <changed_py_files>
conda run -n pytc mypy --config-file .github/mypy_changed.ini <changed_py_files>
```

Keep diffs narrow (no repo-wide format churn). Preserve user edits in dirty worktrees; no destructive git commands or unrequested branches; one concern per commit. Docs: `docs/README.md`, `docs/UPDATING_DOCS.md`.

## Agent Prompts & Extension Hooks

Use `prompts/RUN_TUTORIAL.md` via `scripts/tutorial.py`.

Interactive `just` recipes:
- `prompts/INSTALL.md`: `just install-claude` / `just install-codex`
- `prompts/ADD_DATASET.md`: `just add-dataset-claude` / `just add-dataset-codex`
- `prompts/ADD_ARCH.md`: `just add-arch-claude` / `just add-arch-codex`
- `prompts/DEBUG_TUTORIAL.md`: `just debug-tutorial-claude` / `just debug-tutorial-codex`

Extend via `@register_architecture` / `list_architectures()` in `connectomics/models/architectures/` and `register_decoder(name, fn)` in `connectomics/decoding/registry.py`.
