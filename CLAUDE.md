# PyTorch Connectomics

Read [AGENTS.md](AGENTS.md) for architecture, package ownership, strict config,
and the execution contract. This public repository ships the library, public
workflows, and general tools (private research workflows live separately).

## Quick Commands

Use conda env `pytc` (never install into `base`).

```bash
conda run -n pytc python -m build
conda run -n pytc python scripts/main.py --demo  # installed CLI also supports pytc-demo
conda run -n pytc python -m pytest tests -q
conda run -n pytc python scripts/validate_tutorial_configs.py --glob 'tutorials/*.yaml' --glob 'tutorials/**/*.yaml'
python3 scripts/lint_agent_docs.py
conda run -n pytc ruff check <changed_py_files>
conda run -n pytc ruff format --check <changed_py_files>
conda run -n pytc mypy --config-file .github/mypy_changed.ini <changed_py_files>
```

Keep diffs narrow, preserve user edits, avoid compatibility facades or
undeclared config reads, and report skipped checks explicitly.
