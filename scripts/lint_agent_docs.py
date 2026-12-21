#!/usr/bin/env python3
"""Pure-stdlib contract and documentation linter for PyTorch Connectomics."""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from pathlib import Path

AGENTS_MAX_BYTES = 4500
CLAUDE_MAX_BYTES = 1200

AGENT_DOCS = (
    "AGENTS.md",
    "CLAUDE.md",
    "docs/README.md",
    "docs/UPDATING_DOCS.md",
    "llms.txt",
)

# Paths referenced inside docs/README.md and docs/UPDATING_DOCS.md relative to docs/.
DOCS_RELATIVE_RE = re.compile(r"(?<![\w/.-])(source/[A-Za-z0-9_./-]+)(?![\w.-])")

REPO_PATH_RE = re.compile(
    r"(?<![\w/.-])("
    r"(?:connectomics|scripts|tests|prompts|tutorials|docs|\.github)/[A-Za-z0-9_.*{}<>/-]+"
    r"|\.readthedocs\.ya?ml|pyproject\.toml|justfile"
    r"|AGENTS\.md|CLAUDE\.md|README\.md|QUICKSTART\.md|INSTALLATION\.md|TROUBLESHOOTING\.md"
    r")(?![\w.-])"
)

JUST_RECIPE_RE = re.compile(r"\bjust\s+([a-z][a-z0-9_-]*)")

# Pure-AST architectural boundaries (source_subpkg -> forbidden_target_subpkgs).
FORBIDDEN_IMPORT_EDGES: dict[str, tuple[str, ...]] = {
    "utils": (
        "chunked",
        "config",
        "data",
        "decoding",
        "evaluation",
        "inference",
        "metrics",
        "models",
        "playbooks",
        "runtime",
        "training",
    ),
    "config": (
        "data",
        "decoding",
        "evaluation",
        "inference",
        "metrics",
        "models",
        "training",
    ),
    "models": (
        "data",
        "decoding",
        "evaluation",
        "inference",
        "metrics",
        "runtime",
        "training",
    ),
    "metrics": (
        "decoding",
        "evaluation",
        "inference",
        "models",
        "runtime",
        "training",
    ),
    "chunked": ("decoding", "evaluation", "inference", "runtime", "training"),
    "inference": ("decoding", "evaluation", "training"),
    "decoding": ("evaluation", "training"),
    "evaluation": ("inference", "training"),
}

# Build output directories intentionally absent in clean checkouts.
ALLOWED_ABSENT_PREFIXES = ("docs/build/", "source/generated/")


def check_steering_budgets(repo: Path) -> list[str]:
    errors: list[str] = []
    for rel, limit in (("AGENTS.md", AGENTS_MAX_BYTES), ("CLAUDE.md", CLAUDE_MAX_BYTES)):
        path = repo / rel
        if not path.is_file():
            errors.append(f"Missing steering file: {rel}")
            continue
        size = path.stat().st_size
        if size > limit:
            errors.append(f"{rel} is {size} bytes (budget <= {limit})")
    return errors


def check_doc_paths(repo: Path) -> list[str]:
    errors: list[str] = []
    for rel in AGENT_DOCS:
        doc = repo / rel
        if not doc.is_file():
            errors.append(f"Missing agent doc: {rel}")
            continue
        for lineno, raw_line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            line = re.sub(r"https?://[^\s<>\"'`)]+", "", raw_line)
            for match in REPO_PATH_RE.finditer(line):
                ref = match.group(1).rstrip(".,:;")
                if any(ch in ref for ch in ("<", ">", "*", "{", "}")):
                    continue
                if any(ref.startswith(p) for p in ALLOWED_ABSENT_PREFIXES):
                    continue
                if not (repo / ref.rstrip("/")).exists():
                    errors.append(f"{rel}:{lineno}: broken repo path '{ref}'")
            if rel.startswith("docs/"):
                for match in DOCS_RELATIVE_RE.finditer(line):
                    ref = match.group(1).rstrip(".,:;")
                    if any(ch in ref for ch in ("<", ">", "*", "{", "}")):
                        continue
                    if any(ref.startswith(p) for p in ALLOWED_ABSENT_PREFIXES):
                        continue
                    if not (repo / "docs" / ref.rstrip("/")).exists():
                        errors.append(f"{rel}:{lineno}: broken docs-relative path '{ref}'")
    return errors


def check_package_ownership_and_prompts(repo: Path) -> list[str]:
    errors: list[str] = []
    agents_path = repo / "AGENTS.md"
    if not agents_path.is_file():
        return []
    agents_text = agents_path.read_text(encoding="utf-8")

    # Every top-level package under connectomics/ must be documented in AGENTS.md.
    pkg_root = repo / "connectomics"
    for child in sorted(pkg_root.iterdir()):
        if child.is_dir() and not child.name.startswith((".", "_")):
            marker = f"connectomics/{child.name}/"
            if marker not in agents_text:
                errors.append(f"AGENTS.md missing top-level package ownership entry '{marker}'")

    # Every prompt file under prompts/*.md must be listed in AGENTS.md.
    prompts_dir = repo / "prompts"
    if prompts_dir.is_dir():
        for prompt in sorted(prompts_dir.glob("*.md")):
            rel = prompt.relative_to(repo).as_posix()
            if rel not in agents_text:
                errors.append(f"AGENTS.md missing prompt entry '{rel}'")

    # Every `just <recipe>` referenced in AGENTS.md must exist in justfile.
    justfile = repo / "justfile"
    if justfile.is_file():
        defined = set(
            re.findall(r"^([a-zA-Z][a-zA-Z0-9_-]*)(?:\s+[^:]*)?:", justfile.read_text(), re.M)
        )
        for lineno, line in enumerate(agents_text.splitlines(), 1):
            for match in JUST_RECIPE_RE.finditer(line):
                recipe = match.group(1)
                if recipe not in defined:
                    errors.append(f"AGENTS.md:{lineno}: unknown just recipe '{recipe}'")

    return errors


def check_cli_entrypoints_and_registries(repo: Path) -> list[str]:
    errors: list[str] = []
    pyproject = repo / "pyproject.toml"
    agents_text = (repo / "AGENTS.md").read_text(encoding="utf-8")

    if pyproject.is_file():
        scripts = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["scripts"]
        for cli_name, target in scripts.items():
            module_path, func_name = target.split(":", 1)
            if f"`{cli_name}`" not in agents_text:
                errors.append(f"AGENTS.md missing console script `{cli_name}` from pyproject.toml")
            mod_file = repo / Path(*module_path.split(".")).with_suffix(".py")
            if not mod_file.is_file():
                errors.append(f"pyproject.toml script '{cli_name}' target missing: {mod_file.name}")
                continue
            tree = ast.parse(mod_file.read_text(encoding="utf-8"), filename=str(mod_file))
            defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
            if func_name not in defs:
                errors.append(
                    f"pyproject.toml script '{cli_name}': '{func_name}' not defined in "
                    f"{mod_file.relative_to(repo).as_posix()}"
                )

    # Verify config/all_profiles.yaml _base_ targets exist.
    all_profiles = repo / "connectomics" / "config" / "all_profiles.yaml"
    if not all_profiles.is_file():
        errors.append("Missing connectomics/config/all_profiles.yaml")
    else:
        for lineno, line in enumerate(all_profiles.read_text(encoding="utf-8").splitlines(), 1):
            m = re.match(r"^\s*-\s+([A-Za-z0-9_./-]+\.yaml)\s*$", line)
            if m:
                target = all_profiles.parent / m.group(1)
                if not target.is_file():
                    errors.append(
                        f"connectomics/config/all_profiles.yaml:{lineno}: missing '{m.group(1)}'"
                    )

    # Verify documented registration hooks exist via AST.
    arch_init = repo / "connectomics" / "models" / "architectures" / "__init__.py"
    if arch_init.is_file():
        src = arch_init.read_text(encoding="utf-8")
        for sym in ("register_architecture", "list_architectures"):
            if sym not in src:
                errors.append(f"connectomics/models/architectures/__init__.py missing '{sym}'")
    else:
        errors.append("Missing connectomics/models/architectures/__init__.py")

    dec_reg = repo / "connectomics" / "decoding" / "registry.py"
    if dec_reg.is_file():
        tree = ast.parse(dec_reg.read_text(encoding="utf-8"), filename=str(dec_reg))
        defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        if "register_decoder" not in defs:
            errors.append("connectomics/decoding/registry.py missing 'def register_decoder'")
    else:
        errors.append("Missing connectomics/decoding/registry.py")

    return errors


def _resolve_import(mod_name: str, is_init: bool, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    parts = mod_name.split(".")
    if not is_init:
        parts = parts[:-1]
    base = parts[: max(0, len(parts) - node.level + 1)]
    if node.module:
        base.extend(node.module.split("."))
    return ".".join(base)


def check_import_boundaries(repo: Path) -> list[str]:
    errors: list[str] = []
    pkg_root = repo / "connectomics"
    for src_pkg, forbidden in sorted(FORBIDDEN_IMPORT_EDGES.items()):
        src_dir = pkg_root / src_pkg
        if not src_dir.is_dir():
            continue
        for py in sorted(src_dir.rglob("*.py")):
            rel = py.relative_to(pkg_root)
            is_init = py.stem == "__init__"
            parts = list(rel.with_suffix("").parts)
            if is_init:
                parts = parts[:-1]
            mod_name = ".".join(["connectomics"] + parts)
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    targets = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    targets = [_resolve_import(mod_name, is_init, node)]
                else:
                    continue
                for target in targets:
                    if not target.startswith("connectomics."):
                        continue
                    dst_pkg = target.split(".")[1]
                    if dst_pkg in forbidden:
                        errors.append(
                            f"{py.relative_to(repo).as_posix()}:{node.lineno}: "
                            f"forbidden import '{target}' ({src_pkg} -> {dst_pkg})"
                        )
    return errors


def check_checkpoint_dsl_contract(repo: Path) -> list[str]:
    """Keep the documented checkpoint commands and actions executable."""
    package = repo / "connectomics/error_correction/checkpoint"
    doc = (repo / "docs/segmentation_checkpoint_dsl.md").read_text(encoding="utf-8")
    tree = ast.parse((package / "cli.py").read_text(encoding="utf-8"))
    commands = {
        call.args[0].value
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "add_parser"
        and call.args
        and isinstance(call.args[0], ast.Constant)
    }
    errors = []
    for name in ("describe", "plan", "apply", "verify", "run"):
        if name not in commands or f"`{name}`" not in doc:
            errors.append(f"Missing checkpoint command {name} in CLI or DSL documentation")
    schema = (package / "schema.py").read_text(encoding="utf-8")
    for action in (
        "split_by_anchor",
        "consolidate_same_anchor",
        "forbid_merge",
        "rebuild_local_rag",
    ):
        if action in doc and action not in schema:
            errors.append(f"Missing documented checkpoint action {action} in schema")
    return errors


def run_checks(repo: Path) -> list[str]:
    errors: list[str] = []
    errors.extend(check_steering_budgets(repo))
    errors.extend(check_doc_paths(repo))
    errors.extend(check_package_ownership_and_prompts(repo))
    errors.extend(check_cli_entrypoints_and_registries(repo))
    errors.extend(check_import_boundaries(repo))
    errors.extend(check_checkpoint_dsl_contract(repo))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify agent documentation, prompt/CLI sync, and AST package boundaries."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory (default: repo containing this script).",
    )
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    errors = run_checks(repo)
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        print(f"\n{len(errors)} doc/contract issue(s) found.", file=sys.stderr)
        return 1
    agents_bytes = (repo / "AGENTS.md").stat().st_size
    claude_bytes = (repo / "CLAUDE.md").stat().st_size
    print(
        f"OK: PyTC agent doc/contract checks passed "
        f"(AGENTS.md {agents_bytes}/{AGENTS_MAX_BYTES} B, "
        f"CLAUDE.md {claude_bytes}/{CLAUDE_MAX_BYTES} B)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
