"""Audit every public source, including additions waiting for Git review."""

import ast
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SELF = "tests/unit/test_no_lab_references.py"
GENERATED = {".pytest_cache", ".mypy_cache", ".ruff_cache", "__pycache__"}
PRIVATE = (
    "/projects/weilab",
    "/data/donglai",
    "/home/donglai",
    "weidf",
    "liupeng",
    "moritz",
    "pinky",
    "seuron",
    "handoff_",
    "liconn",
    "dispim",
    "research/projects/",
    "snemi_benchmark",
    "run_abiss_volume",
    "pytorch_connectomics_msi",
    "slurm_launcher",
    "neuron_snemi_gcloud",
    "neuron_axon",
    "neuron_segem",
    "decode_large_worker.sh",
    "waterz_decoding_large",
    "fiber_linghu26.yaml",
    "mito_betaseg_banis_",
    "neuron_snemi_v1.yaml",
    "neuron_snemi_xy_bn.yaml",
    "neuron_snemi_xy_fast.yaml",
    "snemi_cpu_preflight",
    "dev/zebrafinch",
    "dev/nisb",
    "lib/em_erl",
    "lib/waterz",
)
SPECIMEN = "j0126"
ABISS_LIBRARY = "lib/abiss"
WORKFLOW_TERMS = (SPECIMEN, "zebrafinch", "matchguard", "gtfree", "arm0_96", ABISS_LIBRARY)
PATTERN = re.compile(
    "|".join(map(re.escape, PRIVATE + WORKFLOW_TERMS)) + r"|lessons(?:\.md)?\s+L\d+", re.I
)
EXCLUDED_PATH = re.compile(
    r"\.sbatch$|(?:^|/)(?:sbatch_|snemi_.*preflight"
    r"|sdt_precompute|test_crumb_links\.py|test_merge_only_oracle\.py"
    r"|\.gcloudignore)"
    r"|^tutorials/decoding/decoding_abiss\.yaml$"
    r"|^scripts/(?:cc3d_chunks|crop_nisb|downsample_nisb|skeleton_precompute|"
    r"verify_abiss_edge_storage|error_analysis_seg_nerl|nucleus_.*)\.py$",
    re.I,
)

# Only the original 22 modules belong to the published workflow. New modules
# in the same package receive no exceptions.
RELOCATED = {
    "connectomics/error_correction/__init__.py",
    "connectomics/error_correction/affinity.py",
    "connectomics/error_correction/aggregate_contacts.py",
    "connectomics/error_correction/artifacts.py",
    "connectomics/error_correction/boundary.py",
    "connectomics/error_correction/candidates.py",
    "connectomics/error_correction/cascade.py",
    "connectomics/error_correction/contacts.py",
    "connectomics/error_correction/junction_features.py",
    "connectomics/error_correction/morphology.py",
    "connectomics/error_correction/postprocess.py",
    "connectomics/error_correction/resolve.py",
    "connectomics/error_correction/resolve_v2.py",
    "connectomics/error_correction/resolve_v3.py",
    "connectomics/error_correction/resolve_v4.py",
    "connectomics/error_correction/resolve_v5.py",
    "connectomics/error_correction/resolve_v7.py",
    "connectomics/error_correction/sizes.py",
    "connectomics/error_correction/skeleton_paths.py",
    "connectomics/error_correction/skeletonize.py",
    "connectomics/error_correction/split_links.py",
    "connectomics/error_correction/workflow.py",
}
J0126_WORKFLOW = {
    *RELOCATED,
    "connectomics/data/keep_mask.py",
    "connectomics/playbooks/README.md",
    "connectomics/playbooks/cube_decode.py",
    "connectomics/runtime/abiss_chunk.py",
    "scripts/build_j0126_keep_mask.py",
    "scripts/evaluate_j0126.py",
    "scripts/run_j0126.py",
    "tests/fixtures/playbook_baseline/j0126.json",
    "tests/unit/test_abiss_chunk_executor.py",
    "tests/unit/test_cube_playbook.py",
    "tests/unit/test_error_correction_workflow.py",
    "tests/unit/test_keep_mask.py",
    "tutorials/_base/abiss.yaml",
    "tutorials/neuron_j0126/1_train.yaml",
    "tutorials/neuron_j0126/2_infer.yaml",
    "tutorials/neuron_j0126/3_abiss.yaml",
    "tutorials/neuron_j0126/4_error_correction.yaml",
    "tutorials/neuron_j0126/CLEANUP.md",
    "tutorials/neuron_j0126/README.md",
    "tutorials/neuron_j0126/RESOURCE.md",
    "tutorials/neuron_j0126/params.yaml",
    "tutorials/neuron_j0126/run_everything.sh",
}
ABISS_PATHS = {
    "connectomics/runtime/abiss_chunk.py",
    "tutorials/_base/abiss.yaml",
    "tutorials/neuron_j0126/3_abiss.yaml",
    "tutorials/neuron_j0126/README.md",
    "tutorials/neuron_j0126/run_everything.sh",
}
DATASET = "J0126-sbem"


def _detector_positions() -> set[tuple[int, int]]:
    """Limit detector exceptions to the exact AST positions of its constants and names."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    positions = set()
    literals = {*PRIVATE, *WORKFLOW_TERMS, *J0126_WORKFLOW, DATASET}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or not isinstance(stmt.targets[0], ast.Name):
            continue
        if stmt.targets[0].id not in {
            "PRIVATE",
            "SPECIMEN",
            "ABISS_LIBRARY",
            "WORKFLOW_TERMS",
            "ABISS_PATHS",
            "DATASET",
            SPECIMEN.upper() + "_WORKFLOW",
        }:
            continue
        for node in ast.walk(stmt.value):
            if isinstance(node, ast.Constant) and node.value in literals:
                for match in PATTERN.finditer(node.value):
                    positions.add((node.lineno, node.col_offset + 1 + match.start()))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == SPECIMEN.upper() + "_WORKFLOW":
            positions.add((node.lineno, node.col_offset))
    return positions


DETECTOR_POSITIONS = _detector_positions()


def _allowed(name: str, match: re.Match[str], number: int = 0) -> bool:
    token = match.group().lower()
    line = match.string
    if name == SELF:
        return (number, match.start()) in DETECTOR_POSITIONS
    if name == "scripts/prepare_emneuron.py":
        return token == SPECIMEN and bool(
            re.compile(r"\b" + DATASET + r"\b").match(line, match.start())
        )
    if token == ABISS_LIBRARY:
        return name in ABISS_PATHS
    return name in J0126_WORKFLOW and token in WORKFLOW_TERMS


def test_workflow_exceptions_are_per_match():
    for path in J0126_WORKFLOW | {SELF, "scripts/prepare_emneuron.py"}:
        for term in (*PRIVATE, "lessons " + "L42"):
            matches = list(PATTERN.finditer(f"{DATASET} {term}"))
            assert len(matches) == 2
            assert not _allowed(path, matches[1])
    assert all(
        not _allowed(SELF, match) for term in PRIVATE for match in PATTERN.finditer(f'"{term}"')
    )
    assert len(RELOCATED) == 22
    assert all((ROOT / p).is_file() for p in J0126_WORKFLOW)


def test_no_lab_references():
    worktree = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], cwd=ROOT, capture_output=True, text=True
    )
    if worktree.returncode or worktree.stdout.strip() != "true":
        pytest.skip(
            "Lab reference inventory requires a Git work tree (unavailable in source archives)"
        )
    inventory = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    )
    failures = []
    for entry in inventory.split(b"\0"):
        name = os.fsdecode(entry)
        if not name or name.startswith(".ccc/") or GENERATED.intersection(Path(name).parts):
            continue
        path = ROOT / name
        if not path.is_file():
            continue
        if EXCLUDED_PATH.search(name):
            failures.append(f"excluded path: {name}")
        text = path.read_bytes().decode(errors="replace")
        for number, line in enumerate([name, *text.splitlines()]):
            for match in PATTERN.finditer(line):
                if not _allowed(name, match, number):
                    failures.append(f"{name}:{number}: {match.group()}")
        if name.startswith("connectomics/") and name.endswith(".py"):
            tree = ast.parse(text)
            parents = {
                child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
            }
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "Path"
                    and any(isinstance(arg, ast.Name) and arg.id == "__file__" for arg in node.args)
                ):
                    continue
                expression = node
                while isinstance(parents.get(expression), ast.expr):
                    expression = parents[expression]
                source = ast.unparse(expression)
                if re.search(r"parents\[|parent\.parent", source) and re.search(
                    r"[\"\x27](tutorials|scripts|dev|lib)(?:/|[\"\x27])", source
                ):
                    failures.append(f"{name}:{node.lineno}: path escapes package: {source}")
    assert not failures, "\n".join(failures)
