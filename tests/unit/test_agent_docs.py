"""Pure-stdlib contract tests for PyTorch Connectomics agent docs and AST boundaries."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import lint_agent_docs  # noqa: E402


class TestAgentDocsAndContracts(unittest.TestCase):
    def test_repo_passes_all_agent_doc_and_boundary_checks(self) -> None:
        errors = lint_agent_docs.run_checks(REPO_ROOT)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_steering_files_within_byte_budgets(self) -> None:
        self.assertLessEqual(
            (REPO_ROOT / "AGENTS.md").stat().st_size, lint_agent_docs.AGENTS_MAX_BYTES
        )
        self.assertLessEqual(
            (REPO_ROOT / "CLAUDE.md").stat().st_size, lint_agent_docs.CLAUDE_MAX_BYTES
        )

    def test_linter_catches_broken_repo_and_docs_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "docs" / "source").mkdir(parents=True)
            for name in ("AGENTS.md", "CLAUDE.md", "llms.txt"):
                shutil.copy2(REPO_ROOT / name, tmp / name)
            shutil.copy2(REPO_ROOT / "docs" / "README.md", tmp / "docs" / "README.md")
            shutil.copy2(REPO_ROOT / "docs" / "UPDATING_DOCS.md", tmp / "docs" / "UPDATING_DOCS.md")
            (tmp / "AGENTS.md").write_text(
                "Broken path: connectomics/nonexistent_pkg/foo.py\n", encoding="utf-8"
            )
            (tmp / "docs" / "UPDATING_DOCS.md").write_text(
                "Broken sphinx ref: source/modules/engine.rst and .readthedocs.yml\n",
                encoding="utf-8",
            )
            errs = lint_agent_docs.check_doc_paths(tmp)
            self.assertTrue(any("connectomics/nonexistent_pkg/foo.py" in e for e in errs))
            self.assertTrue(any("source/modules/engine.rst" in e for e in errs))
            self.assertTrue(any(".readthedocs.yml" in e for e in errs))

    def test_linter_catches_unknown_just_recipe_and_missing_package(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "connectomics" / "undocumented_pkg").mkdir(parents=True)
            (tmp / "prompts").mkdir()
            (tmp / "prompts" / "NEW_TASK.md").write_text("# task\n", encoding="utf-8")
            (tmp / "justfile").write_text("install-claude:\n    echo ok\n", encoding="utf-8")
            (tmp / "AGENTS.md").write_text("Run `just fake-recipe`.\n", encoding="utf-8")
            errs = lint_agent_docs.check_package_ownership_and_prompts(tmp)
            self.assertTrue(any("connectomics/undocumented_pkg/" in e for e in errs))
            self.assertTrue(any("prompts/NEW_TASK.md" in e for e in errs))
            self.assertTrue(any("unknown just recipe 'fake-recipe'" in e for e in errs))

    def test_linter_catches_forbidden_ast_import_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "connectomics" / "utils").mkdir(parents=True)
            (tmp / "connectomics" / "utils" / "bad.py").write_text(
                "from connectomics.training.lightning import ConnectomicsModule\n",
                encoding="utf-8",
            )
            errs = lint_agent_docs.check_import_boundaries(tmp)
            self.assertTrue(any("utils -> training" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
