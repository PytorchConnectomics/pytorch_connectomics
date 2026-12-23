"""Offline checks for the shared GitHub, Sphinx and agent examples."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from connectomics.data.download import DATASETS
from scripts import tutorial


def command(*args: str) -> str:
    return subprocess.check_output(
        [sys.executable, str(tutorial.ROOT / "scripts/tutorial.py"), *args], text=True
    ).strip()


def test_published_guides_match_the_recipes():
    assert tutorial.sync_guides(write=False) == 0


@pytest.mark.parametrize("dataset", tutorial.TUTORIALS)
def test_tutorial_paths_and_commands(dataset):
    recipe = tutorial.TUTORIALS[dataset]
    config = yaml.safe_load((tutorial.ROOT / recipe.config).read_text())
    assert dataset in DATASETS or recipe.data
    assert config.get("save_path", f"outputs/{Path(recipe.config).stem}") in command(
        dataset, "train", "--prompt"
    )
    steps = recipe.steps(dataset)
    assert len({s.key for s in steps}) == len(steps)
    for step in steps:
        subprocess.run(["bash", "-n"], input=step.command, text=True, check=True)
    test = command(dataset, "test")
    assert test in command(dataset, "test", "--prompt")
    assert test in (tutorial.ROOT / recipe.readme).read_text()
    assert "--mode train" not in test


def test_snemi_keeps_test_labels_out_of_prediction():
    prediction = command("snemi", "test")
    assert "reproduce_snemi.py" in prediction
    assert "test-labels" not in prediction
    score = command("snemi", "score")
    assert score.startswith("pytc-bench compare snemi")
    assert "--pred outputs/snemi-xy/test-input.h5" in score
    assert "--reference datasets/SNEMI/test-labels.h5" in score
    assert "--out outputs/snemi-xy/metrics.json" in score
    assert score in command("snemi", "score", "--prompt")
    assert "--mode test" in command("lucchi++", "test")


def test_emneuron_keeps_labels_out_of_prediction():
    prediction = command("emneuron", "test")
    assert "segment_emneuron.py" in prediction
    assert "label" not in prediction and "_seg.h5" not in prediction
    assert "--seg outputs/emneuron/${v}_seg.h5" in command("emneuron", "score")


def test_sync_preserves_surrounding_text_and_catches_drift(tmp_path, monkeypatch):
    expected = {}
    for recipe in tutorial.TUTORIALS.values():
        for path in (recipe.readme, Path(recipe.page)):
            source = (tutorial.ROOT / path).read_text()
            copy = tmp_path / path
            copy.parent.mkdir(parents=True, exist_ok=True)
            expected[copy] = "personal note\n" + source + "\nend note\n"
            copy.write_text(expected[copy].replace("--mode train", "--broken", 1))
    monkeypatch.setattr(tutorial, "ROOT", tmp_path)
    assert tutorial.sync_guides(write=False) == 1
    assert tutorial.sync_guides(write=True) == 0
    assert tutorial.sync_guides(write=False) == 0
    for copy, text in expected.items():
        assert copy.read_text() == text
