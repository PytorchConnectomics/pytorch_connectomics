"""Print tutorial commands or an agent prompt, and keep the two guide formats in sync.

This tool only renders text. PyTC's existing CLIs own all execution.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from textwrap import indent
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
MODELS = "https://huggingface.co/pytc/tutorial/resolve/d30a3e9b212a59fc219bf2a72e727f0c48365a7c"


@dataclass(frozen=True)
class Step:
    key: str
    title: str
    note: str
    command: str


def standard_test(config: str, weights: str) -> list[Step]:
    return [
        Step(
            "test",
            "Test the model",
            "PyTC runs the configured inference and evaluation stages. See the printed output directory for results.",
            f"python scripts/main.py --config {config} \\\n  --mode test --checkpoint {weights}",
        )
    ]


def snemi_test(config: str, weights: str) -> list[Step]:
    return [
        Step(
            "decoder",
            "Build ABISS once",
            "Install CMake, a C++20 compiler, OpenMP, TBB and the Boost iostreams and system libraries first.",
            """git clone https://github.com/PytorchConnectomics/abiss.git
git -C abiss checkout 4f484fce8698735b5b7ffb0c64cc7b65baa8f3c4
cmake -S abiss -B abiss/build -DCMAKE_BUILD_TYPE=Release \\
  -DEXTRACT_SIZE=ON -DCMAKE_DISABLE_FIND_PACKAGE_absl=TRUE
cmake --build abiss/build --target ws acme agg -j 3""",
        ),
        Step(
            "test",
            "Predict and segment",
            "Use a fresh output directory. This runner combines 16 views per window, runs ABISS at 0.20 "
            "and applies two R6 merge passes. It reads only the test image.",
            f"""python scripts/reproduce_snemi.py \\
  --config {config} \\
  --checkpoint {weights} \\
  --abiss-build abiss/build --output-dir outputs/snemi-xy""",
        ),
        Step(
            "score",
            "Score the fixed segmentation",
            "For a retrospective comparison, give `pytc-bench` the final prediction and reference. "
            "It reports adapted Rand error, precision, recall and both file hashes. "
            "Choose a new JSON path for each comparison.",
            """pytc-bench compare snemi \\
  --pred outputs/snemi-xy/test-input.h5 \\
  --reference datasets/SNEMI/test-labels.h5 \\
  --out outputs/snemi-xy/metrics.json""",
        ),
    ]


@dataclass(frozen=True)
class Tutorial:
    label: str
    config: str
    page: str
    checkpoint: str
    sha256: str
    testing: Callable[[str, str], list[Step]] = standard_test

    @property
    def readme(self) -> Path:
        return Path(self.config).with_name("README.md")

    def steps(self, dataset: str) -> list[Step]:
        stem = Path(self.config).stem
        url = f"{MODELS}/{quote(self.readme.parent.name)}/{quote(self.checkpoint)}"
        weights = f"outputs/pretrained/{stem}.ckpt"
        return [
            Step(
                "setup",
                f"Set up {self.label} on a GPU",
                "Run from the repository root. If you already have PyTC with MedNeXt, activate that "
                "environment and run the last two commands to install pytc-bench 0.2.0 and check the GPU.",
                """python install.py --install-type gpu --env-name pytc-gpu
conda activate pytc-gpu
python -m pip install --upgrade "pytc-bench @ git+https://github.com/PytorchConnectomics/pytc-bench@6785119ec38d8ee652c443af9da96ea822eff1aa"
python scripts/check_install.py --gpu""",
            ),
            Step(
                "data",
                f"Get the {self.label} data",
                "The downloader extracts the public archive under `datasets/`.",
                f"python scripts/validate_tutorial_configs.py --glob '{self.config}'\n"
                f"python scripts/download_data.py {dataset}",
            ),
            Step(
                "weights",
                f"Option A — download the {self.label} checkpoint",
                "For testing without training, download the checkpoint and confirm the checksum prints `OK`.",
                f"mkdir -p outputs/pretrained\ncurl -fL '{url}' \\\n  -o {weights}\n"
                f"echo '{self.sha256}  {weights}' | sha256sum -c -",
            ),
            Step(
                "train",
                f"Option B — train on {self.label} from scratch",
                f"Training saves `outputs/{stem}/<timestamp>/checkpoints/last.ckpt`. "
                "To test your model, use that file as `--checkpoint` in the test command.",
                f"python scripts/main.py --config {self.config} --mode train",
            ),
            *self.testing(self.config, weights),
        ]


TUTORIALS = {
    "snemi": Tutorial(
        "SNEMI3D",
        "tutorials/neuron_snemi/neuron_snemi.yaml",
        "docs/source/tutorials/neuron/snemi3d.rst",
        "neuron_snemi.ckpt",
        "d39b20cb7867d6bd3c3c00d757bd063c784bfb618ba47036d13cec36dc49d903",
        snemi_test,
    ),
    "lucchi++": Tutorial(
        "Lucchi++",
        "tutorials/mito_lucchi++/mito_lucchi++.yaml",
        "docs/source/tutorials/mito/lucchi.rst",
        "mednext-S_jaccard0.935.ckpt",
        "1bcaf85ed79e9becf21bfba255d1777e74513c3ee08eac6ea30eae7aa7d9a2dd",
    ),
}


def render(step: Step, *, rst: bool = False) -> str:
    if rst:
        heading = f"{step.title}\n{'-' * len(step.title)}"
        note = step.note.replace("`", "``")
        block = ".. code-block:: bash\n\n" + indent(step.command, "   ")
    else:
        heading = f"## {step.title}"
        note = step.note
        block = f"```bash\n{step.command}\n```"
    return f"{heading}\n\n{note}\n\n{block}"


def sync_guides(write: bool) -> int:
    stale = []
    for name, tutorial in TUTORIALS.items():
        for path in (tutorial.readme, Path(tutorial.page)):
            rst = path.suffix == ".rst"
            marker = ".. {}" if rst else "<!-- {} -->"
            start = marker.format("Begin steps from scripts/tutorial.py")
            end = marker.format("End tutorial steps")
            file = ROOT / path
            old = file.read_text(encoding="utf-8")
            if old.count(start) != 1 or old.count(end) != 1 or old.index(start) >= old.index(end):
                raise ValueError(f"Expected one marked tutorial section in {path}")
            body = "\n\n".join(render(s, rst=rst) for s in tutorial.steps(name))
            command = f"python scripts/tutorial.py {name} test --prompt"
            if rst:
                body += f"\n\nTo :doc:`use a coding agent <../running>`, print a prompt with ``{command}``."
            else:
                body += (
                    "\n\nTo [use a coding agent](../README.md#print-a-command-or-an-agent-prompt), "
                    f"print a prompt with `{command}`."
                )
            new = old.partition(start)[0] + f"{start}\n\n{body}\n\n{end}" + old.partition(end)[2]
            if new != old:
                if write:
                    file.write_text(new, encoding="utf-8")
                else:
                    stale.append(str(path))
    if stale:
        print("Run python scripts/tutorial.py --write to refresh", ", ".join(stale))
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=TUTORIALS, nargs="?")
    parser.add_argument("stage", nargs="?", help="Omit to see all steps for the dataset")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt", action="store_true", help="Print a prompt for one stage")
    mode.add_argument("--check", action="store_true", help="Check generated guide sections")
    mode.add_argument("--write", action="store_true", help="Refresh generated guide sections")
    args = parser.parse_args()
    if args.check or args.write:
        if args.dataset:
            parser.error("--check and --write apply to all tutorials")
        return sync_guides(args.write)
    if not args.dataset:
        parser.error("Choose a dataset or use --check or --write")
    tutorial = TUTORIALS[args.dataset]
    steps = {s.key: s for s in tutorial.steps(args.dataset)}
    if args.stage is None and not args.prompt:
        for key, step in steps.items():
            print(f"{key:10} {step.title}")
        return 0
    if args.stage not in steps:
        parser.error("Choose a stage from " + ", ".join(steps))
    step = steps[args.stage]
    if args.prompt:
        print((ROOT / "prompts/RUN_TUTORIAL.md").read_text(encoding="utf-8"))
        print(
            f"Use `{tutorial.readme}` for the {args.dataset} {args.stage} stage.\n\n{render(step)}"
        )
    else:
        print(step.command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
