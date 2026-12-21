#!/usr/bin/env python3
"""Profile one ``scripts/main.py`` run: where the wall-clock goes, peak RSS, peak VRAM.

Everything after ``--`` is passed to the normal CLI unchanged::

    python scripts/profile_pipeline.py --out prof/test -- \\
        --config tutorials/neuron_nisb/base_banis.yaml --mode test --checkpoint last.ckpt

Writes ``<out>.pstats`` (open with ``python -m pstats`` or snakeviz) and ``<out>.txt``
(the summary also printed to stdout).

Reading the numbers:
- cProfile sees this process only. Dataloader workers are separate processes; their
  cost shows up as time the main process waits in the dataloader iterator.
- CUDA calls are asynchronous: without ``--sync-cuda`` GPU time is charged to whichever
  call waits for the result (``.item()``, ``.cpu()``), not to the call that queued it.
  ``--sync-cuda`` sets ``CUDA_LAUNCH_BLOCKING=1`` so each call pays for itself; total
  time may grow a little.
- cProfile adds overhead per Python call. Compare shares within a run, and take
  absolute time from an unprofiled run.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import resource
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _top(profiler: cProfile.Profile, sort: str, limit: int, only: str | None = None) -> str:
    buffer = io.StringIO()
    stats = pstats.Stats(profiler, stream=buffer)
    stats.sort_stats(sort)
    if only is None:
        stats.print_stats(limit)
    else:
        stats.print_stats(only, limit)
    lines = buffer.getvalue().splitlines()
    start = next((i for i, line in enumerate(lines) if "ncalls" in line), 0)
    return "\n".join(lines[start:]).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="Output prefix for .pstats and .txt")
    parser.add_argument("--top", type=int, default=40, help="Rows per table")
    parser.add_argument("--sync-cuda", action="store_true", help="Set CUDA_LAUNCH_BLOCKING=1")
    parser.add_argument("cli_args", nargs=argparse.REMAINDER, help="-- <scripts/main.py args>")
    args = parser.parse_args()
    cli_args = args.cli_args[1:] if args.cli_args[:1] == ["--"] else args.cli_args
    if not cli_args:
        parser.error("pass the scripts/main.py arguments after --")
    if args.sync_cuda:
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    from connectomics.runtime.cli import main as runtime_main

    profiler = cProfile.Profile()
    start = time.perf_counter()
    exit_code: int | str | None = 0
    profiler.enable()
    try:
        runtime_main(cli_args)
    except SystemExit as exc:
        exit_code = exc.code
    finally:
        profiler.disable()
    wall = time.perf_counter() - start

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    profiler.dump_stats(f"{out}.pstats")

    lines = [f"command: {' '.join(cli_args)}", f"exit: {exit_code}", f"wall: {wall:.1f} s"]
    # ru_maxrss is KiB on Linux.
    peak_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    peak_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    lines.append(f"peak RSS: {peak_self:.1f} GiB (largest child process {peak_child:.1f} GiB)")
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        lines.append(f"peak VRAM allocated: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    lines.append(f"cuda sync: {'on' if args.sync_cuda else 'off'}")

    lines += [
        "",
        "== connectomics functions by cumulative time ==",
        _top(profiler, "cumulative", args.top, only="connectomics/"),
        "",
        "== all functions by own time ==",
        _top(profiler, "tottime", args.top),
    ]
    summary = "\n".join(lines)
    Path(f"{out}.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    if exit_code not in (0, None):
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
