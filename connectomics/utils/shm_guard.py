"""Leak-proof shared-memory handling for kimimaro skeletonization.

``kimimaro.skeletonize(parallel>1)`` copies the distance field and the
connected-component labels into ``/dev/shm/kimimaro-shm-*`` and unlinks them
only from a Python ``finally`` or its own SIGTERM handler.  A SIGKILL (Slurm
OOM kill, timeout past KillWait, ``scancel --signal=KILL``) therefore leaks
multi-GB segments, and on a host whose ``/dev/shm`` has a per-user quota the
leaks eventually break every multiprocessing program of that user.

Two layers:

* :func:`skeletonize` wraps ``kimimaro.skeletonize`` so the segments this
  process created are unlinked on normal return, on exceptions, and on
  SIGTERM/SIGINT/SIGHUP.  Use it instead of calling kimimaro directly.
* :func:`sweep_orphan_shm` removes segments that no live process maps or holds
  open.  It is the only defence against SIGKILL; run it periodically
  (``python -m connectomics.utils.shm_guard sweep``) or before a batch.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

SHM_ROOT = Path("/dev/shm")
KIMIMARO_PREFIXES: tuple[str, ...] = ("kimimaro-shm-",)
_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)

__all__ = [
    "KIMIMARO_PREFIXES",
    "kimimaro_shm_guard",
    "referenced_shm_paths",
    "skeletonize",
    "sweep_orphan_shm",
]


def _matches(name: str, prefixes: tuple[str, ...]) -> bool:
    return name.startswith(prefixes)


def _pid_references(pid: str, root: Path) -> set[str]:
    """Paths under ``root`` that process ``pid`` maps or holds open."""

    prefix = f"{root}/"
    found: set[str] = set()
    with open(f"/proc/{pid}/maps", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            index = line.find(prefix)
            if index >= 0:
                found.add(line[index:].rstrip("\n").removesuffix(" (deleted)"))
    for fd in os.scandir(f"/proc/{pid}/fd"):
        try:
            target = os.readlink(fd.path)
        except OSError:
            continue
        if target.startswith(prefix):
            found.add(target.removesuffix(" (deleted)"))
    return found


def referenced_shm_paths(root: Path = SHM_ROOT) -> tuple[set[str], list[str]]:
    """Return (paths referenced by any live process, pids that could not be read).

    Only processes owned by the current user can map our 0600 segments, so other
    users' processes are skipped.  A same-user process whose ``/proc`` entries
    cannot be read is reported, so callers can refuse to sweep rather than guess.
    """

    uid = os.getuid()
    referenced: set[str] = set()
    unreadable: list[str] = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdecimal():
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
            referenced |= _pid_references(entry.name, root)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            unreadable.append(entry.name)
    return referenced, unreadable


def _non_dumpable_service(pid: str) -> bool:
    """True for same-user processes that are non-dumpable by design.

    systemd --user, (sd-pam) and sshd-session deny /proc reads to their owner;
    they never map kimimaro segments, so they must not block a sweep.
    """

    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as handle:
            text = handle.read()
        # comm may itself contain parentheses, e.g. "3934 ((sd-pam)) S ...".
        comm = text[text.index("(") + 1 : text.rindex(")")]
    except (OSError, ValueError):
        return False
    return comm in {"systemd", "(sd-pam)", "sd-pam", "sshd-session", "sshd"}


def sweep_orphan_shm(
    *,
    root: Path = SHM_ROOT,
    prefixes: tuple[str, ...] = KIMIMARO_PREFIXES,
    min_age_s: float = 600.0,
    dry_run: bool = False,
) -> list[str]:
    """Unlink this user's segments that no live process maps or holds open.

    A segment is removed only if (a) its name starts with one of ``prefixes``,
    (b) it is owned by the current user, (c) it was last modified more than
    ``min_age_s`` seconds ago, and (d) no live same-user process maps it or has
    it open.  If any other same-user process cannot be inspected, nothing is
    removed: an unreadable process might be the owner.
    """

    uid = os.getuid()
    now = time.time()
    candidates = []
    for entry in os.scandir(root):
        if not _matches(entry.name, prefixes):
            continue
        try:
            stat = entry.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        if stat.st_uid == uid and now - stat.st_mtime > min_age_s:
            candidates.append(entry.path)
    if not candidates:
        return []
    referenced, unreadable = referenced_shm_paths(root)
    blocking = [pid for pid in unreadable if not _non_dumpable_service(pid)]
    if blocking:
        raise RuntimeError(
            "refusing to sweep: cannot inspect same-user processes " + ", ".join(blocking)
        )
    removed = []
    for path in sorted(set(candidates) - referenced):
        if not dry_run:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
        removed.append(path)
    return removed


class _TokenUUID:
    """Stand-in for kimimaro's ``uuid`` module that prefixes names with a token."""

    def __init__(self, token: str) -> None:
        self._token = token

    def uuid1(self) -> Any:
        import uuid

        return _Hex(self._token + uuid.uuid1().hex)

    def __getattr__(self, name: str) -> Any:
        import uuid

        return getattr(uuid, name)


class _Hex:
    def __init__(self, value: str) -> None:
        self.hex = value


@contextlib.contextmanager
def kimimaro_shm_guard(*, root: Path = SHM_ROOT) -> Iterator[str]:
    """Unlink every kimimaro segment created inside the block, however it ends.

    kimimaro names its segments ``kimimaro-shm-<kind>-<uuid1().hex>``.  Inside
    the block, ``kimimaro.intake.uuid`` is replaced so that hex starts with a
    token unique to this call (``pc<pid>x<random>``).  Ownership is then exact:
    on normal return, on an exception, and on SIGTERM/SIGINT/SIGHUP, every file
    under ``root`` whose name contains the token is unlinked.  On a signal the
    previous handler runs afterwards, or the process exits with ``128 + signum``
    if there was none.  Yields the token.
    """

    import uuid

    import kimimaro.intake as intake

    token = f"pc{os.getpid()}x{uuid.uuid4().hex[:8]}"

    def unlink_owned() -> None:
        with contextlib.suppress(FileNotFoundError):
            for entry in os.scandir(root):
                if token in entry.name and _matches(entry.name, KIMIMARO_PREFIXES):
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(entry.path)

    previous = {sig: signal.getsignal(sig) for sig in _SIGNALS}

    def on_signal(signum: int, frame: Any) -> None:
        unlink_owned()
        handler = previous.get(signal.Signals(signum))
        signal.signal(signum, handler if handler is not None else signal.SIG_DFL)
        if callable(handler):
            handler(signum, frame)
        elif handler == signal.SIG_IGN:
            return
        else:
            raise SystemExit(128 + signum)

    installed = False
    try:
        for sig in _SIGNALS:
            signal.signal(sig, on_signal)
        installed = True
    except ValueError:
        # Not the main thread: handlers cannot be installed; the finally clause
        # and the periodic sweep still apply.
        pass
    original_uuid = intake.uuid
    intake.uuid = _TokenUUID(token)  # type: ignore[assignment]
    try:
        yield token
    finally:
        intake.uuid = original_uuid
        unlink_owned()
        if installed:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def skeletonize(*args: Any, **kwargs: Any) -> Any:
    """``kimimaro.skeletonize`` with leak-proof shared-memory cleanup.

    kimimaro installs its own SIGTERM handler while its process pool runs and
    only unlinks two of its three segments there; the guard's ``finally``
    removes anything kimimaro's own cleanup missed.  SIGKILL cannot be caught by
    any process: :func:`sweep_orphan_shm` covers that case.
    """

    import kimimaro

    with kimimaro_shm_guard():
        return kimimaro.skeletonize(*args, **kwargs)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sweep = sub.add_parser("sweep", help="remove orphaned kimimaro /dev/shm segments")
    sweep.add_argument("--min-age", type=float, default=600.0, help="seconds since last write")
    sweep.add_argument("--dry-run", action="store_true")
    sweep.add_argument("--root", type=Path, default=SHM_ROOT)
    args = parser.parse_args(argv)
    removed = sweep_orphan_shm(root=args.root, min_age_s=args.min_age, dry_run=args.dry_run)
    total = 0
    for path in removed:
        with contextlib.suppress(FileNotFoundError):
            total += Path(path).stat().st_size if args.dry_run else 0
        print(("would remove " if args.dry_run else "removed ") + path)
    print(f"{len(removed)} segment(s)" + (f", {total / 1e9:.2f} GB" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
