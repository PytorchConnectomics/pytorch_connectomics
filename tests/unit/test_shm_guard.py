"""Leak-proof kimimaro shared memory: guard, signals, and orphan sweep."""

from __future__ import annotations

import mmap
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("kimimaro")

from connectomics.utils import shm_guard  # noqa: E402

pytestmark = pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="requires Linux /proc")

SHM = Path("/dev/shm")


@pytest.fixture
def ignore_unrelated_processes(monkeypatch):
    """Let a sweep run on hosts where some unrelated same-user process is unreadable."""
    monkeypatch.setattr(shm_guard, "_non_dumpable_service", lambda pid: True)


def _age(path: Path, seconds: float) -> None:
    then = time.time() - seconds
    os.utime(path, (then, then))


def _holder(path: Path) -> subprocess.Popen:
    """A child process that maps ``path`` until killed."""

    code = textwrap.dedent(
        f"""
        import mmap, sys, time
        f = open({str(path)!r}, "r+b")
        m = mmap.mmap(f.fileno(), 0)
        f.close()
        print("ready", flush=True)
        time.sleep(120)
        """
    )
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert child.stdout is not None and child.stdout.readline().strip() == "ready"
    return child


def test_sweep_removes_only_old_unreferenced_matching_segments(
    tmp_path, ignore_unrelated_processes
):
    old = tmp_path / "kimimaro-shm-dbf-old"
    fresh = tmp_path / "kimimaro-shm-dbf-fresh"
    held = tmp_path / "kimimaro-shm-cc-labels-held"
    other = tmp_path / "precomputed-shm-old"
    for path in (old, fresh, held, other):
        path.write_bytes(b"\0" * mmap.PAGESIZE)
    for path in (old, held, other):
        _age(path, 3600)
    child = _holder(held)
    try:
        assert shm_guard.sweep_orphan_shm(root=tmp_path, min_age_s=600, dry_run=True) == [str(old)]
        assert old.exists()
        assert shm_guard.sweep_orphan_shm(root=tmp_path, min_age_s=600) == [str(old)]
    finally:
        child.kill()
        child.wait()
    assert not old.exists()
    assert fresh.exists() and held.exists() and other.exists()
    # Once its holder is gone, the held segment is an orphan too.
    assert shm_guard.sweep_orphan_shm(root=tmp_path, min_age_s=600) == [str(held)]


def test_sweep_refuses_when_a_same_user_process_cannot_be_inspected(tmp_path, monkeypatch):
    segment = tmp_path / "kimimaro-shm-dbf-x"
    segment.write_bytes(b"\0")
    _age(segment, 3600)
    monkeypatch.setattr(shm_guard, "referenced_shm_paths", lambda root: (set(), ["4242"]))
    monkeypatch.setattr(shm_guard, "_non_dumpable_service", lambda pid: False)
    with pytest.raises(RuntimeError, match="4242"):
        shm_guard.sweep_orphan_shm(root=tmp_path, min_age_s=0)
    assert segment.exists()
    # Known non-dumpable services (systemd --user, sshd-session) do not block.
    monkeypatch.setattr(shm_guard, "_non_dumpable_service", lambda pid: True)
    assert shm_guard.sweep_orphan_shm(root=tmp_path, min_age_s=0) == [str(segment)]


def test_guard_tags_kimimaro_names_and_restores_uuid():
    import kimimaro.intake as intake

    original = intake.uuid
    with shm_guard.kimimaro_shm_guard() as token:
        assert intake.uuid.uuid1().hex.startswith(token)
    assert intake.uuid is original


def test_guarded_skeletonize_leaves_no_segments():
    labels = np.zeros((48, 48, 48), dtype=np.uint32)
    labels[8:40, 20:28, 20:28] = 1
    labels[20:28, 8:40, 30:38] = 2
    before = {p.name for p in SHM.glob("kimimaro-shm-*")}
    skeletons = shm_guard.skeletonize(labels, parallel=2, progress=False)
    assert set(skeletons) == {1, 2}
    leaked = {p.name for p in SHM.glob("kimimaro-shm-*")} - before
    assert not leaked


def _script(body: str) -> list[str]:
    prelude = textwrap.dedent(
        """
        import os, signal, sys, time
        import numpy as np
        from pathlib import Path
        from connectomics.utils import shm_guard
        """
    )
    return [sys.executable, "-c", prelude + textwrap.dedent(body)]


def test_sigterm_inside_guard_unlinks_owned_segments():
    body = """
    with shm_guard.kimimaro_shm_guard() as token:
        path = Path("/dev/shm") / f"kimimaro-shm-dbf-{token}test"
        path.write_bytes(b"x")
        print(path, flush=True)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(30)
    """
    result = subprocess.run(_script(body), capture_output=True, text=True, timeout=60)
    path = Path(result.stdout.strip())
    assert result.returncode == 128 + signal.SIGTERM, result.stderr
    assert path.name.startswith("kimimaro-shm-dbf-pc")
    assert not path.exists()


def test_sigkill_leak_is_recovered_by_sweep(ignore_unrelated_processes):
    """SIGKILL cannot be handled in-process: the leaked segments must be swept."""

    body = """
    with shm_guard.kimimaro_shm_guard() as token:
        print(token, flush=True)
        import kimimaro
        labels = np.zeros((96, 160, 160), dtype=np.uint32)
        for i in range(40):
            labels[4:92, 4 * i:4 * i + 3, :] = i + 1
        while True:
            kimimaro.skeletonize(labels, parallel=2, progress=False, parallel_chunk_size=1)
    """
    child = subprocess.Popen(
        _script(body), stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        assert child.stdout is not None
        token = child.stdout.readline().strip()
        assert token.startswith("pc")
        deadline = time.time() + 120
        while not list(SHM.glob(f"kimimaro-shm-*{token}*")) and time.time() < deadline:
            time.sleep(0.05)
        assert list(SHM.glob(f"kimimaro-shm-*{token}*")), "kimimaro never created its segments"
    finally:
        # Our own child's process group: the driver and its kimimaro pool.
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    deadline = time.time() + 30
    leaked = list(SHM.glob(f"kimimaro-shm-*{token}*"))
    assert leaked, "expected SIGKILL to leak segments"
    prefixes = tuple(f"kimimaro-shm-{kind}-{token}" for kind in ("dbf", "cc-labels", "voxel-graph"))
    removed: list[str] = []
    while time.time() < deadline:
        removed += shm_guard.sweep_orphan_shm(prefixes=prefixes, min_age_s=0)
        if not list(SHM.glob(f"kimimaro-shm-*{token}*")):
            break
        time.sleep(0.5)  # pool workers may still be exiting
    assert removed
    assert not list(SHM.glob(f"kimimaro-shm-*{token}*"))
