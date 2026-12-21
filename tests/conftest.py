"""Shared pytest fixtures and lightweight fallbacks for the PyTC test suite."""

from __future__ import annotations

import socket

import pytest

try:
    import pytest_benchmark  # noqa: F401

    _HAS_PYTEST_BENCHMARK = True
except ImportError:
    _HAS_PYTEST_BENCHMARK = False


@pytest.fixture
def loopback_port() -> int:
    """Gloo requires a local TCP listener even with a file rendezvous."""
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            return listener.getsockname()[1]
    except PermissionError as exc:
        return pytest.skip(f"Loopback TCP listener forbidden for Gloo: {exc}")


if not _HAS_PYTEST_BENCHMARK:

    @pytest.fixture
    def benchmark():
        """Lightweight fallback when pytest-benchmark is not installed."""

        def _runner(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        return _runner


@pytest.fixture(autouse=True)
def _scrub_launcher_env(monkeypatch):
    """Tests must not inherit rank/job identity from the Slurm job running pytest."""
    for key in (
        "RANK",
        "LOCAL_RANK",
        "SLURM_PROCID",
        "SLURM_LOCALID",
        "SLURM_JOB_ID",
        "SLURM_STEP_ID",
    ):
        monkeypatch.delenv(key, raising=False)
