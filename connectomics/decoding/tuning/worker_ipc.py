"""Timeout-enforced trial execution in a child process."""

from __future__ import annotations

import multiprocessing as mp
import sys
import traceback
from typing import Any, Dict

from .trial_eval import _execute_trial_payload

__all__ = ["TrialEvaluationTimeoutError"]


class TrialEvaluationTimeoutError(TimeoutError):
    """Raised when a single tuning trial exceeds the configured wall-clock limit."""


def _trial_evaluation_worker(send_conn, evaluation_kind: str, payload: Dict[str, Any]) -> None:
    """Execute a trial payload in a child process and send back a small summary dict."""
    try:
        send_conn.send({"ok": True, "result": _execute_trial_payload(evaluation_kind, payload)})
    except Exception:
        try:
            send_conn.send({"ok": False, "traceback": traceback.format_exc()})
        except Exception:
            pass
    finally:
        send_conn.close()


def _accelerator_runtime_active() -> bool:
    """True when this process initialised CUDA or can use MPS; False if torch was never imported."""
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return True
    mps_backend = getattr(torch.backends, "mps", None)
    return mps_backend is not None and bool(mps_backend.is_available())


def _get_trial_process_context() -> Any:
    """Choose a multiprocessing start method for timeout-enforced trials."""
    methods = ("fork", "spawn")
    if _accelerator_runtime_active():
        # Tune mode runs inference before Optuna; forking after an accelerator
        # runtime is initialized is unsafe and can hang.
        methods = ("spawn", "fork")

    for method in methods:
        try:
            return mp.get_context(method)
        except ValueError:
            continue
    return mp.get_context()


def _run_trial_payload_with_timeout(
    evaluation_kind: str,
    payload: Dict[str, Any],
    *,
    timeout_sec: float,
) -> Dict[str, Any]:
    """Execute a trial payload in a child process and abort it on timeout."""
    ctx = _get_trial_process_context()
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=_trial_evaluation_worker,
        args=(send_conn, evaluation_kind, payload),
    )
    process.start()
    send_conn.close()

    try:
        # Wait on the pipe, not the process: the child blocks in send() until the
        # result is read, so joining first would turn a large result into a timeout.
        if not recv_conn.poll(timeout_sec):
            process.terminate()
            process.join(2.0)
            if process.is_alive():
                process.kill()
                process.join()
            raise TrialEvaluationTimeoutError(
                f"{evaluation_kind} evaluation exceeded timeout of {timeout_sec:g}s"
            )

        try:
            message = recv_conn.recv()
        except EOFError:
            process.join()
            raise RuntimeError(
                f"Trial worker exited without returning a result (exitcode={process.exitcode})"
            ) from None
        process.join()
    finally:
        recv_conn.close()

    if not isinstance(message, dict):
        raise RuntimeError("Trial worker returned an invalid response")
    if not message.get("ok", False):
        raise RuntimeError(message.get("traceback", "Trial worker failed without traceback"))
    return message["result"]
