"""Validation epoch shared between a dataset and its DataLoader workers."""

from __future__ import annotations

import multiprocessing
from multiprocessing.context import get_spawning_popen
from typing import Any, Dict

_SHARED = ("_shared_base_seed", "_shared_epoch", "_shared_reseed_active")


class SharedEpochMixin:
    """Let ``set_epoch`` in the parent reach persistent workers, forked or spawned.

    Forked workers inherit the shared values. Spawned workers (the default on macOS)
    receive a pickled dataset, so the shared handles are sent along with it. They can
    only be pickled while a process is being spawned; any other pickle stores the
    current values, and loading it creates new, independent ones.
    """

    base_seed: int
    current_epoch: int

    def _init_shared_epoch_state(self, *, base_seed: int, epoch: int, active: bool) -> None:
        self._shared_base_seed = multiprocessing.Value("q", int(base_seed), lock=False)
        self._shared_epoch = multiprocessing.Value("q", int(epoch), lock=False)
        self._shared_reseed_active = multiprocessing.Value("b", 1 if active else 0, lock=False)

    def _set_shared_epoch(self, epoch: int, base_seed: int) -> None:
        self.base_seed = int(base_seed)
        self.current_epoch = int(epoch)
        self._shared_base_seed.value = self.base_seed
        self._shared_epoch.value = self.current_epoch
        self._shared_reseed_active.value = 1

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        if get_spawning_popen() is None:
            for name in _SHARED:
                state[f"{name}_val"] = int(state.pop(name).value)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        state = dict(state)
        base_seed = int(state.pop("_shared_base_seed_val", state.get("base_seed", 0)))
        epoch = int(state.pop("_shared_epoch_val", state.get("current_epoch", 0)))
        active = bool(state.pop("_shared_reseed_active_val", False))
        self.__dict__.update(state)
        if "_shared_epoch" not in state:
            self._init_shared_epoch_state(base_seed=base_seed, epoch=epoch, active=active)
