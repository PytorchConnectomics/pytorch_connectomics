"""Shared base class for patch-sampling datasets."""

from __future__ import annotations

import hashlib
import logging
import multiprocessing
import random
from abc import abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import torch.utils.data

from connectomics.utils.monai_compat import Compose, ensure_tuple_rep
from connectomics.utils.monai_compat import set_rnd as monai_set_rnd

from .crop_sampling import center_crop_position, random_crop_position

logger = logging.getLogger(__name__)


def derive_sample_seed(base_seed: int, epoch: int, index: int) -> int:
    """Deterministically derive a 64-bit per-(base_seed, epoch, index) sample seed."""
    payload = f"{int(base_seed)}:{int(epoch)}:{int(index)}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


class PatchDataset(torch.utils.data.Dataset):
    """
    Abstract base for datasets that sample random patches from volumes.

    Subclasses must implement:
        _crop_volumes(vol_idx, pos) -> dict with "image" and optional "label"/"mask"
        _has_labels(vol_idx) -> bool

    Subclasses must populate ``self.volume_sizes`` during __init__.

    Provides:
        - __getitem__ with foreground-aware retry loop
        - set_epoch / get_sampling_fingerprint for validation reseeding
        - Shared crop position sampling via crop_sampling.py
    """

    def __init__(
        self,
        patch_size: Tuple[int, ...],
        iter_num: int = 500,
        transforms: Optional[Compose] = None,
        mode: str = "train",
        max_attempts: int = 10,
        foreground_threshold: float = 0.0,
        random_sampling: Optional[bool] = None,
    ):
        super().__init__()

        ndim = len(patch_size)
        if ndim not in (2, 3):
            raise ValueError(f"patch_size must be 2D or 3D, got {ndim}D")
        self.patch_size = ensure_tuple_rep(patch_size, ndim)
        self.iter_num = iter_num
        self.transforms = transforms
        self.mode = mode
        self.random_sampling = (
            (mode == "train") if random_sampling is None else bool(random_sampling)
        )
        self.max_attempts = max_attempts
        self.foreground_threshold = foreground_threshold

        # Validation reseeding support (shared across forked/persistent DataLoader workers).
        self.base_seed = 0
        self.current_epoch = 0
        self._init_shared_epoch_state(base_seed=0, epoch=0, active=False)

        # Subclass must populate this during __init__
        self.volume_sizes: List[Tuple[int, ...]] = []

    def _init_shared_epoch_state(self, *, base_seed: int, epoch: int, active: bool) -> None:
        self._shared_base_seed = multiprocessing.Value("q", int(base_seed), lock=False)
        self._shared_epoch = multiprocessing.Value("q", int(epoch), lock=False)
        self._shared_reseed_active = multiprocessing.Value("b", 1 if active else 0, lock=False)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_shared_base_seed_val"] = int(self._shared_base_seed.value)
        state["_shared_epoch_val"] = int(self._shared_epoch.value)
        state["_shared_reseed_active_val"] = bool(self._shared_reseed_active.value)
        state.pop("_shared_base_seed", None)
        state.pop("_shared_epoch", None)
        state.pop("_shared_reseed_active", None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        base_seed = int(state.pop("_shared_base_seed_val", state.get("base_seed", 0)))
        epoch = int(state.pop("_shared_epoch_val", state.get("current_epoch", 0)))
        active = bool(state.pop("_shared_reseed_active_val", False))
        self.__dict__.update(state)
        self._init_shared_epoch_state(base_seed=base_seed, epoch=epoch, active=active)

    @property
    def num_volumes(self) -> int:
        return len(self.volume_sizes)

    @abstractmethod
    def _crop_volumes(self, vol_idx: int, pos: Tuple[int, ...]) -> Dict[str, Any]:
        """
        Crop image/label/mask from volume at given position.

        Returns dict with "image" (required), "label" and "mask" (optional, None if absent).
        Values are numpy arrays with channel dim: (C, ...).
        """
        ...

    @abstractmethod
    def _has_labels(self, vol_idx: int) -> bool:
        """Whether the volume at vol_idx has associated labels."""
        ...

    def __len__(self) -> int:
        return self.iter_num

    def _sample_rng_for_index(self, index: int) -> Tuple[Any, Optional[int]]:
        """Return ``(rng, sample_seed)`` for ``index``.

        When ``set_epoch`` has been called, returns a stateless deterministic RNG
        keyed by ``(base_seed, current_epoch, index)`` so validation reseeding is
        reproducible and updates across epochs even under ``persistent_workers=True``.
        """
        if bool(self._shared_reseed_active.value):
            sample_seed = derive_sample_seed(
                int(self._shared_base_seed.value),
                int(self._shared_epoch.value),
                index,
            )
            return random.Random(sample_seed), sample_seed
        return random, None

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rng, sample_seed = self._sample_rng_for_index(index)
        vol_idx = rng.randint(0, self.num_volumes - 1)

        use_fg = (
            self.random_sampling and self._has_labels(vol_idx) and self.foreground_threshold > 0
        )

        data = None
        if use_fg:
            for _ in range(self.max_attempts):
                pos = self._get_random_crop_position(vol_idx, rng=rng)
                data = self._crop_volumes(vol_idx, pos)

                label = data.get("label")
                if label is None:
                    break  # no label => no foreground filtering needed

                fg_frac = float((label > 0).sum()) / float(label.size)

                # Reject if mask is present but entirely zero in this crop
                mask = data.get("mask")
                if mask is not None and not (mask > 0).any():
                    continue

                if fg_frac >= self.foreground_threshold:
                    break
            # If loop exhausted without break, data holds the last attempt

        if data is None:
            # Either use_fg was False, or max_attempts==0
            pos = (
                self._get_random_crop_position(vol_idx, rng=rng)
                if self.random_sampling
                else self._get_center_crop_position(vol_idx)
            )
            data = self._crop_volumes(vol_idx, pos)

        # Remove None values so downstream code doesn't see phantom entries
        data = {k: v for k, v in data.items() if v is not None}

        # Avoid truthiness check (`if self.transforms:`): MONAI Compose.__len__() calls
        # flatten() -> Compose(...), which resets every Randomizable transform's RNG state!
        if self.transforms is not None:
            if sample_seed is not None:
                monai_set_rnd(self.transforms, seed=sample_seed)
            data = self.transforms(data)

        return data

    # -- Crop position helpers (overridable by subclasses) --

    def _get_random_crop_position(self, vol_idx: int, rng: Any = random) -> Tuple[int, ...]:
        return random_crop_position(self.volume_sizes[vol_idx], self.patch_size, rng=rng)

    def _get_center_crop_position(self, vol_idx: int) -> Tuple[int, ...]:
        return center_crop_position(self.volume_sizes[vol_idx], self.patch_size)

    # -- Validation reseeding --

    def set_epoch(self, epoch: int, base_seed: int = 0) -> None:
        """Set epoch for deterministic validation reseeding (safe with persistent workers)."""
        self.base_seed = int(base_seed)
        self.current_epoch = int(epoch)
        self._shared_base_seed.value = self.base_seed
        self._shared_epoch.value = self.current_epoch
        self._shared_reseed_active.value = 1

    def get_sampling_fingerprint(self, num_samples: int = 5) -> str:
        """Generate fingerprint of validation sampling for verification."""
        if not bool(self._shared_reseed_active.value) and self.mode != "val":
            return "N/A (training mode)"
        state = random.getstate()
        try:
            samples = []
            for idx in range(num_samples):
                rng, _ = self._sample_rng_for_index(idx)
                vol_idx = rng.randint(0, self.num_volumes - 1)
                pos = self._get_random_crop_position(vol_idx, rng=rng)
                samples.append((vol_idx, pos))
            return ", ".join(f"v{v}@{p}" for v, p in samples)
        finally:
            random.setstate(state)


__all__ = ["PatchDataset", "derive_sample_seed"]
