"""Reseed validation sampling so each validation epoch sees the same crops."""

from __future__ import annotations

import logging
from typing import Any, List, Optional

import pytorch_lightning as pl
from pytorch_lightning import Callback
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

try:
    from torch.utils.data import ChainDataset

    _HAS_CHAIN_DATASET = True
except ImportError:
    _HAS_CHAIN_DATASET = False


logger = logging.getLogger(__name__)


class ValidationReseedingCallback(Callback):
    """
    Callback to reseed validation datasets at the start of each validation epoch.

    Ensures validation samples different patches each epoch while maintaining
    determinism, preventing the model from memorizing fixed validation patches.

    Args:
        base_seed: Base random seed (typically from cfg.system.seed)
        log_fingerprint: If True, log a sampling fingerprint for verification
        log_all_ranks: If True, log from all DDP ranks (otherwise rank 0 only)
        verbose: If True, log detailed information about dataset reseeding
    """

    def __init__(
        self,
        base_seed: int = 0,
        log_fingerprint: bool = True,
        log_all_ranks: bool = False,
        verbose: bool = True,
        step_interval: bool = False,
    ):
        super().__init__()
        self.base_seed = base_seed
        self.log_fingerprint = log_fingerprint
        self.log_all_ranks = log_all_ranks
        self.verbose = verbose
        self.step_interval = bool(step_interval)

        self._reseeded_count = 0
        self._skipped_count = 0
        self._last_epoch = -1
        self._last_reseed_key: Optional[tuple[int, int]] = None

    def _use_step_seed(self, trainer: pl.Trainer) -> bool:
        return self.step_interval or trainer.check_val_every_n_epoch is None

    def _arm(self, trainer: pl.Trainer, seed_epoch: int) -> None:
        """Publish the next validation pass's seed without logging.

        Lightning builds the validation iterator (and workers start prefetching) in
        ``_EvaluationLoop.reset()``, before ``on_validation_epoch_start`` fires, so the
        seed has to be in place earlier or the first prefetched batches use the old one.
        """
        for dataloader in self._get_validation_dataloaders(trainer):
            for dataset in self._find_all_datasets(dataloader):
                if hasattr(dataset, "set_epoch"):
                    dataset.set_epoch(seed_epoch, self.base_seed)

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not self._use_step_seed(trainer):
            self._arm(trainer, int(trainer.current_epoch))

    def on_train_batch_end(self, trainer: pl.Trainer, *args: Any, **kwargs: Any) -> None:
        if self._use_step_seed(trainer):
            self._arm(trainer, int(trainer.global_step))

    def on_validation_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """Reseed validation datasets before each validation pass on all ranks."""
        current_epoch = int(trainer.current_epoch)
        current_step = int(trainer.global_step)
        is_sanity_check = bool(trainer.sanity_checking)
        should_log = self.log_all_ranks or trainer.global_rank == 0

        reseed_key = (current_epoch, current_step)
        if not is_sanity_check and reseed_key == self._last_reseed_key:
            return

        if not is_sanity_check:
            self._last_reseed_key = reseed_key
            self._last_epoch = current_epoch

        use_step_seed = self._use_step_seed(trainer)
        if is_sanity_check:
            seed_epoch = -1
            epoch_type = "SANITY CHECK"
        elif use_step_seed:
            seed_epoch = current_step
            epoch_type = f"EPOCH {current_epoch} STEP {current_step}"
        else:
            seed_epoch = current_epoch
            epoch_type = f"EPOCH {current_epoch}"

        if should_log and self.verbose:
            logger.info(
                "[VAL RESEED] %s | Step %s | Rank %s",
                epoch_type,
                current_step,
                trainer.global_rank,
            )

        val_dataloaders = self._get_validation_dataloaders(trainer)
        if not val_dataloaders:
            if should_log:
                logger.warning("[VAL RESEED SKIPPED] %s | No validation dataloaders", epoch_type)
            return

        total_reseeded = 0
        total_skipped = 0
        skipped_reasons: list[str] = []

        for dl_idx, dataloader in enumerate(val_dataloaders):
            if should_log and self.verbose:
                logger.info("[VAL RESEED] Processing DataLoader %s", dl_idx)

            datasets = self._find_all_datasets(dataloader)
            for ds_idx, dataset in enumerate(datasets):
                dataset_info = f"{type(dataset).__name__}@{id(dataset)}"

                if hasattr(dataset, "set_epoch"):
                    try:
                        dataset.set_epoch(seed_epoch, self.base_seed)

                        if should_log and self.verbose:
                            logger.info("[VAL RESEED]  Dataset %s: %s", ds_idx, dataset_info)
                            logger.info(
                                "[VAL RESEED]    set_epoch(epoch=%s, base_seed=%s)",
                                seed_epoch,
                                self.base_seed,
                            )

                        total_reseeded += 1

                        if (
                            should_log
                            and self.log_fingerprint
                            and hasattr(dataset, "get_sampling_fingerprint")
                        ):
                            logger.info(
                                "[VAL RESEED]    Fingerprint: %s",
                                dataset.get_sampling_fingerprint(),
                            )

                    except Exception as e:
                        if should_log:
                            logger.warning(
                                "[VAL RESEED SKIPPED] Dataset %s: %s | Exception: %s",
                                ds_idx,
                                dataset_info,
                                e,
                            )
                        total_skipped += 1
                        skipped_reasons.append(f"Exception: {e}")
                else:
                    if should_log:
                        logger.warning(
                            "[VAL RESEED SKIPPED] Dataset %s: %s | no set_epoch() method",
                            ds_idx,
                            dataset_info,
                        )
                    total_skipped += 1
                    skipped_reasons.append("no set_epoch() method")

        self._reseeded_count += total_reseeded
        self._skipped_count += total_skipped

        if should_log:
            logger.info("[VAL RESEED] Summary for %s:", epoch_type)
            logger.info("[VAL RESEED]   Datasets reseeded: %s", total_reseeded)
            logger.info("[VAL RESEED]   Datasets skipped:  %s", total_skipped)
            if skipped_reasons:
                logger.info("[VAL RESEED]   Skip reasons: %s", ", ".join(set(skipped_reasons)))

    @staticmethod
    def _get_validation_dataloaders(trainer: pl.Trainer) -> List[DataLoader]:
        """Get all validation dataloaders from the trainer."""
        val_dataloaders = trainer.val_dataloaders
        if val_dataloaders is None:
            return []
        if isinstance(val_dataloaders, DataLoader):
            return [val_dataloaders]
        if isinstance(val_dataloaders, list):
            return val_dataloaders
        if hasattr(val_dataloaders, "loaders"):
            loaders = val_dataloaders.loaders
            if isinstance(loaders, dict):
                return list(loaders.values())
            if isinstance(loaders, list):
                return loaders
        return [val_dataloaders]

    def _find_all_datasets(self, dataloader: DataLoader) -> List[Dataset]:
        """Recursively find all leaf datasets in a dataloader."""
        datasets: list[Dataset] = []
        if not hasattr(dataloader, "dataset"):
            return datasets
        self._extract_datasets_recursive(dataloader.dataset, datasets)
        return datasets

    def _extract_datasets_recursive(self, dataset: Any, result: List[Dataset]) -> None:
        """Recursively extract all leaf datasets."""
        if isinstance(dataset, Subset):
            self._extract_datasets_recursive(dataset.dataset, result)
            return
        if isinstance(dataset, ConcatDataset):
            for sub_dataset in dataset.datasets:
                self._extract_datasets_recursive(sub_dataset, result)
            return
        if _HAS_CHAIN_DATASET and isinstance(dataset, ChainDataset):
            for sub_dataset in dataset.datasets:
                self._extract_datasets_recursive(sub_dataset, result)
            return
        result.append(dataset)

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Log final statistics at end of training."""
        if trainer.global_rank != 0:
            return
        logger.info("[VAL RESEED] Final statistics")
        logger.info("[VAL RESEED]   Total datasets reseeded: %s", self._reseeded_count)
        logger.info("[VAL RESEED]   Total datasets skipped:  %s", self._skipped_count)
