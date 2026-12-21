"""TensorBoard visualization of inputs, targets and predictions during training."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torchvision.utils as vutils
from pytorch_lightning import Callback

from ....data.processing.affinity import (
    compute_affinity_valid_mask,
    crop_spatial_by_offsets,
    resolve_affinity_channel_groups_from_cfg,
    resolve_affinity_mode_from_cfg,
    resolve_affinity_offsets_for_channel_slice,
)
from ....utils import get_model_head_names, resolve_configured_output_head, select_output_tensor
from ..visualizer import Visualizer, get_visualization_mask

logger = logging.getLogger(__name__)


def _select_affinity_visualization_group_mask(
    mask: Optional[torch.Tensor],
    *,
    label: torch.Tensor,
    start_idx: int,
    end_idx: int,
) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    if mask.ndim != label.ndim:
        return None
    if mask.shape[0] != label.shape[0]:
        return None
    if tuple(mask.shape[-3:]) != tuple(label.shape[-3:]):
        return None
    if int(mask.shape[1]) != int(label.shape[1]):
        return None
    return mask[:, start_idx:end_idx].to(device=label.device, dtype=label.dtype)


def _apply_affinity_visualization_crop_if_needed(
    cfg,
    *,
    image: torch.Tensor,
    label: torch.Tensor,
    pred: torch.Tensor,
    mask: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Mirror training-time affinity target handling in TensorBoard visualization.

    For mixed-task stacks (for example affinity + SDT), training applies a
    per-channel affinity valid-region mask rather than a global crop. The
    visualization path applies the same masking to labels and predictions so
    invalid affinity borders are hidden. Pure-affinity tensors still receive
    the common valid-region crop for a cleaner spatial view.
    """
    if cfg is None:
        return image, label, pred, mask
    affinity_mode = resolve_affinity_mode_from_cfg(cfg)
    if affinity_mode is None:
        return image, label, pred, mask
    if image.ndim < 5 or label.ndim < 5 or pred.ndim < 5:
        return image, label, pred, mask

    num_channels = int(label.shape[1])
    if num_channels != int(pred.shape[1]):
        return image, label, pred, mask

    spatial_shape = tuple(int(v) for v in label.shape[-3:])
    affinity_groups = resolve_affinity_channel_groups_from_cfg(cfg)
    if affinity_groups:
        label = label.clone()
        pred = pred.clone()

    for (start, end), offsets in affinity_groups:
        start_idx = max(0, int(start))
        end_idx = min(int(end), num_channels)
        if start_idx >= end_idx:
            continue
        if end_idx - start_idx != len(offsets):
            continue

        group_valid = _select_affinity_visualization_group_mask(
            mask,
            label=label,
            start_idx=start_idx,
            end_idx=end_idx,
        )
        if group_valid is None:
            group_valid = compute_affinity_valid_mask(
                list(offsets[: end_idx - start_idx]),
                spatial_shape,
                affinity_mode=affinity_mode,
                device=label.device,
            ).unsqueeze(0)
            group_valid = group_valid.to(device=label.device, dtype=label.dtype)
        label[:, start_idx:end_idx] = torch.where(
            group_valid > 0,
            label[:, start_idx:end_idx],
            torch.zeros_like(label[:, start_idx:end_idx]),
        )
        pred[:, start_idx:end_idx] = pred[:, start_idx:end_idx] * group_valid.to(
            device=pred.device,
            dtype=pred.dtype,
        )

    crop_offsets = resolve_affinity_offsets_for_channel_slice(
        cfg,
        num_channels=num_channels,
        channel_slice=None,
    )
    if affinity_mode != "deepem" or not crop_offsets:
        return image, label, pred, mask

    image = crop_spatial_by_offsets(
        image,
        crop_offsets,
        affinity_mode=affinity_mode,
        item_name="visualization image",
    )
    label = crop_spatial_by_offsets(
        label,
        crop_offsets,
        affinity_mode=affinity_mode,
        item_name="visualization label",
    )
    pred = crop_spatial_by_offsets(
        pred,
        crop_offsets,
        affinity_mode=affinity_mode,
        item_name="visualization prediction",
    )
    if mask is not None:
        mask = crop_spatial_by_offsets(
            mask,
            crop_offsets,
            affinity_mode=affinity_mode,
            item_name="visualization mask",
        )
    return image, label, pred, mask


class VisualizationCallback(Callback):
    """
    Lightning callback for TensorBoard visualization.

    Visualizes input images, ground truth, and predictions at the end of each epoch.
    """

    def __init__(
        self,
        cfg,
        max_images: int = 8,
        num_slices: int = 8,
        slice_sampling: str = "uniform",
        log_every_n_epochs: int = 1,
        include_val: bool = False,
    ):
        """
        Args:
            cfg: OmegaConf config object
            max_images: Maximum number of images to visualize per batch
            num_slices: Number of slices to show for 3D volumes
            slice_sampling: Slice selection mode ("uniform" or "consecutive")
            log_every_n_epochs: Log visualization every N epochs (default: 1)
        """
        super().__init__()
        self.visualizer = Visualizer(cfg, max_images=max_images)
        self.num_slices = num_slices
        self.slice_sampling = slice_sampling
        self.log_every_n_epochs = log_every_n_epochs
        self.include_val = include_val
        self.cfg = cfg
        images_cfg = cfg.monitor.logging.images
        self.channel_mode = getattr(images_cfg, "channel_mode", "all") or "all"
        self.selected_channels = getattr(images_cfg, "selected_channels", None)
        self.output_head = getattr(images_cfg, "head", None)

        # Store batch for end-of-epoch visualization
        self._last_train_batch: Optional[Dict[str, torch.Tensor]] = None
        self._last_val_batch: Optional[Dict[str, torch.Tensor]] = None
        # Next epoch at which to log per prefix; advances by log_every_n_epochs
        # after each log so val (which runs every val_check_interval epochs)
        # still fires at the first val epoch >= each 10-epoch boundary.
        self._next_log_epoch: Dict[str, int] = {"train": 0, "val": 0}

    def _should_log(self, trainer, prefix: str) -> bool:
        return (
            getattr(trainer, "is_global_zero", True)
            and (
                prefix == "train"
                or (self.include_val and not getattr(trainer, "sanity_checking", False))
            )
            and trainer.current_epoch >= self._next_log_epoch[prefix]
            and trainer.logger is not None
        )

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs: Dict[str, Any],
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
    ):
        """Store first batch for epoch-end visualization."""
        if batch_idx == 0 and self._should_log(trainer, "train"):
            self._last_train_batch = self._build_cached_batch(batch)
            # Log image+label on the very first batch (no prediction) for data sanity check.
            if trainer.current_epoch == 0 and trainer.logger is not None:
                self._log_data_check(trainer, self._last_train_batch)

    def on_validation_batch_end(
        self,
        trainer,
        pl_module,
        outputs: Dict[str, Any],
        batch: Dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        """Store first batch for epoch-end visualization."""
        if batch_idx == 0 and self._should_log(trainer, "val"):
            self._last_val_batch = self._build_cached_batch(batch)

    def on_train_epoch_end(self, trainer, pl_module):
        if self._last_train_batch is not None:
            try:
                if self._should_log(trainer, "train"):
                    self._log_cached_batch_visualization(
                        trainer, pl_module, self._last_train_batch, "train"
                    )
            finally:
                self._last_train_batch = None

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.include_val and self._last_val_batch is not None:
            try:
                if self._should_log(trainer, "val"):
                    self._log_cached_batch_visualization(
                        trainer, pl_module, self._last_val_batch, "val"
                    )
            finally:
                self._last_val_batch = None

    def _build_cached_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        tensors = {"image": batch["image"], "label": batch["label"]}
        mask = get_visualization_mask(batch)
        if mask is not None:
            tensors["mask"] = mask
        return {
            key: value[: self.visualizer.max_images].detach().cpu()
            for key, value in tensors.items()
        }

    @torch.inference_mode()
    def _log_cached_batch_visualization(
        self, trainer, pl_module, cached_batch: Dict[str, torch.Tensor], prefix: str
    ) -> None:
        """Run inference on cached batch and log visualization images."""
        next_log = self._next_log_epoch[prefix]
        step = max(1, int(self.log_every_n_epochs))
        while next_log <= trainer.current_epoch:
            next_log += step
        self._next_log_epoch[prefix] = next_log

        try:
            writer = trainer.logger.experiment
            was_training = pl_module.training
            try:
                pl_module.eval()
                pred = pl_module(cached_batch["image"].to(device=pl_module.device))
            finally:
                pl_module.train(was_training)

            image_cpu = cached_batch["image"]
            mask_cpu = cached_batch.get("mask")

            # Determine which heads to visualize.
            head_names = self._get_visualization_heads(pl_module, pred)

            for head_name in head_names:
                # Temporarily override output_head for this iteration.
                saved_head = self.output_head
                self.output_head = head_name
                try:
                    label_tensor, pred_tensor, resolved = self._select_visualization_tensors(
                        pl_module,
                        cached_batch["label"],
                        pred,
                    )
                finally:
                    self.output_head = saved_head

                label_cpu = label_tensor.cpu()
                pred_cpu = pred_tensor.cpu()
                img_viz, lbl_viz, pred_viz, mask_viz = _apply_affinity_visualization_crop_if_needed(
                    self.cfg,
                    image=image_cpu,
                    label=label_cpu,
                    pred=pred_cpu,
                    mask=mask_cpu,
                )

                head_prefix = f"{prefix}_{head_name}" if head_name else prefix
                self._log_visualization(
                    image=img_viz,
                    label=lbl_viz,
                    mask=mask_viz,
                    pred=pred_viz,
                    writer=writer,
                    iteration=trainer.current_epoch,
                    prefix=head_prefix,
                )
            if prefix == "train":
                logger.info("Saved visualization for epoch %s", trainer.current_epoch)
        except Exception as e:
            import traceback

            logger.error("%s epoch-end visualization failed: %s", prefix, e)
            logger.error("Error type: %s", type(e).__name__)
            if hasattr(e, "__traceback__"):
                logger.error(
                    "Traceback:\n%s",
                    "".join(traceback.format_exception(type(e), e, e.__traceback__)),
                )

    def _log_visualization(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
        mask: Optional[torch.Tensor],
        pred: torch.Tensor,
        writer,
        iteration: int,
        prefix: str,
    ) -> None:
        """Log either consecutive-slice or single-slice visualization."""
        if image.ndim == 5 and self.num_slices > 1:
            self.visualizer.visualize_consecutive_slices(
                volume=image,
                label=label,
                mask=mask,
                output=pred,
                writer=writer,
                iteration=iteration,
                prefix=prefix,
                num_slices=self.num_slices,
                slice_sampling=self.slice_sampling,
                channel_mode=self.channel_mode,
                selected_channels=self.selected_channels,
            )
        else:
            self.visualizer.visualize(
                volume=image,
                label=label,
                mask=mask,
                output=pred,
                iteration=iteration,
                writer=writer,
                prefix=prefix,
                channel_mode=self.channel_mode,
                selected_channels=self.selected_channels,
            )

    def _log_data_check(self, trainer, batch: Dict[str, torch.Tensor]) -> None:
        """Log image + label from the first training batch (no prediction).

        Runs once at the start of training so the user can visually verify
        data loading, augmentation, and label transforms before waiting for
        the first epoch to finish.  Only label channels are shown (no output).
        """
        try:
            writer = trainer.logger.experiment
            image = self.visualizer._prepare_volume(batch["image"].cpu())
            label = self.visualizer._prepare_volume(batch["label"].cpu())
            if image is None or label is None:
                return

            image = self.visualizer._normalize(image)
            label = self.visualizer._normalize(label)
            if image is None or label is None:
                return

            # Limit samples
            image = image[: self.visualizer.max_images]
            label = label[: self.visualizer.max_images]

            # Log input image
            writer.add_image(
                "data_check/input",
                vutils.make_grid(
                    image, nrow=min(8, self.visualizer.max_images), normalize=True, scale_each=True
                ),
                0,
            )

            # Log each label channel
            for i in range(min(label.shape[1], self.visualizer.max_channels)):
                ch = label[:, i : i + 1].repeat(1, 3, 1, 1)
                writer.add_image(
                    f"data_check/label_channel_{i}",
                    vutils.make_grid(
                        ch, nrow=min(8, self.visualizer.max_images), normalize=True, scale_each=True
                    ),
                    0,
                )

            logger.info(
                "Logged data check visualization (image + %d label channels)", label.shape[1]
            )
        except Exception as e:
            logger.warning("Data check visualization failed: %s", e)

    @staticmethod
    def _to_tensor(pred):
        """Extract a tensor from possible deep-supervision dict outputs."""
        if isinstance(pred, torch.Tensor):
            return pred
        if isinstance(pred, dict):
            for key in ("out", "pred", "logits"):
                if key in pred and isinstance(pred[key], torch.Tensor):
                    return pred[key]
            for value in pred.values():
                if isinstance(value, torch.Tensor):
                    return value
        raise TypeError(f"Unexpected prediction type for visualization: {type(pred)}")

    def _get_visualization_heads(self, pl_module, pred) -> list:
        """Return list of head names to visualize.

        If ``head: all``, returns all head names from model config (same source
        the inference/test pipeline uses for multi-head enumeration).
        Otherwise returns a single-element list with the configured head.
        """
        if isinstance(self.output_head, str) and self.output_head.strip().lower() == "all":
            cfg = getattr(pl_module, "cfg", self.cfg)
            head_names = get_model_head_names(cfg)
            if head_names:
                return head_names
        return [
            (
                self.output_head
                if isinstance(self.output_head, str) and self.output_head.strip()
                else None
            )
        ]

    def _resolve_requested_output_head(self) -> Optional[str]:
        if isinstance(self.output_head, str) and self.output_head.strip():
            return self.output_head.strip()
        return resolve_configured_output_head(
            self.cfg,
            purpose="visualization selection",
            allow_none=True,
        )

    def _select_visualization_tensors(
        self,
        pl_module,
        label: torch.Tensor,
        pred,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[str]]:
        requested_head = self._resolve_requested_output_head()
        primary_head = getattr(getattr(pl_module, "cfg", self.cfg).model, "primary_head", None)

        try:
            pred_tensor, resolved_head = select_output_tensor(
                pred,
                requested_head=requested_head,
                primary_head=primary_head,
                purpose="visualization selection",
            )
        except (TypeError, ValueError):
            if requested_head is not None:
                raise
            return label, self._to_tensor(pred), None

        if resolved_head is None:
            return label, pred_tensor, None

        target_slice = pl_module._resolve_validation_target_slice(resolved_head)
        label_tensor = (
            label
            if target_slice is None
            else pl_module._slice_tensor_channels(
                label,
                target_slice,
                context=f"visualization target slice for head '{resolved_head}'",
            )
        )
        return label_tensor, pred_tensor, resolved_head
