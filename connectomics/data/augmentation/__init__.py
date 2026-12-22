"""Build and run paired image, label and mask transforms."""

from importlib import import_module

_LAZY_EXPORTS = {
    "RandCutBlurd": "connectomics.data.augmentation.artifact_sim",
    "RandCutNoised": "connectomics.data.augmentation.artifact_sim",
    "RandLostSectiond": "connectomics.data.augmentation.artifact_sim",
    "RandMisAlignmentd": "connectomics.data.augmentation.artifact_sim",
    "RandMissingPartsd": "connectomics.data.augmentation.artifact_sim",
    "RandMissingSectiond": "connectomics.data.augmentation.artifact_sim",
    "RandMotionBlurd": "connectomics.data.augmentation.artifact_sim",
    "RandSliceDropd": "connectomics.data.augmentation.artifact_sim",
    "RandSliceDropZd": "connectomics.data.augmentation.artifact_sim",
    "RandSliceShiftd": "connectomics.data.augmentation.artifact_sim",
    "RandSliceShiftZd": "connectomics.data.augmentation.artifact_sim",
    "build_test_transforms": "connectomics.data.augmentation.build",
    "build_train_transforms": "connectomics.data.augmentation.build",
    "build_val_transforms": "connectomics.data.augmentation.build",
    "RandMixupd": "connectomics.data.augmentation.intensity",
    "RandAxisPermuted": "connectomics.data.augmentation.spatial",
    "RandCopyPasted": "connectomics.data.augmentation.spatial",
    "RandRotate90Alld": "connectomics.data.augmentation.spatial",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = [
    # Factory functions for building augmentation pipelines
    "build_train_transforms",
    "build_val_transforms",
    "build_test_transforms",
    "RandAxisPermuted",
    "RandRotate90Alld",
    "RandSliceDropd",
    "RandSliceShiftd",
    "RandSliceShiftZd",
    "RandSliceDropZd",
    "RandMisAlignmentd",
    "RandMissingSectiond",
    "RandLostSectiond",
    "RandMissingPartsd",
    "RandMotionBlurd",
    "RandCutNoised",
    "RandCutBlurd",
    "RandMixupd",
    "RandCopyPasted",
]
