"""Unit tests for PR-08: readers, shapes, decoders, error propagation, and playbooks."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import tifffile
import torch
from omegaconf import OmegaConf

from connectomics.config import Config
from connectomics.config.schema.decoding import DecodeModeConfig
from connectomics.data.io import read_hdf5, write_hdf5
from connectomics.decoding.decoders.segmentation import (
    decode_affinity_cc,
    decode_instance_binary_contour_distance,
)
from connectomics.decoding.decoders.segmentation_kernels import (
    connected_components_affinity_3d_numba_parallel,
)
from connectomics.decoding.output import write_decoded_outputs
from connectomics.decoding.stage import apply_decoding_postprocessing
from connectomics.evaluation import report as eval_report
from connectomics.evaluation.context import EvaluationContext
from connectomics.evaluation.metric_execution import align_metric_arrays
from connectomics.inference.lazy_readers import LazyVolumeAccessor
from connectomics.inference.output import write_outputs
from connectomics.playbooks import cube_decode
from connectomics.runtime import volume_pipeline
from connectomics.runtime.cache_resolver import try_cache_only_test_execution
from connectomics.runtime.prediction_cache import load_cached_predictions
from connectomics.runtime.preflight import validate_runtime_coherence
from connectomics.runtime.test_stages import _resolve_streaming_qc_channel_count
from connectomics.training.lightning.model import ConnectomicsModule
from connectomics.utils.union_find import UnionFind


def test_lazy_accessor_channel_second_transpose_and_channel_first_tiff(tmp_path: Path, caplog):
    """lazy.py handles 4D channel_second transpose, single-slice channel_first TIFF, and warns."""
    # 1. channel_second (Z, C, Y, X) with 3-axis spatial transpose must NOT build a 5-axis perm
    h5_path = tmp_path / "chan_second.h5"
    # Shape (Z=4, C=2, Y=6, X=8) -> channel_second because shape[1] <= 4 < shape[0] (wait: use Z=6)
    vol: np.ndarray = np.arange(6 * 2 * 8 * 10, dtype=np.float32).reshape(6, 2, 8, 10)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("main", data=vol)

    with LazyVolumeAccessor(
        str(h5_path),
        kind="image",
        transpose_axes=(2, 1, 0),  # (Z, Y, X) -> (X, Y, Z)
        normalize_mode="0-1",
    ) as accessor:
        assert accessor.layout == "channel_second"
        crop = accessor._read_raw_crop((0, 0, 0), (10, 8, 6))
        expected = np.transpose(np.transpose(vol, (1, 0, 2, 3)), (0, 3, 2, 1))
        assert crop.shape == (2, 10, 8, 6)
        np.testing.assert_array_equal(crop, expected)

        # Adaptive per-patch normalization emits a seam warning once
        with caplog.at_level(logging.WARNING):
            _ = accessor.read_patch(
                (0, 0, 0), (4, 4, 4), outer_pad_mode="reflect", outer_pad_value=0.0
            )
            _ = accessor.read_patch(
                (2, 2, 2), (6, 6, 6), outer_pad_mode="reflect", outer_pad_value=0.0
            )
        seam_warnings = [r for r in caplog.records if "per-patch normalization" in r.message]
        assert len(seam_warnings) == 1

    # 2. channel_first 4D TIFF (C=2, Z=5, Y=12, X=14) must NOT double-slice Y/X
    tiff_path = tmp_path / "chan_first.tiff"
    tiff_vol: np.ndarray = np.arange(2 * 5 * 12 * 14, dtype=np.uint16).reshape(2, 5, 12, 14)
    tifffile.imwrite(tiff_path, tiff_vol)

    with LazyVolumeAccessor(str(tiff_path), kind="image", normalize_mode="none") as tiff_acc:
        assert tiff_acc.layout == "channel_first"
        # Offset y=4..10, x=5..11 would become empty/truncated if sliced twice!
        sub = tiff_acc._read_raw_crop((1, 4, 5), (4, 10, 11))
        assert sub.shape == (2, 3, 6, 6)
        np.testing.assert_array_equal(sub, tiff_vol[:, 1:4, 4:10, 5:11])


def _seam_warning_count(tmp_path: Path, caplog, mode: str) -> int:
    h5_path = tmp_path / f"norm_{mode}.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("main", data=np.arange(6 * 8 * 10, dtype=np.float32).reshape(6, 8, 10))
    caplog.clear()
    with LazyVolumeAccessor(str(h5_path), kind="image", normalize_mode=mode) as accessor:
        with caplog.at_level(logging.WARNING):
            for _ in range(2):
                accessor.read_patch(
                    (0, 0, 0), (4, 4, 4), outer_pad_mode="reflect", outer_pad_value=0.0
                )
    return len([r for r in caplog.records if "per-patch normalization" in r.message])


def test_lazy_accessor_seam_warning_covers_the_real_per_patch_modes(tmp_path: Path, caplog):
    """'normal' (z-score) and '0-1' use patch-local statistics; fixed-scale modes do not."""
    assert _seam_warning_count(tmp_path, caplog, "normal") == 1
    assert _seam_warning_count(tmp_path, caplog, "0-1") == 1
    assert _seam_warning_count(tmp_path, caplog, "divide-255") == 0


def test_lazy_accessor_tiff_reads_only_requested_pages_for_both_channel_layouts(
    tmp_path: Path, monkeypatch
):
    """4D TIFFs with one (Y, X) page per (axis0, axis1) are read by C-order page keys."""
    read_keys: list = []
    orig_asarray = tifffile.TiffFile.asarray

    def _spy_asarray(self, *args, **kwargs):
        read_keys.append(kwargs.get("key"))
        return orig_asarray(self, *args, **kwargs)

    # channel_first (C=2, Z=5, Y, X): page c * Z + z holds vol[c, z].
    cf_path = tmp_path / "chan_first.tiff"
    cf_vol: np.ndarray = np.arange(2 * 5 * 12 * 14, dtype=np.uint16).reshape(2, 5, 12, 14)
    tifffile.imwrite(cf_path, cf_vol)
    with tifffile.TiffFile(cf_path) as tif:
        assert len(tif.pages) == 10
        np.testing.assert_array_equal(tif.pages[1 * 5 + 3].asarray(), cf_vol[1, 3])

    # channel_second (Z=5, C=2, Y, X): page z * C + c holds vol[z, c].
    cs_path = tmp_path / "chan_second.tiff"
    cs_vol: np.ndarray = np.arange(5 * 2 * 12 * 14, dtype=np.uint16).reshape(5, 2, 12, 14)
    tifffile.imwrite(cs_path, cs_vol)
    with tifffile.TiffFile(cs_path) as tif:
        assert len(tif.pages) == 10
        np.testing.assert_array_equal(tif.pages[3 * 2 + 1].asarray(), cs_vol[3, 1])

    monkeypatch.setattr(tifffile.TiffFile, "asarray", _spy_asarray)

    with LazyVolumeAccessor(str(cf_path), kind="image", normalize_mode="none") as acc:
        assert acc.layout == "channel_first"
        sub = acc._read_raw_crop((1, 4, 5), (4, 10, 11))
    np.testing.assert_array_equal(sub, cf_vol[:, 1:4, 4:10, 5:11])
    # Only the 2 * 3 requested pages are read, never the whole file.
    assert read_keys == [[1, 2, 3, 6, 7, 8]]

    read_keys.clear()
    with LazyVolumeAccessor(str(cs_path), kind="image", normalize_mode="none") as acc:
        assert acc.layout == "channel_second"
        sub = acc._read_raw_crop((1, 4, 5), (4, 10, 11))
    np.testing.assert_array_equal(sub, np.transpose(cs_vol, (1, 0, 2, 3))[:, 1:4, 4:10, 5:11])
    assert read_keys == [[2, 3, 4, 5, 6, 7]]


def test_write_outputs_and_decoded_preserve_singleton_spatial_dims_and_fail_loudly(tmp_path: Path):
    """write_outputs and write_decoded_outputs keep D=1 spatial axis and fail on bad format."""
    cfg = Config()
    cfg.inference.save_path = str(tmp_path)
    cfg.decoding.save_path = str(tmp_path)

    # 1-slice 3D volume: (B=1, C=1, D=1, H=8, W=10) -> saved as (1, 8, 10), NOT 2D (8, 10)
    pred_1slice: np.ndarray = np.ones((1, 1, 1, 8, 10), dtype=np.float32)
    write_outputs(cfg, pred_1slice, ["vol_1slice"], suffix="pred.h5", mode="test")
    saved_pred = read_hdf5(str(tmp_path / "vol_1slice" / "pred.h5"), dataset="main")
    assert saved_pred.shape == (1, 8, 10)

    # Multi-channel 1-slice affinity: (B=1, C=3, D=1, H=8, W=10) -> saved as (3, 1, 8, 10)
    aff_1slice: np.ndarray = np.ones((1, 3, 1, 8, 10), dtype=np.float32)
    write_outputs(cfg, aff_1slice, ["aff_1slice"], suffix="aff.h5", mode="test")
    saved_aff = read_hdf5(str(tmp_path / "aff_1slice" / "aff.h5"), dataset="main")
    assert saved_aff.shape == (3, 1, 8, 10)

    # Decoded 1-slice segmentation: (B=1, D=1, H=8, W=10) -> saved as (1, 8, 10)
    seg_1slice: np.ndarray = np.ones((1, 1, 8, 10), dtype=np.uint16)
    write_decoded_outputs(cfg, seg_1slice, ["seg_1slice"], suffix="seg.h5")
    saved_seg = read_hdf5(str(tmp_path / "seg_1slice" / "seg.h5"), dataset="main")
    assert saved_seg.shape == (1, 8, 10)

    # The real single-volume decode output is 3D (D=1, H, W) with one filename: one volume,
    # not a batch of one 2D image.
    write_decoded_outputs(cfg, seg_1slice[0], ["seg_3d"], suffix="seg.h5")
    saved_seg_3d = read_hdf5(str(tmp_path / "seg_3d" / "seg.h5"), dataset="main")
    assert saved_seg_3d.shape == (1, 8, 10)

    # Unknown output format raises ValueError instead of silently skipping
    cfg.inference.save_backend = "bogus_format"
    with pytest.raises(ValueError, match="Unknown output format"):
        write_outputs(cfg, pred_1slice, ["bad_fmt"], suffix="pred.h5", mode="test")


def _preflight_cfg() -> Config:
    cfg = Config()
    cfg.model.input_size = [48, 96, 96]
    cfg.model.output_size = [48, 96, 96]
    cfg.data.dataloader.patch_size = [48, 96, 96]
    cfg.optimization.scheduler.name = "MultiStepLR"
    cfg.inference.save_results = True
    return cfg


def test_preflight_rejects_unsupported_save_backend_before_inference():
    """An unwritable inference.save_backend fails at config validation, not after inference."""
    cfg = _preflight_cfg()
    cfg.inference.save_backend = "zarr"
    with pytest.raises(ValueError, match="inference.save_backend='zarr' is not supported"):
        validate_runtime_coherence(cfg)
    cfg.inference.save_results = False  # nothing is written, so nothing to reject
    validate_runtime_coherence(cfg)

    cfg = _preflight_cfg()
    cfg.inference.save_backend = "png"
    cfg.model.out_channels = 3
    with pytest.raises(ValueError, match="cannot store the 3-channel prediction"):
        validate_runtime_coherence(cfg)
    cfg.inference.model.select_channel = [0]
    validate_runtime_coherence(cfg)

    for backend in ("h5", "tiff", "nii.gz"):
        cfg = _preflight_cfg()
        cfg.model.out_channels = 3
        cfg.inference.save_backend = backend
        validate_runtime_coherence(cfg)


def test_compute_test_metrics_checks_label_shape_before_expensive_metrics(monkeypatch):
    """A label/prediction shape mismatch raises before tube/morphology/NERL are computed."""
    computed: list[str] = []
    from connectomics.evaluation import morphology, tube

    for module, name in (
        (tube, "compute_tube_metrics"),
        (morphology, "compute_morphology_metrics"),
        (eval_report, "compute_nerl_metrics"),
    ):
        monkeypatch.setattr(module, name, lambda *a, _name=name, **kw: computed.append(_name))
    context = EvaluationContext(
        cfg=Config(),
        evaluation_cfg=SimpleNamespace(metrics=["tube", "morphology", "nerl", "adapted_rand"]),
        enabled=True,
        metrics_sink=lambda _metrics: None,
    )
    with pytest.raises(ValueError, match="incompatible shapes"):
        eval_report.compute_test_metrics(
            context,
            np.zeros((4, 4, 4), dtype=np.uint32),
            torch.zeros((4, 6, 6), dtype=torch.int64),
        )
    assert computed == []


def test_save_metrics_writes_main_report_before_optional_exports(tmp_path: Path, monkeypatch):
    """A failing optional NERL export must not lose eval_*.txt; a working one is linked in it."""
    cfg = Config()
    context = EvaluationContext(cfg=cfg, inference_cfg=cfg.inference, output_path=tmp_path)

    def _metrics(volume_name: str) -> dict:
        return {
            "volume_name": volume_name,
            "nerl": 0.5,
            "nerl_per_gt_erl": np.ones((1, 2)),
            "nerl_gt_segment_ids": [1],
        }

    eval_report.save_metrics_to_file(context, _metrics("ok"))
    (ok_txt,) = (tmp_path / "ok").glob("eval_*.txt")
    assert "Per-GT ERL File:" in ok_txt.read_text()
    assert len(list((tmp_path / "ok").glob("eval_*_nerl_per_gt_erl.npz"))) == 1

    def _failing_savez(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(eval_report.np, "savez_compressed", _failing_savez)
    with pytest.raises(OSError, match="disk full"):
        eval_report.save_metrics_to_file(context, _metrics("bad"))
    (bad_txt,) = (tmp_path / "bad").glob("eval_*.txt")
    assert "NERL:" in bad_txt.read_text()


def test_affinity_cc_non_convergence_message_names_real_options():
    """decode_affinity_cc exposes no max_iters, so the error must not tell users to raise it."""
    hard_aff = np.ones((3, 4, 4, 4), dtype=bool)
    with pytest.raises(RuntimeError, match="did not converge") as exc_info:
        connected_components_affinity_3d_numba_parallel(hard_aff, max_iters=0)
    assert "increase max_iters" not in str(exc_info.value)
    assert "numba_serial" in str(exc_info.value)


def test_apply_postprocessing_handles_batch_gt_1_and_raises_on_bad_transpose():
    """instance_cc3d processes every batch element and bad output_transpose raises ValueError."""
    # Batch of 2 volumes (B=2, D=4, H=6, W=6) with distinct components in item 1
    batch = np.zeros((2, 4, 6, 6), dtype=np.uint8)
    batch[0, 1:3, 1:3, 1:3] = 1
    batch[1, 0:2, 0:2, 0:2] = 1
    batch[1, 2:4, 4:6, 4:6] = 1

    cfg = SimpleNamespace(
        decoding=SimpleNamespace(
            postprocessing=SimpleNamespace(
                enabled=True,
                binary=None,
                instance_cc3d={"connectivity": 6, "min_size": 0},
                output_transpose=[],
            )
        )
    )
    out = apply_decoding_postprocessing(cfg, batch)
    assert out.shape == (2, 4, 6, 6)
    assert out[0].max() == 1
    assert out[1].max() == 2  # Batch item 1 was NOT dropped!

    bad_cfg = SimpleNamespace(
        decoding=SimpleNamespace(
            postprocessing=SimpleNamespace(
                enabled=True,
                binary=None,
                instance_cc3d=None,
                output_transpose=[0, 1],  # Invalid for 4D array
            )
        )
    )
    with pytest.raises(ValueError, match="output_transpose"):
        apply_decoding_postprocessing(bad_cfg, batch)


def test_variable_shape_multi_volume_cache_reload(tmp_path: Path):
    """Multi-volume test sets with differing spatial shapes reload from cache without crashing."""
    # Create two dummy input volumes and matching cached intermediate predictions with diff shapes
    img_a = tmp_path / "vol_a.h5"
    img_b = tmp_path / "vol_b.h5"
    write_hdf5(img_a, np.zeros((4, 8, 8), dtype=np.uint8), dataset="main")
    write_hdf5(img_b, np.zeros((6, 10, 12), dtype=np.uint8), dataset="main")

    out_dir = tmp_path / "results"
    cfg = Config()
    cfg.model.out_channels = 3
    cfg.model.loss.losses = [{"function": "BCEWithLogitsLoss", "weight": 1.0}]
    cfg.inference.save_path = str(out_dir)
    cfg.inference.test_time_augmentation.enabled = False
    cfg.decoding.save_path = str(out_dir)
    cfg.decoding.enabled = True
    cfg.decoding.steps = [
        DecodeModeConfig(name="decode_affinity_cc", kwargs={"threshold": 0.5, "backend": "numba"})
    ]
    cfg.evaluation.enabled = False
    cfg.data.test.image = [str(img_a), str(img_b)]

    raw_suffix = "raw_x1.h5"
    (out_dir / "vol_a").mkdir(parents=True)
    (out_dir / "vol_b").mkdir(parents=True)
    write_hdf5(out_dir / "vol_a" / raw_suffix, np.full((3, 4, 8, 8), 0.9, dtype=np.float32))
    write_hdf5(out_dir / "vol_b" / raw_suffix, np.full((3, 6, 10, 12), 0.9, dtype=np.float32))

    # 1. load_cached_predictions returns list of arrays on shape mismatch
    module = ConnectomicsModule(cfg, model=torch.nn.Identity(), skip_loss=True)
    preds, loaded, suffix = load_cached_predictions(
        module, str(out_dir), ["vol_a", "vol_b"], raw_suffix, "test"
    )
    assert loaded is True
    assert suffix == raw_suffix
    assert isinstance(preds, list)
    assert [p.shape for p in preds] == [(3, 4, 8, 8), (3, 6, 10, 12)]

    # 2. Replay decodes and saves the variable-shape volumes cleanly, one shard at a time
    from connectomics.runtime.sharding import shard_test_datamodule
    from connectomics.runtime.test_context import PredictionReplayModule
    from connectomics.runtime.test_runner import attach_test_runner, run_prediction_replay
    from connectomics.training.lightning import create_datamodule
    from connectomics.utils.output_naming import final_prediction_output_tag

    assert try_cache_only_test_execution(cfg, mode="test") is False
    cfg.system.num_workers = 0
    final_tag = final_prediction_output_tag(cfg)
    for shard_id, (done, pending) in enumerate([("vol_a", "vol_b"), ("vol_b", None)]):
        replay = PredictionReplayModule(cfg)
        attach_test_runner(replay)
        datamodule = shard_test_datamodule(create_datamodule(cfg, mode="test"), shard_id, 2)
        assert run_prediction_replay(replay, datamodule) == {}
        assert (out_dir / done / final_tag).exists()
        assert pending is None or not (out_dir / pending / final_tag).exists()
    assert try_cache_only_test_execution(cfg, mode="test") is True
    assert read_hdf5(str(out_dir / "vol_a" / final_tag)).shape == (4, 8, 8)
    assert read_hdf5(str(out_dir / "vol_b" / final_tag)).shape == (6, 10, 12)


def test_streaming_qc_channel_count_respects_head_and_select_channel():
    """Streaming QC channel width honors multi-head out_channels and inference select_channel."""
    cfg = Config()
    cfg.model.out_channels = 12
    cfg.model.heads = {
        "affinity": {"out_channels": 9, "num_blocks": 0},
        "sdt": {"out_channels": 1, "num_blocks": 0},
    }
    assert _resolve_streaming_qc_channel_count(cfg, selected_output_head="affinity") == 9
    assert _resolve_streaming_qc_channel_count(cfg, selected_output_head="sdt") == 1

    cfg.inference.model.select_channel = [0, 1, 2]
    assert _resolve_streaming_qc_channel_count(cfg, selected_output_head="affinity") == 3


def test_decoders_non_mutating_and_affinity_cc_safety():
    """Watershed does not mutate caller input; affinity_cc warns on cc3d and keeps [0,0,0]."""
    preds = np.zeros((3, 6, 8, 8), dtype=np.float32)
    preds[0, 1:5, 2:6, 2:6] = 5.0  # strong foreground logit (sigmoid > 0.99)
    preds[1, :, :, :] = -5.0  # low contour logit (sigmoid < 0.01)
    preds[2, :, :, :] = -0.75  # negative distance outside object
    preds[2, 1:5, 2:6, 2:6] = 0.8
    preds_before = preds.copy()

    seg = decode_instance_binary_contour_distance(
        preds,
        binary_threshold=(0.9, 0.5),
        contour_threshold=(0.8, 1.0),
        distance_threshold=(0.5, 0.0),
        min_seed_size=1,
        min_instance_size=1,
    )
    assert seg.max() >= 1
    np.testing.assert_array_equal(preds, preds_before)  # Caller's negative distances untouched!

    # All-foreground affinities: backend='cc3d' warns and does NOT corrupt voxel [0, 0, 0] to 0
    all_fg_aff = np.ones((3, 4, 4, 4), dtype=np.float32)
    with pytest.warns(UserWarning, match="hard_aff.any"):
        seg_cc = decode_affinity_cc(all_fg_aff, threshold=0.5, backend="cc3d")
    assert seg_cc[0, 0, 0] != 0
    assert (seg_cc == seg_cc[0, 0, 0]).all()


def test_union_find_iterative_handles_deep_chain_without_recursion_error():
    """Iterative UnionFind.find handles chains deeper than Python's recursion limit."""
    uf = UnionFind()
    depth = 3000
    for i in range(depth):
        uf.parent[i + 1] = i
    uf.parent[0] = 0
    assert uf.find(depth) == 0
    # Path compression updated intermediate nodes directly to root
    assert uf.parent[depth] == 0


def test_align_metric_arrays_raises_on_incompatible_shapes():
    """align_metric_arrays raises ValueError instead of silently returning (None, None)."""
    with pytest.raises(ValueError, match="incompatible shapes"):
        align_metric_arrays(np.zeros((4, 4, 4)), np.zeros((4, 6, 6)))


def test_cube_decode_from_scratch_build_steps_is_side_effect_free(tmp_path: Path):
    """build_steps and dry-run with em_bbox set create zero files/dirs on disk."""
    tutorial = tmp_path / "tutorial"
    tutorial.mkdir()
    output_root = tmp_path / "out"
    dataset_root = tmp_path / "data"

    params = OmegaConf.create(
        {
            "pipeline": "cube_from_scratch",
            "paths": {"dataset_root": str(dataset_root), "output_root": str(output_root)},
            "download": {
                "enabled": False,
                "em_source": "precomputed://example",
                "em_bbox": [0, 16, 0, 32, 0, 32],
                "slab": 16,
                "tile_xy": 32,
                "num_shards": 1,
                "train_zip": "https://example.com/train.zip",
                "checkpoint_url": "https://example.com/model.ckpt",
                "cpus": 2,
                "memory": "4G",
                "time": "00:10:00",
            },
            "mask": {
                "enabled": False,
                "num_shards": 1,
                "cpus": 2,
                "memory": "4G",
                "time": "00:10:00",
            },
            "train": {
                "enabled": True,
                "num_gpus": 1,
                "cpus": 4,
                "memory": "16G",
                "time": "01:00:00",
            },
            "inference": {"num_shards": 1, "cpus": 4, "memory": "16G", "time": "01:00:00"},
            "abiss": {"cpus": 8, "memory": "32G", "time": "01:00:00"},
            "error_correction": {
                "partition": "gpu",
                "cpus": 16,
                "memory": "128G",
                "time": "01:00:00",
            },
            "data": {
                "raw_em": str(dataset_root / "em.zarr/main"),
                "tissue_mask": str(dataset_root / "tissue.zarr"),
                "keep_mask": str(dataset_root / "keep.zarr"),
                "dense_images": str(dataset_root / "train/imgs"),
                "dense_labels": str(dataset_root / "train/lbls"),
                "skeletons": str(dataset_root / "skels.pkl"),
                "ffn_node_lut": str(dataset_root / "lut.json"),
                "nucleus_volume": "",
            },
            "cluster": {
                "launcher": "slurm",
                "partition": "gpu",
                "account": "myacct",
                "download": {"cpus": 2, "memory": "4G", "time": "00:10:00"},
                "mask": {"cpus": 2, "memory": "4G", "time": "00:10:00"},
                "train": {"cpus": 4, "memory": "16G", "time": "01:00:00"},
                "inference": {"cpus": 4, "memory": "16G", "time": "01:00:00"},
                "abiss": {"cpus": 8, "memory": "32G", "time": "01:00:00"},
                "error_correction": {"cpus": 16, "memory": "128G", "time": "02:00:00"},
            },
        }
    )

    # Minimal workflow YAMLs needed by _from_scratch_steps
    (tutorial / "params.yaml").write_text(OmegaConf.to_yaml({"params": params}))
    (tutorial / "1_train.yaml").write_text(
        OmegaConf.to_yaml({"save_path": str(output_root / "train")})
    )
    (tutorial / "2_infer.yaml").write_text(
        OmegaConf.to_yaml(
            {"save_path": str(output_root / "infer"), "decoding": {"save_suffix": ""}}
        )
    )
    (tutorial / "3_abiss.yaml").write_text(
        OmegaConf.to_yaml(
            {
                "abiss_chunk": {
                    "abiss_home": str(tmp_path / "abiss_home"),
                    "seg_chunk_size_xyz": [16, 16, 16],
                    "param": {
                        "BBOX": [0, 0, 0, 64, 64, 32],
                        "CHUNK_SIZE": [32, 32, 16],
                        "AFF_PATH": f"file://{output_root / 'aff.h5'}",
                        "SEG_PATH": f"file://{output_root / 'seg'}",
                        "AFF_KEEP_MASK": str(dataset_root / "keep.zarr"),
                        "WS_HIGH_THRESHOLD": 0.9,
                        "WS_LOW_THRESHOLD": 0.05,
                        "AGG_THRESHOLD": 0.7,
                    },
                }
            }
        )
    )
    (tutorial / "4_error_correction.yaml").write_text(
        OmegaConf.to_yaml(
            {
                "error_correction": {
                    "workdir": str(output_root / "ec"),
                    "core_xyz": [16, 16, 16],
                    "volume_shape_zyx": [32, 64, 64],
                    "expected_chunks": 8,
                    "task_count": 4,
                    "output_segmentation": str(output_root / "ec_seg"),
                    "segmentation": str(output_root / "seg"),
                    "affinity_chunks": str(output_root / "aff_chunks"),
                    "keep_mask": str(dataset_root / "keep.zarr"),
                    "nucleus_manifest": str(output_root / "nuc_manifest.json"),
                    "size_glob": str(output_root / "sizes/*.json"),
                }
            }
        )
    )

    before_entries = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))

    steps = cube_decode.build_steps(params, tutorial)
    assert volume_pipeline.execute_steps(steps, launcher="slurm", dry_run=True) == 0

    after_entries = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    # Strictly read-only: zero files or directories created anywhere under tmp_path!
    assert after_entries == before_entries
    assert not output_root.exists()

    # Check deterministic checkpoint resolution (no fragile `ls -t`) and resource flag preservation
    by_name = {s.name: s for s in steps}
    assert "ls -t" not in by_name["infer"].command
    assert "last.ckpt" in by_name["infer"].command

    # A missing trained checkpoint must abort the infer step before main.py starts
    # (a failing `$(...)` argument alone would still run it with --checkpoint "").
    main_py = f"{cube_decode.PYTHON} scripts/main.py"
    assert by_name["infer"].command.count(main_py) == 1
    probe = by_name["infer"].command.replace(main_py, "echo MAIN_RAN")
    missing = subprocess.run(probe, shell=True, capture_output=True, text=True)
    assert missing.returncode != 0
    assert "MAIN_RAN" not in missing.stdout
    assert "No trained checkpoint found" in missing.stderr

    ckpt = output_root / "train" / "run_1" / "checkpoints" / "last.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.touch()
    found = subprocess.run(probe, shell=True, capture_output=True, text=True)
    assert found.returncode == 0
    assert f"--checkpoint {ckpt}" in found.stdout
    ec_array_resources = by_name["ec"].chain[1][3]
    assert "-A myacct" in ec_array_resources
    assert "-c 8" in ec_array_resources
    assert "--mem 64G" in ec_array_resources
    assert "-t 01:00:00" in ec_array_resources


def test_single_rank_chunked_inference_honors_precomputed_and_abiss_convention(
    tmp_path: Path, monkeypatch
):
    """Single-rank run_chunked_prediction_inference honors precomputed=True and abiss shift."""
    from connectomics.inference import chunked as chunked_mod

    img_path = tmp_path / "vol.h5"
    write_hdf5(img_path, np.zeros((4, 8, 8), dtype=np.float32), dataset="main")

    written_blocks: list[tuple[tuple, np.ndarray]] = []

    class _FakeCV:
        def __setitem__(self, key, val):
            written_blocks.append((key, np.array(val, copy=True)))

    abiss_calls: list[tuple[int, ...]] = []
    orig_to_abiss = chunked_mod._to_abiss_affinity_convention

    def _spy_to_abiss(arr):
        abiss_calls.append(tuple(arr.shape))
        return orig_to_abiss(arr)

    monkeypatch.setattr(chunked_mod, "_to_abiss_affinity_convention", _spy_to_abiss)
    monkeypatch.setattr(chunked_mod, "_open_precomputed_layer", lambda *a, **kw: _FakeCV())
    predicted_regions: list[tuple] = []

    def _fake_predict(_cfg, _fn, _p, region_start, region_stop, **_kw):
        predicted_regions.append((tuple(region_start), tuple(region_stop)))
        return torch.ones(
            (
                1,
                3,
                region_stop[0] - region_start[0],
                region_stop[1] - region_start[1],
                region_stop[2] - region_start[2],
            ),
            dtype=torch.float32,
        )

    monkeypatch.setattr(chunked_mod, "lazy_predict_region", _fake_predict)

    cfg = Config()
    cfg.model.out_channels = 3
    cfg.data.dataloader.patch_size = [4, 8, 8]
    cfg.inference.chunking.enabled = True
    cfg.inference.chunking.chunk_size = [4, 8, 8]
    cfg.inference.chunking.halo = [0, 0, 0]
    cfg.inference.chunking.output_mode = "raw_prediction"
    cfg.inference.chunking.precomputed = True
    cfg.inference.chunking.precomputed_resolution = [8, 8, 30]
    cfg.inference.chunking.precomputed_chunk_size = [8, 8, 4]
    cfg.inference.chunking.precomputed_affinity_convention = "abiss"

    qc_updates: list[tuple[tuple, int]] = []
    qc_callback = SimpleNamespace(
        update=lambda arr, *, z_offset, z_axis: qc_updates.append((arr.shape, z_offset))
    )

    out_path = tmp_path / "aff.h5"

    def _run() -> Path:
        return chunked_mod.run_chunked_prediction_inference(
            cfg,
            lambda x: x,
            str(img_path),
            output_path=out_path,
            device=torch.device("cpu"),
            qc_streaming_callback=qc_callback,
        )

    assert _run() == out_path.with_suffix("")
    assert abiss_calls == [(3, 4, 8, 8)]
    assert len(written_blocks) == 1
    _key, block = written_blocks[0]
    assert block.shape == (8, 8, 4, 3)
    assert qc_updates == [((3, 4, 8, 8), 0)]

    # Re-running resumes from the per-chunk .done marker: no second prediction or write.
    assert len(list(Path(f"{out_path}.chunks.done").glob("*.done"))) == 1
    assert _run() == out_path.with_suffix("")
    assert len(predicted_regions) == 1
    assert len(written_blocks) == 1
