"""Cache provenance: what a cached prediction or segmentation was computed from.

Two records are built from the resolved config. ``raw_provenance`` covers everything
that changes a raw prediction's values (weights content, input paths and transforms,
model-output policy, sliding window, TTA, storage dtype, chunk layout).
``final_provenance`` adds the decode steps/graph and postprocessing on top of the raw
digest. Writers store the record on the artifact; cache lookups compare it before
reusing an auto-discovered file. Input image/mask *contents* are not hashed: only
their paths are recorded, so a volume rewritten in place is not detected.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Mapping

from .config_access import cfg_get
from .decode_spec import normalize_decode_modes, normalize_graph
from .model_outputs import resolve_output_heads

logger = logging.getLogger(__name__)

PROVENANCE_ATTR = "provenance"
PROVENANCE_DIGEST_ATTR = "provenance_digest"

# Fields left out of the records: they change speed, scheduling, logging, device
# placement or output location, never the values written. Anything not listed in a
# section that is recorded is included, so a new schema field invalidates by default.
_MODEL_EXCLUDED = (
    "loss",  # training only
    "compile",
    "compile_mode",
    "mednext_depthwise_impl",  # same convolution, different kernel
    "mednext_freeze_dummy_tensor",  # training only
    "external_weights_path",  # identity is the content hash, not the location
    "external_weights_key_prefix",  # recorded under weights
)
_DATA_SPLIT_EXCLUDED = (
    "label",
    "label_aux",
    "label_aux_type",
    "label_key",
    "split_ratio",
    "skeleton",
    "skeleton_mask",
    "name",  # output sub-directory
)
_DATA_TRANSFORM_EXCLUDED = ("train_transpose", "target_spacing", "median_shape")
_WINDOW_EXCLUDED = (
    "sw_batch_size",
    "keep_input_on_cpu",
    "distributed_sharding",
    "distributed_reduce_chunk_mb",
    "sw_device",
    "output_device",
)
_TTA_EXCLUDED = ("distributed_sharding", "distributed_reduce_chunk_mb", "empty_cache_interval")
_CHUNKING_EXCLUDED = (
    "store_uri",
    "source_revision",  # pinned separately by the object-store run manifest
    "shard_id",
    "num_shards",
    "temp_dir",
    "save_intermediate",
    "stitch",  # virtual vs copy: same voxels
    "stitching",  # decoded-chunk seams, recorded by the streamed decode markers
    "precomputed_resolution",
    "precomputed_chunk_size",
)
_AFFINITY_QC_EXCLUDED = ("mask_path", "report_path")


@dataclasses.dataclass(frozen=True)
class ProvenanceRecord:
    """Canonical JSON (sorted keys) of a provenance payload and its SHA-256."""

    json: str
    digest: str

    def attrs(self) -> dict[str, str]:
        """HDF5 attrs that carry this record."""
        return {PROVENANCE_ATTR: self.json, PROVENANCE_DIGEST_ATTR: self.digest}


class StaleCacheError(RuntimeError):
    """A cached artifact was computed under a different config and cannot be recomputed."""


def _plain(value: Any) -> Any:
    """Config value -> JSON-serialisable value with tuples and lists made equal."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Iterable):
        return [_plain(item) for item in value]
    if hasattr(value, "item"):  # numpy scalar
        return value.item()
    return str(value)


def _section(obj: Any, excluded: tuple[str, ...] = ()) -> Any:
    plain = _plain(obj)
    if isinstance(plain, dict):
        return {key: item for key, item in plain.items() if key not in excluded}
    return plain


def _record(payload: dict[str, Any]) -> ProvenanceRecord:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return ProvenanceRecord(json=text, digest=hashlib.sha256(text.encode()).hexdigest())


# One hash per weights file per process. The key includes size and mtime so a file
# replaced during a long-lived process is hashed again.
_WEIGHTS_DIGESTS: dict[tuple[str, int, int], str] = {}


def resolve_weights_path(cfg: Any, checkpoint_path: str | os.PathLike | None = None) -> str | None:
    """The weights file a run loads: ``--checkpoint``, else ``model.external_weights_path``."""
    for candidate in (checkpoint_path, cfg_get(cfg_get(cfg, "model"), "external_weights_path")):
        if candidate is not None and str(candidate).strip():
            return str(candidate).strip()
    return None


def weights_digest(path: str | os.PathLike | None) -> str | None:
    """Streaming SHA-256 of a weights file; ``None`` when there is no such file."""
    if path is None or not os.path.isfile(path):
        return None
    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
    digest = _WEIGHTS_DIGESTS.get(key)
    if digest is None:
        sha = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(4 << 20), b""):
                sha.update(block)
        digest = _WEIGHTS_DIGESTS[key] = sha.hexdigest()
    return digest


def _is_chunked(inference_cfg: Any) -> bool:
    strategy = str(cfg_get(cfg_get(inference_cfg, "execution"), "strategy", "whole_volume")).lower()
    return strategy == "chunked" or bool(
        cfg_get(cfg_get(inference_cfg, "chunking"), "enabled", False)
    )


def raw_provenance(
    cfg: Any,
    *,
    checkpoint_path: str | os.PathLike | None = None,
    mode: str = "test",
    output_head: str | None = None,
) -> ProvenanceRecord:
    """Record of everything that determines a raw prediction's values.

    ``mode`` picks the data split the prediction is computed on: ``data.val`` for
    ``"tune"``, ``data.test`` otherwise. ``output_head`` names the head a file holds
    when it is not the one the config selects (``inference.save_all_heads``); the
    record always carries the resolved head name, so such a file matches a later run
    that selects that head.
    """
    model_cfg = cfg_get(cfg, "model")
    data_cfg = cfg_get(cfg, "data")
    inference_cfg = cfg_get(cfg, "inference")
    external_path = cfg_get(model_cfg, "external_weights_path")
    inference_model = _section(cfg_get(inference_cfg, "model"))
    head = output_head or "+".join(resolve_output_heads(cfg, purpose="cache provenance"))
    if head and isinstance(inference_model, dict):
        inference_model["head"] = head

    return _record(
        {
            "weights": {
                "sha256": weights_digest(resolve_weights_path(cfg, checkpoint_path)),
                "selection": cfg_get(inference_cfg, "checkpoint_weights", "raw"),
                "key_prefix": (
                    cfg_get(model_cfg, "external_weights_key_prefix") if external_path else None
                ),
            },
            "model": _section(model_cfg, _MODEL_EXCLUDED),
            "data": {
                "split": _section(
                    cfg_get(data_cfg, "val" if mode == "tune" else "test"), _DATA_SPLIT_EXCLUDED
                ),
                "patch_size": _plain(cfg_get(cfg_get(data_cfg, "dataloader"), "patch_size")),
                "data_transform": _section(
                    cfg_get(data_cfg, "data_transform"), _DATA_TRANSFORM_EXCLUDED
                ),
                "image_transform": _section(cfg_get(data_cfg, "image_transform")),
                "mask_transform": _section(
                    cfg_get(data_cfg, "mask_transform"), _DATA_TRANSFORM_EXCLUDED
                ),
                "nnunet_preprocessing": _section(cfg_get(data_cfg, "nnunet_preprocessing")),
            },
            "inference_model": inference_model,
            "execution": _section(cfg_get(inference_cfg, "execution")),
            "window": _section(cfg_get(inference_cfg, "window"), _WINDOW_EXCLUDED),
            "test_time_augmentation": _section(
                cfg_get(inference_cfg, "test_time_augmentation"), _TTA_EXCLUDED
            ),
            "prediction_transform": _section(cfg_get(inference_cfg, "prediction_transform")),
            "save_dtype": cfg_get(inference_cfg, "save_dtype"),
            "chunking": (
                _section(cfg_get(inference_cfg, "chunking"), _CHUNKING_EXCLUDED)
                if _is_chunked(inference_cfg)
                else None
            ),
        }
    )


def final_provenance(
    cfg: Any,
    *,
    checkpoint_path: str | os.PathLike | None = None,
    mode: str = "test",
) -> ProvenanceRecord:
    """Record of a decoded segmentation: its raw prediction plus the decode that made it.

    A segmentation decoded from an explicitly named prediction file records that path
    instead of a raw digest, because nothing ties the file to the current config.
    """
    decoding_cfg = cfg_get(cfg, "decoding")
    explicit = (
        str(cfg_get(decoding_cfg, "load_prediction_path", "") or "").strip()
        or str(cfg_get(cfg_get(cfg, "inference"), "load_tta_path", "") or "").strip()
    )
    graph = cfg_get(decoding_cfg, "graph")
    steps = cfg_get(decoding_cfg, "steps")
    if graph is not None:
        decode: Any = {"graph": _plain(normalize_graph(graph))}
    else:
        decode = {"steps": _plain(normalize_decode_modes(steps or []))}

    return _record(
        {
            "raw": (
                {"explicit_prediction": explicit}
                if explicit
                else raw_provenance(cfg, checkpoint_path=checkpoint_path, mode=mode).digest
            ),
            "decode": decode,
            "postprocessing": _section(cfg_get(decoding_cfg, "postprocessing")),
            "affinity_mask_path": cfg_get(decoding_cfg, "affinity_mask_path", ""),
            "affinity_qc": _section(cfg_get(decoding_cfg, "affinity_qc"), _AFFINITY_QC_EXCLUDED),
        }
    )


def _is_hdf5_path(path: str | os.PathLike) -> bool:
    return str(path).lower().endswith((".h5", ".hdf5"))


def read_provenance(path: str | os.PathLike, dataset: str = "main") -> tuple[str, str] | None:
    """Return ``(json, digest)`` stored on an HDF5 artifact, or ``None`` when it has none."""
    if not _is_hdf5_path(path):
        return None
    import h5py

    try:
        with h5py.File(path, "r") as handle:
            attrs = handle[dataset].attrs
            if PROVENANCE_DIGEST_ATTR not in attrs:
                return None
            return str(attrs.get(PROVENANCE_ATTR, "")), str(attrs[PROVENANCE_DIGEST_ATTR])
    except (OSError, KeyError):
        return None


def stamp_provenance(
    path: str | os.PathLike, record: ProvenanceRecord, dataset: str = "main"
) -> None:
    """Store ``record`` on an existing HDF5 artifact; other formats have no place for it."""
    if not _is_hdf5_path(path) or not os.path.isfile(path):
        return
    import h5py

    with h5py.File(path, "r+") as handle:
        handle[dataset].attrs.update(record.attrs())


def stamp_volume_artifacts(
    output_dir: str | os.PathLike | None,
    volume_names: Iterable[str],
    artifact_name: str,
    record: ProvenanceRecord,
) -> None:
    """Stamp ``<output_dir>/<volume>/<artifact_name>`` for every volume that has the file."""
    if not output_dir:
        return
    for volume_name in volume_names:
        stamp_provenance(Path(output_dir) / volume_name / artifact_name, record)


def _differing_fields(stored_json: str, expected_json: str) -> list[str]:
    try:
        stored = json.loads(stored_json)
    except ValueError:
        return ["<unreadable provenance>"]
    expected = json.loads(expected_json)
    if not isinstance(stored, dict):
        return ["<unreadable provenance>"]

    fields: list[str] = []
    for key in sorted(set(stored) | set(expected)):
        old, new = stored.get(key), expected.get(key)
        if old == new:
            continue
        if isinstance(old, dict) and isinstance(new, dict):
            fields.extend(
                f"{key}.{sub}"
                for sub in sorted(set(old) | set(new))
                if old.get(sub) != new.get(sub)
            )
        else:
            fields.append(key)
    return fields or ["<digest>"]


_WARNED: set[tuple[str, str]] = set()


def _warn_once(path: str | os.PathLike, kind: str, message: str, *args: Any) -> None:
    key = (str(path), kind)
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message, *args)


def verify_cache_provenance(path: str | os.PathLike, expected: ProvenanceRecord) -> list[str]:
    """Check one auto-discovered cache file against the record the current run expects.

    Returns the fields that differ; an empty list means the file may be reused. A file
    with no stored provenance (written before provenance existed, or in a format with
    no attrs) is accepted with one warning.
    """
    stored = read_provenance(path)
    if stored is None:
        _warn_once(
            path,
            "unverified",
            "Cache %s carries no provenance record; reusing it unverified.",
            path,
        )
        return []
    stored_json, stored_digest = stored
    if stored_digest == expected.digest:
        return []
    fields = _differing_fields(stored_json, expected.json)
    _warn_once(
        path,
        expected.digest,
        "Cache %s was computed under a different config; not reusing it. Differing fields: %s",
        path,
        ", ".join(fields),
    )
    return fields


class CacheVerifier:
    """Provenance check for the auto-discovered caches of one run.

    Every cache consumer (dispatch preflight, test-step replay, tuning) asks
    :meth:`accepts` before reusing a file. Records are built on first use, so the
    weights file is hashed only when a candidate cache exists.
    """

    def __init__(
        self,
        cfg: Any,
        *,
        checkpoint_path: str | os.PathLike | None = None,
        mode: str = "test",
    ):
        self._cfg = cfg
        self._checkpoint_path = checkpoint_path
        self._mode = mode
        self.stale: dict[str, list[str]] = {}

    @cached_property
    def raw(self) -> ProvenanceRecord:
        return raw_provenance(self._cfg, checkpoint_path=self._checkpoint_path, mode=self._mode)

    @cached_property
    def final(self) -> ProvenanceRecord:
        return final_provenance(self._cfg, checkpoint_path=self._checkpoint_path, mode=self._mode)

    @property
    def has_weights(self) -> bool:
        """Whether the run names a weights file it could load to run inference again."""
        path = resolve_weights_path(self._cfg, self._checkpoint_path)
        return path is not None and os.path.isfile(path)

    def accepts(self, path: str | os.PathLike, *, final: bool) -> bool:
        """True when ``path`` matches the run's record (or carries none)."""
        fields = verify_cache_provenance(path, self.final if final else self.raw)
        if fields:
            self.stale[str(path)] = fields
            return False
        return True

    def raise_if_stale(self) -> None:
        """Raise when a cache was rejected; for runs that cannot run inference instead."""
        if not self.stale:
            return
        details = "; ".join(f"{path}: {', '.join(fields)}" for path, fields in self.stale.items())
        raise StaleCacheError(
            "Cached predictions were computed under a different config and this run has no "
            "weights to recompute them (no --checkpoint or model.external_weights_path "
            f"file). Differing fields: {details}. Pass the weights, restore the original "
            "config, or name the file explicitly with decoding.load_prediction_path."
        )


__all__ = [
    "PROVENANCE_ATTR",
    "PROVENANCE_DIGEST_ATTR",
    "CacheVerifier",
    "ProvenanceRecord",
    "StaleCacheError",
    "final_provenance",
    "raw_provenance",
    "read_provenance",
    "resolve_weights_path",
    "stamp_provenance",
    "stamp_volume_artifacts",
    "verify_cache_provenance",
    "weights_digest",
]
