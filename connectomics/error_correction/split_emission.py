"""Plan provisional object IDs while explicitly abstaining on unresolved pieces.

The operational label of an unresolved voxel remains its original parent ONLY
as a baseline placeholder. It asserts neither reattachment nor biological
must-link. A separate unresolved mask and object_assignment=0 on those voxels
are mandatory; operational labels alone cannot support quality claims.
"""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral

import numpy as np

__all__ = ["piece_counts", "plan_emission"]

_COUNT_BLOCK_VALUES = 1 << 20
_UINT64_MAX = int(np.iinfo(np.uint64).max)
_POLICY = "small-fragment-abstention/1"


def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    number = int(value)
    if not minimum <= number <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return number


def piece_counts(labels: np.ndarray) -> np.ndarray:
    """Return uint64 counts for compact positive uint32 ZYX IDs ``1..N``.

    Bincount operates on block-local dense IDs, avoiding a full-volume int64
    cast or a huge histogram for malformed, sparse input labels. Zero is ignored.
    """
    pieces = np.asarray(labels)
    if pieces.ndim != 3 or pieces.dtype != np.uint32:
        raise ValueError("pieces must be a uint32 ZYX array")
    counts: dict[int, int] = {}
    with np.nditer(
        pieces,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly"],
        order="K",
        buffersize=_COUNT_BLOCK_VALUES,
    ) as iterator:
        for values in iterator:
            block_labels, inverse = np.unique(np.asarray(values), return_inverse=True)
            sizes = np.bincount(inverse)
            for label, size in zip(block_labels.tolist(), sizes.tolist()):
                if label:
                    counts[label] = counts.get(label, 0) + size
    ids = sorted(counts)
    if any(label != index for index, label in enumerate(ids, 1)):
        raise ValueError("positive piece IDs must be compact, from 1 through N")
    return np.fromiter((counts[label] for label in ids), dtype=np.uint64, count=len(ids))


def plan_emission(
    pieces: np.ndarray,
    *,
    parent_id: int,
    maximum_id: int,
    min_resolved_voxels: int = 1000,
    protected_pieces: Iterable[int] = (),
) -> tuple[np.ndarray, int, dict]:
    """Return an operational uint64 LUT, updated maximum ID, and abstention report.

    Input is compact uint32 ZYX; zero is background. Pieces below the reporting
    size cutoff remain unresolved unless protected by an explicit constraint.
    A cutoff of zero disables size-based abstention.
    The cutoff is representation policy, not a biological decision. Protection
    preserves constraint endpoints; it does not certify anatomical correctness.

    The largest resolved proposal keeps the original parent ID; other resolved
    proposals get fresh IDs in descending size order, breaking ties by local ID.
    Unresolved pieces also retain the parent as a BASELINE PLACEHOLDER, so the
    writer MUST emit both a separate unresolved mask and object_assignment=0 on
    that mask. ``children`` aggregates operational-label mass, while its resolved
    and unresolved counts preserve the distinction. All-unresolved inputs emit
    no resolved proposal and allocate no IDs.

    ``largest_resolved_share`` excludes unresolved mass from its numerator and
    retains the whole parent in its denominator. Neither placeholder grouping
    nor masking out uncertainty may be used to improve a control metric.
    No graph traversal, physical reattachment, input mutation or I/O occurs.
    """
    array = np.asarray(pieces)
    if array.ndim != 3 or array.dtype != np.uint32:
        raise ValueError("pieces must be a uint32 ZYX array")
    parent = _integer(parent_id, "parent_id", 1, _UINT64_MAX)
    maximum = _integer(maximum_id, "maximum_id", parent, _UINT64_MAX)
    cutoff = _integer(min_resolved_voxels, "min_resolved_voxels", 0, _UINT64_MAX)
    counts = {piece: int(size) for piece, size in enumerate(piece_counts(array), 1)}
    n_pieces = len(counts)
    protected = {_integer(value, "protected piece ID", 1, n_pieces) for value in protected_pieces}
    resolved = sorted(
        piece for piece, size in counts.items() if size >= cutoff or piece in protected
    )
    resolved_set = set(resolved)
    unresolved = sorted(set(counts) - resolved_set)
    ordered = sorted(resolved, key=lambda piece: (-counts[piece], piece))
    fresh_ids = max(0, len(ordered) - 1)
    if maximum + fresh_ids > _UINT64_MAX:
        raise OverflowError("Not enough uint64 IDs for the resolved proposals")

    lut: np.ndarray = np.zeros(n_pieces + 1, dtype=np.uint64)
    if unresolved:
        lut[unresolved] = parent
    for index, piece in enumerate(ordered):
        if index:
            maximum += 1
        lut[piece] = parent if index == 0 else maximum

    target_voxels = sum(counts.values())
    unresolved_voxels = sum(counts[piece] for piece in unresolved)
    resolved_voxels = target_voxels - unresolved_voxels
    raw_largest = max(counts.values(), default=0)
    resolved_largest = counts[ordered[0]] if ordered else 0
    children_by_id: dict[int, dict] = {}
    piece_records = []
    for piece in sorted(counts):
        global_id = int(lut[piece])
        is_resolved = piece in resolved_set
        child = children_by_id.setdefault(
            global_id,
            {
                "id": str(global_id),
                "voxels": 0,
                "resolved_voxels": 0,
                "unresolved_voxels": 0,
                "resolved_piece_id": None,
                "local_pieces": [],
            },
        )
        child["voxels"] += counts[piece]
        child["local_pieces"].append(piece)
        if is_resolved:
            child["resolved_voxels"] += counts[piece]
            child["resolved_piece_id"] = piece
        else:
            child["unresolved_voxels"] += counts[piece]
        piece_records.append(
            {
                "local_piece": piece,
                "voxels": counts[piece],
                "status": "resolved_proposal" if is_resolved else "unresolved",
                "global_id": str(global_id),
                "explicit_constraint_protected": piece in protected,
            }
        )
    children = sorted(
        children_by_id.values(), key=lambda child: (int(child["id"]) != parent, int(child["id"]))
    )
    for child in children:
        child["label_role"] = (
            "resolved_proposal_with_unresolved_placeholder"
            if child["resolved_voxels"] and child["unresolved_voxels"]
            else (
                "resolved_proposal"
                if child["resolved_voxels"]
                else "unresolved_baseline_placeholder"
            )
        )
    report = {
        "policy": _POLICY,
        "policy_description": (
            "Size cutoff controls provisional ID emission, not biological correctness. "
            "Unresolved voxels retain the original parent only as a baseline placeholder; "
            "the unresolved mask and object_assignment=0 there are authoritative. "
            "No reattachment or must-link is asserted."
        ),
        "requires_status_mask": True,
        "biological_acceptance": "not_evaluated",
        "parent_id": str(parent),
        "min_resolved_voxels": cutoff,
        "target_voxels": target_voxels,
        "proposal_piece_count": n_pieces,
        "accepted_piece_count": len(resolved),
        "accepted_piece_count_semantics": "resolved proposals emitted, not biological acceptance",
        "resolved_piece_count": len(resolved),
        "unresolved_piece_count": len(unresolved),
        "resolved_voxels": resolved_voxels,
        "unresolved_voxels": unresolved_voxels,
        "resolved_piece_ids": resolved,
        "unresolved_piece_ids": unresolved,
        "protected_piece_ids": sorted(protected),
        "piece_to_global": [str(int(value)) for value in lut],
        "piece_counts": piece_records,
        "children": children,
        "allocated_new_ids": fresh_ids,
        "raw_largest_child_share": raw_largest / target_voxels if target_voxels else 0.0,
        "largest_resolved_share": resolved_largest / target_voxels if target_voxels else 0.0,
    }
    return lut, maximum, report
