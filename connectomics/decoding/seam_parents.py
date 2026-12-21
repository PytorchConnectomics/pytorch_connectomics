"""Local scratch storage for unusually fragmented octree split planes."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from itertools import islice

import numpy as np

from ..utils.union_find import UnionFind

# Preserve uint64 ordering in SQLite's signed integer primary key.
_BIAS = 1 << 63
_RAM_LABELS = 1 << 20
_PAGE_LABELS = 1 << 16


class _DiskParents(MutableMapping[int, int]):
    def __init__(self, parents: MutableMapping[int, int]):
        self.db = sqlite3.connect("")
        self.db.execute("PRAGMA journal_mode=OFF")
        self.db.execute("PRAGMA cache_size=-65536")
        self.db.execute("CREATE TABLE parents(id INTEGER PRIMARY KEY, root INTEGER NOT NULL)")
        self.db.executemany(
            "INSERT INTO parents VALUES (?,?)",
            ((k - _BIAS, v - _BIAS) for k, v in parents.items()),
        )

    def __getitem__(self, key: int) -> int:
        row = self.db.execute("SELECT root FROM parents WHERE id=?", (key - _BIAS,)).fetchone()
        if row is None:
            raise KeyError(key)
        return row[0] + _BIAS

    def __setitem__(self, key: int, value: int) -> None:
        self.db.execute(
            "INSERT INTO parents VALUES (?,?) ON CONFLICT(id) DO UPDATE SET root=excluded.root",
            (key - _BIAS, value - _BIAS),
        )

    def __delitem__(self, key: int) -> None:
        if not self.db.execute("DELETE FROM parents WHERE id=?", (key - _BIAS,)).rowcount:
            raise KeyError(key)

    def __len__(self) -> int:
        return self.db.execute("SELECT count(*) FROM parents").fetchone()[0]

    def __iter__(self) -> Iterator[int]:
        for (key,) in self.db.execute("SELECT id FROM parents ORDER BY id"):
            yield key + _BIAS

    def changed(self) -> Iterator[int]:
        # Fetch one page before find() performs path compression on this table.
        after = -_BIAS
        while True:
            rows = self.db.execute(
                "SELECT id FROM parents WHERE id>? AND id!=root ORDER BY id LIMIT ?",
                (after, _PAGE_LABELS),
            ).fetchall()
            if not rows:
                return
            after = rows[-1][0]
            for (key,) in rows:
                yield key + _BIAS


@contextmanager
def seam_components() -> Iterator[UnionFind]:
    components = UnionFind()
    try:
        yield components
    finally:
        if isinstance(components.parent, _DiskParents):
            components.parent.db.close()


def spill_if_needed(components: UnionFind) -> None:
    parents = components.parent
    if isinstance(parents, dict) and len(parents) > _RAM_LABELS:
        components.parent = _DiskParents(parents)


def remap_pages(components: UnionFind) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    parents = components.parent
    if isinstance(parents, _DiskParents):
        changed = parents.changed()
    else:
        changed = iter(sorted(k for k, v in parents.items() if k != v))
    while True:
        keys = np.fromiter(islice(changed, _PAGE_LABELS), dtype=np.uint64)
        if not keys.size:
            return
        targets = np.fromiter((components.find(int(k)) for k in keys), dtype=np.uint64)
        yield keys, targets
