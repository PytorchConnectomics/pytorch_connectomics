"""Union-find over sparse integer labels."""

from __future__ import annotations

from collections.abc import MutableMapping


class UnionFind:
    """Deterministic union-find whose component representative is its smallest label.

    Labels are added on first use. ``find`` is iterative with full path compression,
    so a long chain neither recurses nor stays long.
    """

    def __init__(self) -> None:
        self.parent: MutableMapping[int, int] = {}

    def find(self, label: int) -> int:
        label = int(label)
        root = self.parent.setdefault(label, label)
        while root != self.parent[root]:
            root = self.parent[root]
        while label != root:
            parent = self.parent[label]
            self.parent[label] = root
            label = parent
        return root

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if right_root < left_root:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root


__all__ = ["UnionFind"]
