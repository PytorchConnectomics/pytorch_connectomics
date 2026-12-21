from __future__ import annotations

from connectomics.utils.union_find import UnionFind


def test_union_find_root_is_the_smallest_label_of_the_component():
    uf = UnionFind()
    for a, b in [(7, 9), (9, 4), (12, 11), (4, 30)]:
        uf.union(a, b)

    assert {label: uf.find(label) for label in (4, 7, 9, 30, 11, 12)} == {
        4: 4,
        7: 4,
        9: 4,
        30: 4,
        11: 11,
        12: 11,
    }
    assert uf.find(5) == 5  # an unseen label is its own component
    assert set(uf.parent) == {4, 5, 7, 9, 11, 12, 30}


def test_union_find_compresses_a_chain_deeper_than_the_recursion_limit():
    uf = UnionFind()
    depth = 5000
    uf.parent = {0: 0, **{i + 1: i for i in range(depth)}}

    assert uf.find(depth) == 0
    assert uf.parent[depth] == 0 and uf.parent[depth // 2] == 0
