"""The union-find demo: the article's ordered output.

Six singleton sets are merged into one set with five unions and a repeated
union that reports False, then two connected queries, two finds and the rank
and tree size of the final root are printed.

Run:  python3 union_find_demo.py
"""
from __future__ import annotations

from union_find import UnionFind


def flag(value: bool) -> str:
    """Format a bool the way the contract spells it."""
    return "true" if value else "false"


def main() -> None:
    uf = UnionFind(6)
    print("union-find with 6 elements")
    for a, b in ((0, 1), (2, 3), (1, 3), (0, 3), (4, 5)):
        merged = uf.union_sets(a, b)
        print(f"union {a},{b} -> {flag(merged)}, components {uf.component_count()}")
    print(
        f"connected 0,2 -> {flag(uf.connected(0, 2))}, "
        f"connected 0,4 -> {flag(uf.connected(0, 4))}"
    )
    merged = uf.union_sets(0, 5)
    print(f"union 0,5 -> {flag(merged)}, components {uf.component_count()}")
    print(f"find 0 -> {uf.find(0)}, find 5 -> {uf.find(5)}")
    print(f"root 0: rank {uf.rank_of(0)}, size {uf.tree_size(0)}")


if __name__ == "__main__":
    main()
