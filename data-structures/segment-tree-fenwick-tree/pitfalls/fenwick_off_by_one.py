"""fenwick_off_by_one.py: a prefix sum walks up the tree instead of down.

A Fenwick prefix sum starts at the 1-indexed end of the prefix and removes the
low bit at every step, which visits exactly the nodes that cover values[0..index].
The update loop runs the other way, adding the low bit.  This program feeds the
update walk to a query, so it reads nodes whose ranges extend past the end of
the prefix and the sum is too large.  The wrong sum and the correct sum are
printed.

Run:  python3 pitfalls/fenwick_off_by_one.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from range_sum import Fenwick

VALUES = list(range(1, 9))
PREFIX_END = 4


def prefix_sum_wrong(tree: list[int], index: int) -> int:
    """Sum values[0..index] with the update walk, adding the low bit."""
    total = 0
    i = index + 1
    while i < len(tree):
        total += tree[i]
        i += i & -i
    return total


def main() -> None:
    fenwick = Fenwick(VALUES)
    correct = fenwick.sum(0, PREFIX_END)
    wrong = prefix_sum_wrong(fenwick.tree, PREFIX_END)
    print("fenwick_off_by_one: the prefix walk runs the wrong way")
    print(f"prefix sum 0..{PREFIX_END} -> wrong {wrong}, correct {correct}")


if __name__ == "__main__":
    main()
