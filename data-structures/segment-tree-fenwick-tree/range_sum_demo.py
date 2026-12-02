"""The range-sum demo: the article's ordered output.

Three structures are built over the values 1 to 8.  A prefix sum is printed,
then index 2 is raised by 10 in all three structures, the same sums are printed
again, and the totals are compared.  The last line reports the segment tree
height and the number of Fenwick slots.

Run:  python3 range_sum_demo.py
"""
from __future__ import annotations

from range_sum import Fenwick, PrefixArray, SegmentTree

VALUES = list(range(1, 9))
UPDATE_INDEX = 2
UPDATE_DELTA = 10


def main() -> None:
    prefix = PrefixArray(VALUES)
    fenwick = Fenwick(VALUES)
    segment = SegmentTree(VALUES)

    print("range sums: prefix array, Fenwick tree and segment tree")
    print(f"build 1..8 -> total {prefix.total()}")
    print(f"prefix sum 0..4 -> {prefix.sum(0, 4)}")

    structures = (prefix, fenwick, segment)
    for structure in structures:
        structure.add(UPDATE_INDEX, UPDATE_DELTA)

    print(f"update index {UPDATE_INDEX} by +{UPDATE_DELTA} -> value {prefix.sum(2, 2)}")
    print(f"prefix sum 0..4 -> {prefix.sum(0, 4)}")
    print(f"Fenwick 0..4 -> {fenwick.sum(0, 4)}, segment tree 0..4 -> {segment.sum(0, 4)}")
    print(f"range sum 2..5 -> {prefix.sum(2, 5)}")

    totals = (prefix.total(), fenwick.total(), segment.total())
    agreement = "all three agree" if totals[0] == totals[1] == totals[2] else "totals differ"
    print(f"after the update total -> {totals[0]}, {agreement}")
    print(f"segment tree height {segment.height()}, Fenwick array {len(fenwick.tree)} slots")


if __name__ == "__main__":
    main()
