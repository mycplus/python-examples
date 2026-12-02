"""segment_tree_misses_right.py: a half-open query given inclusive bounds.

The segment tree's recursive query is written for the half-open range
[left, right), which is a common convention, but the caller passes the
inclusive left..right bounds the class documents.  The right endpoint is never
added, so the sum is short by the value at right.  The wrong sum and the
correct sum are printed.

Run:  python3 pitfalls/segment_tree_misses_right.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from range_sum import SegmentTree

VALUES = list(range(1, 9))
LEFT = 2
RIGHT = 5


class HalfOpenSegmentTree(SegmentTree):
    """A segment tree whose query treats right as exclusive."""

    def sum(self, left: int, right: int) -> int:
        """Return values[left] + ... + values[right - 1], missing the caller's right."""
        return self._query_half_open(1, 0, self.leaves - 1, left, right)

    def _query_half_open(
        self,
        node: int,
        node_left: int,
        node_right: int,
        left: int,
        right: int,
    ) -> int:
        """Sum the values in [left, right) that fall inside the node's span."""
        if right <= node_left or node_right < left:
            return 0
        if left <= node_left and node_right < right:
            return self.tree[node]
        middle = (node_left + node_right) // 2
        return self._query_half_open(
            2 * node, node_left, middle, left, right
        ) + self._query_half_open(2 * node + 1, middle + 1, node_right, left, right)


def main() -> None:
    tree = HalfOpenSegmentTree(VALUES)
    correct = SegmentTree(VALUES).sum(LEFT, RIGHT)
    wrong = tree.sum(LEFT, RIGHT)
    print("segment_tree_misses_right: a half-open query given inclusive bounds")
    print(f"range sum {LEFT}..{RIGHT} -> wrong {wrong}, correct {correct}")


if __name__ == "__main__":
    main()
