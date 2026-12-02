"""Range sums with point updates: prefix array, Fenwick tree and segment tree.

All three classes answer the same questions over integer values indexed from
0 to n - 1:

    build(values)          initialise from a list of at least one value
    add(index, delta)      values[index] += delta
    sum(left, right)       values[left] + ... + values[right], both ends included
    total()                the sum of the whole list

The constructor calls build and keeps its own copy of the values, so a caller
can reuse the list it passed.  Python integers have no fixed width, so every
sum here is exact and the checksums in the experiment cannot overflow.

Costs, with n values.  The prefix array is the fast one to build and query and
the slow one to update; the Fenwick tree and the segment tree pay O(log n) for
every operation:

    PrefixArray    build O(n)  add O(n)      sum O(1)     total O(1)
    Fenwick        build O(n)  add O(log n)  sum O(log n) total O(log n)
    SegmentTree    build O(n)  add O(log n)  sum O(log n) total O(1)

Validation: build raises ValueError for an empty list, add raises IndexError
for an index outside 0 to n - 1, and sum raises IndexError unless
0 <= left <= right < n.  Python reads a negative index from the end of a list,
so the checks are explicit instead of trusting the list lookup.
"""
from __future__ import annotations

from collections.abc import Sequence


def _check_index(index: int, n: int) -> None:
    """Raise IndexError unless index is an element index."""
    if not 0 <= index < n:
        raise IndexError(f"index {index} is outside 0 to {n - 1}")


def _check_range(left: int, right: int, n: int) -> None:
    """Raise IndexError unless left..right is an inclusive range of elements."""
    if not 0 <= left <= right < n:
        raise IndexError(f"range {left}..{right} is outside 0 to {n - 1}")


class PrefixArray:
    """Range sums over prefix sums, with the suffix rebuilt after every update.

    ``prefix[i]`` holds the sum of the first i values, with prefix[0] = 0, so a
    range sum is prefix[right + 1] - prefix[left].  One update changes every
    prefix entry after the index, which is the O(n) rebuild that makes the
    array lose the mixed workload.
    """

    def __init__(self, values: Sequence[int]) -> None:
        self.build(values)

    def build(self, values: Sequence[int]) -> None:
        """Rebuild from values, a list of at least one integer."""
        if len(values) < 1:
            raise ValueError("a range-sum structure needs at least one value")
        self.n = len(values)
        self.values = list(values)
        self.prefix = [0] * (self.n + 1)
        running_sum = 0
        for i, value in enumerate(self.values):
            running_sum += value
            self.prefix[i + 1] = running_sum

    def add(self, index: int, delta: int) -> None:
        """Add delta to values[index] and rebuild the prefix sums after it."""
        _check_index(index, self.n)
        self.values[index] += delta
        for i in range(index + 1, self.n + 1):
            self.prefix[i] += delta

    def sum(self, left: int, right: int) -> int:
        """Return values[left] + ... + values[right], both ends included."""
        _check_range(left, right, self.n)
        return self.prefix[right + 1] - self.prefix[left]

    def total(self) -> int:
        """Return the sum of the whole list."""
        return self.prefix[self.n]


class Fenwick:
    """A Fenwick tree, or binary indexed tree, over a 1-indexed array.

    ``tree`` has n + 1 slots and slot 0 is unused.  Slot i covers the
    lowbit(i) = i & -i values that end at i: tree[4] covers values 0 to 3 and
    tree[6] covers values 4 and 5.  A prefix sum walks down from the end of the
    prefix by removing the low bit, an update walks up by adding it, and both
    walks visit O(log n) slots.
    """

    def __init__(self, values: Sequence[int]) -> None:
        self.build(values)

    def build(self, values: Sequence[int]) -> None:
        """Rebuild from values in O(n) by pushing each slot into its parent."""
        if len(values) < 1:
            raise ValueError("a range-sum structure needs at least one value")
        self.n = len(values)
        self.tree = [0] * (self.n + 1)
        for i, value in enumerate(values, start=1):
            self.tree[i] += value
            parent = i + (i & -i)
            if parent <= self.n:
                self.tree[parent] += self.tree[i]

    def add(self, index: int, delta: int) -> None:
        """Add delta to values[index], walking up the tree by the low bit."""
        _check_index(index, self.n)
        i = index + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

    def sum(self, left: int, right: int) -> int:
        """Return values[left] + ... + values[right], both ends included."""
        _check_range(left, right, self.n)
        return self._prefix(right + 1) - self._prefix(left)

    def total(self) -> int:
        """Return the sum of the whole list."""
        return self._prefix(self.n)

    def _prefix(self, end: int) -> int:
        """Return the sum of the first end values, with end from 0 to n."""
        result = 0
        i = end
        while i > 0:
            result += self.tree[i]
            i -= i & -i
        return result


class SegmentTree:
    """A segment tree over a power-of-two leaf array.

    The leaves are padded to the next power of two, so the tree is complete and
    fits one flat list with the root at index 1: node k has children 2k and
    2k + 1, and the n values live in leaves to leaves + n - 1.  The padded
    leaves hold 0.  A range query walks the tree recursively and stops at any
    node whose whole span is inside the range.  The height is reported in
    edges: eight leaves give height 3 and a single leaf gives height 0.
    """

    def __init__(self, values: Sequence[int]) -> None:
        self.build(values)

    def build(self, values: Sequence[int]) -> None:
        """Fill the leaves with values and sum every internal node bottom up."""
        if len(values) < 1:
            raise ValueError("a range-sum structure needs at least one value")
        self.n = len(values)
        leaves = 1
        while leaves < self.n:
            leaves *= 2
        self.leaves = leaves
        self.tree = [0] * (2 * leaves)
        for i, value in enumerate(values):
            self.tree[leaves + i] = value
        for node in range(leaves - 1, 0, -1):
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]

    def height(self) -> int:
        """Return the height in edges, 0 for a tree with one leaf."""
        return self.leaves.bit_length() - 1

    def add(self, index: int, delta: int) -> None:
        """Add delta to values[index], walking from its leaf to the root."""
        _check_index(index, self.n)
        node = self.leaves + index
        while node >= 1:
            self.tree[node] += delta
            node //= 2

    def sum(self, left: int, right: int) -> int:
        """Return values[left] + ... + values[right], both ends included."""
        _check_range(left, right, self.n)
        return self._query(1, 0, self.leaves - 1, left, right)

    def total(self) -> int:
        """Return the sum of the whole list, read from the root."""
        return self.tree[1]

    def _query(
        self,
        node: int,
        node_left: int,
        node_right: int,
        left: int,
        right: int,
    ) -> int:
        """Sum values[left..right] inside the span [node_left, node_right]."""
        if left <= node_left and node_right <= right:
            return self.tree[node]
        middle = (node_left + node_right) // 2
        result = 0
        if left <= middle:
            result += self._query(2 * node, node_left, middle, left, right)
        if right > middle:
            result += self._query(2 * node + 1, middle + 1, node_right, left, right)
        return result
