"""A disjoint-set forest (union-find) with path compression and union by rank.

The forest is a list of parent indexes over the elements 0 to n - 1.  Every
element starts as a singleton set whose parent is itself, so a root is the one
element of a set that points at itself, and an element's set is the root
reached by following parent links.  ``find`` follows those links and then
points every element on the path straight at the root: full path compression,
so the next find of an element is one step.

``union_sets`` merges the sets of two elements only when they are different.
The root with the smaller rank is attached under the root with the larger rank,
and the size list holds the number of elements in each root's tree.  When the
two roots have equal rank, the second root is attached under the first and the
first root's rank is incremented by one.  That direction is part of the
contract: the demo and the depth experiment both depend on it.

The demo script next to this file prints the article's output:

    python3 union_find_demo.py

Costs, with n elements.  ``amortised`` means the bound holds on average over
any sequence of operations under union by rank and path compression, even
though one find can walk a long path:

    find(x) -> int                     O(alpha(n)) amortised, alpha is the inverse Ackermann function
    union_sets(a, b) -> bool           O(alpha(n)) amortised, two finds plus two writes
    connected(a, b) -> bool            O(alpha(n)) amortised, two finds
    component_count() -> int           O(1), a maintained count
    rank_of(x) / tree_size(x) -> int   O(alpha(n)) amortised, one find plus one read

Validation: n must be at least 1, otherwise the constructor raises ValueError.
An index outside 0 to n - 1 is a documented input error: ``find``, ``rank_of``
and ``tree_size`` return -1, ``union_sets`` and ``connected`` return False, and
nothing changes.  Python indexes from the end for a negative index, so the
methods check the range instead of trusting the list lookup.
"""
from __future__ import annotations


class UnionFind:
    """A disjoint-set forest over the elements 0 to n - 1.

    ``UnionFind(n)`` makes n singleton sets, with parent[i] = i, rank 0 and
    size 1, and ``component_count()`` starts at n.  The parent, rank and size
    lists are public because the tests read them, but every operation that
    changes the forest goes through ``find`` and ``union_sets``.
    """

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError("a union-find needs at least one element")
        self.parent: list[int] = list(range(n))
        self.rank: list[int] = [0] * n
        self.size: list[int] = [1] * n
        self._component_count = n

    def find(self, x: int) -> int:
        """Return the root of x, and point every element on the path at it.

        An out of range x returns -1 and changes nothing.  The walk is
        iterative: a parent chain can be 10,000 links long before the first
        compression, and recursion would exhaust the interpreter's stack.
        """
        if not self._valid(x):
            return -1
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            parent = self.parent[x]
            self.parent[x] = root
            x = parent
        return root

    def union_sets(self, a: int, b: int) -> bool:
        """Merge the sets of a and b, reporting whether a merge happened.

        The smaller rank is attached under the larger rank; equal ranks attach
        the root of b under the root of a and increment the rank of a's root.
        Already connected elements, and an index outside the forest, report
        False and change nothing, so the component count never goes below the
        real number of sets.
        """
        if not self._valid(a) or not self._valid(b):
            return False
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return False
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        self.size[root_a] += self.size[root_b]
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1
        self._component_count -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        """Report whether a and b are in the same set.

        An index outside the forest reports False.
        """
        if not self._valid(a) or not self._valid(b):
            return False
        return self.find(a) == self.find(b)

    def component_count(self) -> int:
        """Return the number of disjoint sets, a maintained count."""
        return self._component_count

    def rank_of(self, x: int) -> int:
        """Return the rank of the root of x, or -1 for an out of range x."""
        root = self.find(x)
        if root < 0:
            return -1
        return self.rank[root]

    def tree_size(self, x: int) -> int:
        """Return the number of elements in the set of x, or -1 if x is out of range."""
        root = self.find(x)
        if root < 0:
            return -1
        return self.size[root]

    def _valid(self, x: int) -> bool:
        """Report whether x is an element index."""
        return 0 <= x < len(self.parent)
