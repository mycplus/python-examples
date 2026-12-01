"""recursive_find.py: a recursive find on a deep chain raises RecursionError.

The iterative find in union_find.py follows the parent links with a loop.  A
recursive find is shorter and correct for shallow trees, but every parent link
becomes a frame on the Python call stack.  This program builds one 10,000-node
chain, then calls the recursive find from element 0.  Python's default
recursion limit is 1,000, so the interpreter raises RecursionError before the
root is reached.

Run:  python3 pitfalls/recursive_find.py
"""
from __future__ import annotations

import sys

CHAIN = 10_000


def find_recursive(parent: list[int], x: int) -> int:
    """Return the root of x, following one parent link per recursive call."""
    if parent[x] == x:
        return x
    return find_recursive(parent, parent[x])


def main() -> None:
    parent = list(range(CHAIN))
    for i in range(CHAIN - 1):
        parent[i] = i + 1
    print(f"recursive find on a {CHAIN}-node chain")
    print(f"recursion limit {sys.getrecursionlimit()}, chain depth {CHAIN - 1}")
    print(f"find(0) -> {find_recursive(parent, 0)}")


if __name__ == "__main__":
    main()
