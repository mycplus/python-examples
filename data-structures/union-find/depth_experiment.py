"""The depth experiment: find cost under four union-find policies.

Every policy starts from a new forest of 10,000 singleton elements and builds
the same chain of unions, union(i, i + 1) for i from 0 to 9,998.  Then it finds
every element once and counts the parent links each find follows.

The four policies are:

    neither            union attaches the first root under the second and find
                       does not compress, so the final forest is one chain of
                       10,000 nodes
    compression only   the same union, but find compresses the path it walks
    rank only          union by rank, find does not compress
    both               union by rank and find compresses

The no-rank union attaches the first argument's root under the second
argument's root, which is what makes the chain grow: parent[i] becomes i + 1.
The rank union attaches the smaller rank under the larger rank, and on equal
ranks the second root goes under the first and the first rank is incremented,
the same convention as the UnionFind class in union_find.py.

The chain unions merge the growing tree with a single element, so union by rank
keeps attaching the singleton to the root and leaves a star: rank only and both
end with a maximum depth of 1, not the logarithmic height a sequence of
equal-sized merges would give.  The numbers printed here are the measured
result on this machine, and they are deterministic.

Run:  python3 depth_experiment.py
"""
from __future__ import annotations

ELEMENTS = 10_000

POLICIES = ("neither", "compression only", "rank only", "both")


def walk(parent: list[int], x: int) -> tuple[int, int]:
    """Return the root of x and the number of parent links followed to it."""
    root = x
    hops = 0
    while parent[root] != root:
        root = parent[root]
        hops += 1
    return root, hops


def compress_path(parent: list[int], x: int, root: int) -> None:
    """Point every element on the path from x to root at root."""
    while parent[x] != root:
        parent[x], x = root, parent[x]


def find(parent: list[int], x: int, compress: bool) -> int:
    """Return the root of x, compressing the walked path when asked."""
    root, _ = walk(parent, x)
    if compress:
        compress_path(parent, x, root)
    return root


def union_plain(parent: list[int], a: int, b: int, compress: bool) -> None:
    """Attach the root of a under the root of b, with no balancing."""
    root_a = find(parent, a, compress)
    root_b = find(parent, b, compress)
    if root_a != root_b:
        parent[root_a] = root_b


def union_by_rank(
    parent: list[int], rank: list[int], a: int, b: int, compress: bool
) -> None:
    """Attach the smaller rank under the larger rank, equal ranks second under first."""
    root_a = find(parent, a, compress)
    root_b = find(parent, b, compress)
    if root_a == root_b:
        return
    if rank[root_a] < rank[root_b]:
        root_a, root_b = root_b, root_a
    parent[root_b] = root_a
    if rank[root_a] == rank[root_b]:
        rank[root_a] += 1


def measure(parent: list[int], compress: bool) -> tuple[int, int]:
    """Find every element, returning the summed hops and the largest depth."""
    total_hops = 0
    max_depth = 0
    for element in range(len(parent)):
        root, hops = walk(parent, element)
        if compress:
            compress_path(parent, element, root)
        total_hops += hops
        max_depth = max(max_depth, hops)
    return total_hops, max_depth


def run_policy(policy: str) -> tuple[int, int, float]:
    """Build the chain with one policy and return total hops, max and average depth."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    parent = list(range(ELEMENTS))
    rank = [0] * ELEMENTS
    compress = policy in ("compression only", "both")
    by_rank = policy in ("rank only", "both")
    for i in range(ELEMENTS - 1):
        if by_rank:
            union_by_rank(parent, rank, i, i + 1, compress)
        else:
            union_plain(parent, i, i + 1, compress)
    total_hops, max_depth = measure(parent, compress)
    return total_hops, max_depth, total_hops / ELEMENTS


def format_row(policy: str, total_hops: int, max_depth: int, avg_depth: float) -> str:
    """Format one table row with the article's column widths."""
    return f"{policy:<18}{total_hops:>10}  {max_depth:>9}  {avg_depth:>9.2f}"


def main() -> None:
    print("10,000 elements, chain unions i with i+1")
    print("policy            total_hops  max_depth  avg_depth")
    for policy in POLICIES:
        total_hops, max_depth, avg_depth = run_policy(policy)
        print(format_row(policy, total_hops, max_depth, avg_depth))


if __name__ == "__main__":
    main()
