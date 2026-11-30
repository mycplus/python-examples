"""The graph demo: both representations, BFS, DFS and components on one graph.

Run:  python3 graph_demo.py
"""
from __future__ import annotations

from collections.abc import Iterable

from graph import Graph

VERTICES = 7
EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (1, 4),
    (2, 5),
    (3, 6),
    (4, 6),
    (5, 6),
    (2, 4),
)
PRESENT_EDGE = (1, 3)
ABSENT_EDGE = (0, 3)
SOURCE = 0


def join(vertex_ids: Iterable[int]) -> str:
    """Format a sequence of vertex ids as space-separated numbers."""
    return " ".join(str(vertex) for vertex in vertex_ids)


def flag(value: bool) -> str:
    """Format a bool the way the contract spells it."""
    return "true" if value else "false"


def report_edge(graph: Graph, u: int, v: int) -> str:
    """Format the matrix and list answers for one edge."""
    return (
        f"edge {u}-{v}: matrix {flag(graph.has_edge(u, v))}, "
        f"list {flag(graph.list_has_edge(u, v))}"
    )


def main() -> None:
    graph = Graph(VERTICES)
    for u, v in EDGES:
        graph.add_edge(u, v)
    vertices = graph.vertex_count()
    print(f"undirected graph: {vertices} vertices, {graph.edge_count()} edges")
    print(f"adjacency matrix: {vertices} x {vertices}, {graph.matrix_ones()} ones")
    print(f"adjacency list: {vertices} lists, {graph.list_entries()} entries")
    print(report_edge(graph, *PRESENT_EDGE))
    print(report_edge(graph, *ABSENT_EDGE))
    order, distances = graph.bfs(SOURCE)
    print(f"BFS from {SOURCE}: {join(order)}")
    print(f"BFS distances from {SOURCE}: {join(distances)}")
    print(f"DFS from {SOURCE}: {join(graph.dfs(SOURCE))}")
    print(f"components: {graph.components()}")


if __name__ == "__main__":
    main()
