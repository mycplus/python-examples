"""Tests for the simple undirected graph in graph.py.

Run from the example directory, which puts graph.py and graph_demo.py on
sys.path:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import pathlib
import random
import unittest
from bisect import insort
from collections.abc import Callable, Iterable, Sequence
from contextlib import redirect_stdout

import graph_demo
from graph import Graph, iterative_dfs

HERE = pathlib.Path(__file__).resolve().parent

SEED = 20261201
OPERATIONS = 100_000
RANDOM_GRAPHS = 500
RANDOM_VERTICES = 20
DIFFERENTIAL_VERTICES = 500
BIG_PATH_VERTICES = 1_000_000

DEMO_VERTICES = 7
DEMO_EDGES = (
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


def run_main(main: Callable[[], None]) -> str:
    """Capture everything a demo's main() prints."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main()
    return buffer.getvalue()


def reference_bfs(
    adjacency: Sequence[Sequence[int]], source: int
) -> tuple[list[int], list[int]]:
    """Reference BFS: one frontier list per level, no queue.

    The frontier form produces the same order as a FIFO queue: a level is
    discovered in parent order and adjacency order, and the next frontier is
    appended in exactly that order.
    """
    count = len(adjacency)
    distances = [-1] * count
    distances[source] = 0
    order: list[int] = []
    frontier = [source]
    while frontier:
        next_frontier: list[int] = []
        for vertex in frontier:
            order.append(vertex)
            for neighbour in adjacency[vertex]:
                if distances[neighbour] < 0:
                    distances[neighbour] = distances[vertex] + 1
                    next_frontier.append(neighbour)
        frontier = next_frontier
    return order, distances


def reference_recursive_dfs(adjacency: Sequence[Sequence[int]], source: int) -> list[int]:
    """Reference recursive preorder DFS with neighbours in ascending order."""
    visited = [False] * len(adjacency)
    order: list[int] = []

    def visit(vertex: int) -> None:
        visited[vertex] = True
        order.append(vertex)
        for neighbour in adjacency[vertex]:
            if not visited[neighbour]:
                visit(neighbour)

    visit(source)
    return order


def build_path_adjacency(vertices: int) -> list[list[int]]:
    """Build the adjacency lists of the path 0-1-2-...-(vertices - 1)."""
    adjacency: list[list[int]] = [[] for _ in range(vertices)]
    for vertex in range(vertices - 1):
        adjacency[vertex].append(vertex + 1)
        adjacency[vertex + 1].append(vertex)
    return adjacency


class SortedAdjacencyModel:
    """An edge set plus sorted adjacency lists, mirroring one Graph.

    The model shares no code with graph.py: it stores one canonical pair per
    edge, ignores the documented input errors and searches its lists directly.
    """

    def __init__(self, vertices: int) -> None:
        self.vertices = vertices
        self.edges: set[tuple[int, int]] = set()
        self.adjacency: list[list[int]] = [[] for _ in range(vertices)]

    def add_edge(self, u: int, v: int) -> bool:
        """Add the edge once unless it is a loop, a duplicate or out of range."""
        if not self._valid(u) or not self._valid(v) or u == v:
            return False
        key = (u, v) if u < v else (v, u)
        if key in self.edges:
            return False
        self.edges.add(key)
        insort(self.adjacency[u], v)
        insort(self.adjacency[v], u)
        return True

    def has_edge(self, u: int, v: int) -> bool:
        """Search the adjacency list, reporting False for an invalid id."""
        if not self._valid(u) or not self._valid(v):
            return False
        return v in self.adjacency[u]

    def _valid(self, vertex: int) -> bool:
        """Report whether a vertex id belongs to this model."""
        return 0 <= vertex < self.vertices


class UnionFind:
    """A union-find with path compression and union by rank."""

    def __init__(self, vertices: int) -> None:
        self.parent = list(range(vertices))
        self.rank = [0] * vertices
        self.count = vertices

    def find(self, vertex: int) -> int:
        """Return the representative of the vertex's set."""
        root = vertex
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[vertex] != root:
            self.parent[vertex], vertex = root, self.parent[vertex]
        return root

    def union(self, first: int, second: int) -> None:
        """Merge the two sets, decreasing the component count when they differ."""
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first == root_second:
            return
        if self.rank[root_first] < self.rank[root_second]:
            root_first, root_second = root_second, root_first
        self.parent[root_second] = root_first
        if self.rank[root_first] == self.rank[root_second]:
            self.rank[root_first] += 1
        self.count -= 1


def union_find_components(vertices: int, edges: Iterable[tuple[int, int]]) -> int:
    """Count the connected components of an edge set with a union-find."""
    union_find = UnionFind(vertices)
    for u, v in edges:
        union_find.union(u, v)
    return union_find.count


def build_random_graph(
    test: unittest.TestCase, rng: random.Random, vertices: int, attempts: int
) -> tuple[Graph, SortedAdjacencyModel]:
    """Build a Graph and its model from the same random edge attempts."""
    graph = Graph(vertices)
    model = SortedAdjacencyModel(vertices)
    for _ in range(attempts):
        u = rng.randrange(vertices)
        v = rng.randrange(vertices)
        test.assertEqual(graph.add_edge(u, v), model.add_edge(u, v))
    return graph, model


def compare_counts(
    test: unittest.TestCase, graph: Graph, model: SortedAdjacencyModel
) -> None:
    """Check the counts and every adjacency list against the model."""
    test.assertEqual(graph.vertex_count(), model.vertices)
    test.assertEqual(graph.edge_count(), len(model.edges))
    test.assertEqual(graph.matrix_ones(), 2 * len(model.edges))
    test.assertEqual(graph.list_entries(), 2 * len(model.edges))
    for vertex in range(model.vertices):
        test.assertEqual(graph.neighbors(vertex), tuple(model.adjacency[vertex]))


class DemoGraphTest(unittest.TestCase):
    """The contract's 7-vertex graph, checked operation by operation."""

    def build(self) -> Graph:
        """Build the demo graph and check that every edge was added once."""
        graph = Graph(DEMO_VERTICES)
        for u, v in DEMO_EDGES:
            self.assertTrue(graph.add_edge(u, v))
        return graph

    def test_counts_and_membership(self) -> None:
        graph = self.build()
        self.assertEqual(graph.vertex_count(), 7)
        self.assertEqual(graph.edge_count(), 9)
        self.assertEqual(graph.matrix_ones(), 18)
        self.assertEqual(graph.list_entries(), 18)
        self.assertTrue(graph.has_edge(1, 3))
        self.assertTrue(graph.has_edge(3, 1))
        self.assertTrue(graph.list_has_edge(1, 3))
        self.assertTrue(graph.list_has_edge(3, 1))
        self.assertFalse(graph.has_edge(0, 3))
        self.assertFalse(graph.list_has_edge(0, 3))
        self.assertTrue(graph.has_edge(2, 4))
        self.assertEqual(graph.neighbors(0), (1, 2))
        self.assertEqual(graph.neighbors(2), (0, 4, 5))
        self.assertEqual(graph.neighbors(6), (3, 4, 5))

    def test_breadth_first_order_and_distances(self) -> None:
        graph = self.build()
        order, distances = graph.bfs(0)
        self.assertEqual(order, [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(distances, [0, 1, 1, 2, 2, 2, 3])

    def test_depth_first_preorder_matches_the_contract(self) -> None:
        graph = self.build()
        self.assertEqual(graph.dfs(0), [0, 1, 3, 6, 4, 2, 5])

    def test_components_and_counts_after_build(self) -> None:
        graph = self.build()
        self.assertEqual(graph.components(), 1)
        self.assertEqual(graph.matrix_ones(), graph.list_entries())
        self.assertEqual(graph.matrix_ones(), 2 * graph.edge_count())


class InputErrorTest(unittest.TestCase):
    """The documented input errors leave the graph unchanged."""

    def test_self_loop_and_duplicates_are_ignored(self) -> None:
        graph = Graph(4)
        self.assertFalse(graph.add_edge(1, 1))
        self.assertEqual(graph.edge_count(), 0)
        self.assertTrue(graph.add_edge(1, 2))
        self.assertFalse(graph.add_edge(1, 2))
        self.assertFalse(graph.add_edge(2, 1))
        self.assertEqual(graph.edge_count(), 1)
        self.assertEqual(graph.matrix_ones(), 2)
        self.assertEqual(graph.list_entries(), 2)
        self.assertEqual(graph.neighbors(1), (2,))

    def test_vertex_ids_outside_the_graph_are_ignored(self) -> None:
        graph = Graph(3)
        self.assertFalse(graph.add_edge(-1, 0))
        self.assertFalse(graph.add_edge(0, 3))
        self.assertFalse(graph.has_edge(-1, 0))
        self.assertFalse(graph.has_edge(0, 3))
        self.assertFalse(graph.list_has_edge(-1, 0))
        self.assertFalse(graph.list_has_edge(0, 3))
        self.assertEqual(graph.bfs(-1), ([], [-1, -1, -1]))
        self.assertEqual(graph.bfs(3), ([], [-1, -1, -1]))
        self.assertEqual(graph.dfs(-1), [])
        self.assertEqual(graph.dfs(3), [])
        self.assertEqual(graph.neighbors(-1), ())
        self.assertEqual(graph.neighbors(3), ())
        self.assertEqual(graph.components(), 3)

    def test_negative_vertex_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Graph(-1)


class EmptyAndIsolatedTest(unittest.TestCase):
    """The empty graph, one vertex and isolated vertices."""

    def test_empty_graph(self) -> None:
        graph = Graph(0)
        self.assertEqual(graph.vertex_count(), 0)
        self.assertEqual(graph.edge_count(), 0)
        self.assertEqual(graph.matrix_ones(), 0)
        self.assertEqual(graph.list_entries(), 0)
        self.assertEqual(graph.components(), 0)
        self.assertEqual(graph.bfs(0), ([], []))
        self.assertEqual(graph.dfs(0), [])
        self.assertEqual(iterative_dfs([], 0), [])

    def test_one_vertex_and_isolated_vertices(self) -> None:
        single = Graph(1)
        self.assertEqual(single.components(), 1)
        self.assertEqual(single.bfs(0), ([0], [0]))
        self.assertEqual(single.dfs(0), [0])

        graph = Graph(5)
        graph.add_edge(0, 1)
        graph.add_edge(1, 2)
        self.assertEqual(graph.components(), 3)
        order, distances = graph.bfs(0)
        self.assertEqual(order, [0, 1, 2])
        self.assertEqual(distances, [0, 1, 2, -1, -1])
        self.assertEqual(graph.dfs(2), [2, 1, 0])


class DifferentialTest(unittest.TestCase):
    """100,000 random operations against the sorted-adjacency model."""

    def test_random_add_query_operations(self) -> None:
        rng = random.Random(SEED)
        vertices = DIFFERENTIAL_VERTICES
        graph = Graph(vertices)
        model = SortedAdjacencyModel(vertices)
        low = -1
        high = vertices + 1
        for step in range(OPERATIONS):
            roll = rng.randrange(10)
            if roll < 5:
                u = rng.randrange(low, high)
                v = rng.randrange(low, high)
                self.assertEqual(graph.add_edge(u, v), model.add_edge(u, v))
            elif roll < 7:
                u = rng.randrange(low, high)
                v = rng.randrange(low, high)
                self.assertEqual(graph.has_edge(u, v), model.has_edge(u, v))
            elif roll < 9:
                u = rng.randrange(low, high)
                v = rng.randrange(low, high)
                self.assertEqual(graph.list_has_edge(u, v), model.has_edge(u, v))
            else:
                vertex = rng.randrange(vertices)
                self.assertEqual(graph.neighbors(vertex), tuple(model.adjacency[vertex]))
            self.assertEqual(graph.edge_count(), len(model.edges))
            if step % 10_000 == 0:
                compare_counts(self, graph, model)
                source = rng.randrange(vertices)
                self.assertEqual(graph.bfs(source), reference_bfs(model.adjacency, source))
                self.assertEqual(
                    graph.dfs(source), reference_recursive_dfs(model.adjacency, source)
                )
        compare_counts(self, graph, model)
        self.assertEqual(
            graph.components(), union_find_components(vertices, model.edges)
        )
        for source in (0, vertices // 2, vertices - 1):
            self.assertEqual(graph.bfs(source), reference_bfs(model.adjacency, source))
            self.assertEqual(
                graph.dfs(source), reference_recursive_dfs(model.adjacency, source)
            )


class TraversalReferenceTest(unittest.TestCase):
    """BFS and DFS against independent reference implementations."""

    def test_matrix_and_list_lookups_agree(self) -> None:
        rng = random.Random(SEED + 1)
        graph, model = build_random_graph(self, rng, 40, 200)
        for u in range(40):
            for v in range(40):
                expected = model.has_edge(u, v)
                self.assertEqual(graph.has_edge(u, v), expected)
                self.assertEqual(graph.list_has_edge(u, v), expected)
                self.assertEqual(v in graph.neighbors(u), expected)

    def test_breadth_first_matches_reference_on_random_graphs(self) -> None:
        rng = random.Random(SEED + 2)
        for _ in range(RANDOM_GRAPHS):
            vertices = rng.randrange(1, RANDOM_VERTICES + 1)
            attempts = rng.randrange(0, 3 * vertices + 1)
            graph, model = build_random_graph(self, rng, vertices, attempts)
            for source in range(vertices):
                order, distances = graph.bfs(source)
                expected_order, expected_distances = reference_bfs(
                    model.adjacency, source
                )
                self.assertEqual(order, expected_order)
                self.assertEqual(distances, expected_distances)

    def test_depth_first_matches_recursive_preorder_on_random_graphs(self) -> None:
        rng = random.Random(SEED + 3)
        for _ in range(RANDOM_GRAPHS):
            vertices = rng.randrange(1, RANDOM_VERTICES + 1)
            attempts = rng.randrange(0, 3 * vertices + 1)
            graph, model = build_random_graph(self, rng, vertices, attempts)
            for source in range(vertices):
                self.assertEqual(
                    graph.dfs(source),
                    reference_recursive_dfs(model.adjacency, source),
                )

    def test_depth_first_matches_the_iterative_engine(self) -> None:
        rng = random.Random(SEED + 4)
        graph, model = build_random_graph(self, rng, 30, 60)
        for source in range(30):
            self.assertEqual(graph.dfs(source), iterative_dfs(model.adjacency, source))


class ComponentTest(unittest.TestCase):
    """Connected components against the union-find model."""

    def test_components_match_union_find_on_random_graphs(self) -> None:
        rng = random.Random(SEED + 5)
        for _ in range(RANDOM_GRAPHS):
            vertices = rng.randrange(1, 120)
            attempts = rng.randrange(0, 3 * vertices)
            graph, model = build_random_graph(self, rng, vertices, attempts)
            self.assertEqual(
                graph.components(), union_find_components(vertices, model.edges)
            )

    def test_known_graphs(self) -> None:
        empty = Graph(0)
        self.assertEqual(empty.components(), 0)

        isolated = Graph(6)
        self.assertEqual(isolated.components(), 6)

        parted = Graph(6)
        for u, v in ((0, 1), (1, 2), (3, 4)):
            parted.add_edge(u, v)
        self.assertEqual(parted.components(), 3)
        self.assertEqual(parted.bfs(0)[0], [0, 1, 2])
        self.assertEqual(parted.bfs(5), ([5], [-1, -1, -1, -1, -1, 0]))

        complete = Graph(6)
        for u in range(6):
            for v in range(u + 1, 6):
                self.assertTrue(complete.add_edge(u, v))
        self.assertEqual(complete.edge_count(), 15)
        self.assertEqual(complete.matrix_ones(), 30)
        self.assertEqual(complete.components(), 1)


class BigPathTest(unittest.TestCase):
    """The iterative DFS must survive a path deeper than any recursion limit."""

    def test_iterative_dfs_visits_a_million_vertex_path(self) -> None:
        adjacency = build_path_adjacency(BIG_PATH_VERTICES)
        order = iterative_dfs(adjacency, 0)
        self.assertEqual(len(order), BIG_PATH_VERTICES)
        self.assertEqual(order, list(range(BIG_PATH_VERTICES)))


class DemoOutputTest(unittest.TestCase):
    """The demo output, compared byte for byte with tests/expected/ordered.txt."""

    def test_expected_file_is_ascii_lf_and_final_newline(self) -> None:
        data = (HERE / "expected" / "ordered.txt").read_bytes()
        self.assertTrue(data.isascii())
        self.assertNotIn(b"\r", data)
        self.assertTrue(data.endswith(b"\n"))
        self.assertFalse(data.endswith(b"\n\n"))
        self.assertNotIn(b"\n\n", data)
        text = data.decode("ascii")
        for line in text.split("\n")[:-1]:
            self.assertEqual(line, line.rstrip())

    def test_demo_prints_expected_output(self) -> None:
        expected = (HERE / "expected" / "ordered.txt").read_text(encoding="ascii")
        self.assertEqual(run_main(graph_demo.main), expected)


if __name__ == "__main__":
    unittest.main()
