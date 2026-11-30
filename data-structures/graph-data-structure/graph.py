"""A simple undirected graph with an adjacency matrix and adjacency lists.

Vertex ids are integers from 0 to V - 1.  The graph keeps both representations
at once: a V by V matrix of booleans for one-read membership, and one sorted
neighbour list per vertex for traversal.  A self-loop, a duplicate edge and a
vertex id outside the graph are documented input errors: they are ignored and
the call reports False, because a simple undirected graph has neither loops nor
parallel edges.

The demo script next to this file prints the article's output:

    python3 graph_demo.py

Costs, with V vertices, E edges and a source vertex:

    add_edge(u, v) -> bool             O(V) worst case for the sorted insert
    has_edge(u, v) -> bool             O(1) matrix lookup
    list_has_edge(u, v) -> bool        O(deg(u)) list search
    bfs(source) -> (order, distances)  O(V + E), FIFO queue, sorted neighbours
    dfs(source) -> order               O(V + E), explicit stack, sorted neighbours
    components() -> int                O(V + E)
    vertex_count() / edge_count()      O(1)
    matrix_ones() / list_entries()     O(V^2) and O(V + E)
    neighbors(vertex) -> tuple         O(deg(vertex)) copy

BFS marks a vertex visited when it is enqueued, enqueues neighbours in
ascending id order and records the parent distance plus one; a vertex the
source cannot reach reports -1.  DFS uses an explicit stack, pushes neighbours
in reverse ascending id order and checks visited when a vertex is popped, so
its preorder equals the recursive preorder with sorted neighbours.
"""
from __future__ import annotations

from bisect import insort
from collections import deque
from collections.abc import Sequence


class Graph:
    """A simple undirected graph with an adjacency matrix and adjacency lists.

    ``Graph(vertices)`` allocates both representations for vertex ids 0 to
    vertices - 1 before any edge exists.  The matrix and the adjacency lists
    are updated together by ``add_edge``, so they always agree.
    """

    def __init__(self, vertices: int) -> None:
        if vertices < 0:
            raise ValueError("a graph needs zero or more vertices")
        self._vertex_count = vertices
        self._edge_count = 0
        self._matrix: list[list[bool]] = [[False] * vertices for _ in range(vertices)]
        self._adjacency: list[list[int]] = [[] for _ in range(vertices)]

    def add_edge(self, u: int, v: int) -> bool:
        """Add the undirected edge once and report whether it was added.

        A self-loop, a duplicate edge and a vertex id outside the graph are
        ignored: the call reports False and changes nothing.
        """
        if not self._valid(u) or not self._valid(v):
            return False
        if u == v or self._matrix[u][v]:
            return False
        self._matrix[u][v] = True
        self._matrix[v][u] = True
        insort(self._adjacency[u], v)
        insort(self._adjacency[v], u)
        self._edge_count += 1
        return True

    def has_edge(self, u: int, v: int) -> bool:
        """Report whether the edge is stored, with one matrix cell lookup."""
        if not self._valid(u) or not self._valid(v):
            return False
        return self._matrix[u][v]

    def list_has_edge(self, u: int, v: int) -> bool:
        """Report whether the edge is stored, by searching the adjacency list."""
        if not self._valid(u) or not self._valid(v):
            return False
        return v in self._adjacency[u]

    def neighbors(self, vertex: int) -> tuple[int, ...]:
        """Return the neighbours of a vertex in ascending id order, as a copy."""
        if not self._valid(vertex):
            return ()
        return tuple(self._adjacency[vertex])

    def bfs(self, source: int) -> tuple[list[int], list[int]]:
        """Return the breadth-first visit order and the distances from source.

        Every reachable vertex is visited once, by non-decreasing distance and
        with neighbours in ascending id order.  The distance list holds -1 for
        every vertex the source cannot reach.  An out of range source returns
        an empty order with every distance -1.
        """
        distances = [-1] * self._vertex_count
        if not self._valid(source):
            return [], distances
        order: list[int] = []
        distances[source] = 0
        queue: deque[int] = deque([source])
        while queue:
            vertex = queue.popleft()
            order.append(vertex)
            next_distance = distances[vertex] + 1
            for neighbour in self._adjacency[vertex]:
                if distances[neighbour] < 0:
                    distances[neighbour] = next_distance
                    queue.append(neighbour)
        return order, distances

    def dfs(self, source: int) -> list[int]:
        """Return the iterative depth-first preorder from source."""
        return iterative_dfs(self._adjacency, source)

    def components(self) -> int:
        """Return the number of connected components."""
        visited = [False] * self._vertex_count
        count = 0
        for start in range(self._vertex_count):
            if visited[start]:
                continue
            count += 1
            visited[start] = True
            stack = [start]
            while stack:
                vertex = stack.pop()
                for neighbour in self._adjacency[vertex]:
                    if not visited[neighbour]:
                        visited[neighbour] = True
                        stack.append(neighbour)
        return count

    def vertex_count(self) -> int:
        """Return the number of vertices V."""
        return self._vertex_count

    def edge_count(self) -> int:
        """Return the number of undirected edges E."""
        return self._edge_count

    def matrix_ones(self) -> int:
        """Return the number of set cells in the adjacency matrix, 2E."""
        return sum(row.count(True) for row in self._matrix)

    def list_entries(self) -> int:
        """Return the total number of entries across all adjacency lists, 2E."""
        return sum(len(neighbours) for neighbours in self._adjacency)

    def _valid(self, vertex: int) -> bool:
        """Report whether a vertex id belongs to this graph."""
        return 0 <= vertex < self._vertex_count


def iterative_dfs(adjacency: Sequence[Sequence[int]], source: int) -> list[int]:
    """Return the iterative depth-first preorder over sorted adjacency lists.

    The stack starts with the source.  A popped vertex that is already visited
    is skipped, otherwise it is marked and appended, and its unvisited
    neighbours are pushed in reverse ascending id order so the smallest id is
    popped first.  The result equals the recursive preorder when every list is
    sorted, and no call recurses, which is what makes a path of a million
    vertices safe.  This is the engine behind ``Graph.dfs``; it is public so
    that the deep path test can walk adjacency lists alone, without allocating
    a V by V matrix.
    """
    if not 0 <= source < len(adjacency):
        return []
    visited = [False] * len(adjacency)
    order: list[int] = []
    stack = [source]
    while stack:
        vertex = stack.pop()
        if visited[vertex]:
            continue
        visited[vertex] = True
        order.append(vertex)
        for neighbour in reversed(adjacency[vertex]):
            if not visited[neighbour]:
                stack.append(neighbour)
    return order
