# Graph in Python

[![graph-data-structure](https://github.com/mycplus/python-examples/actions/workflows/graph-data-structure.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/graph-data-structure.yml)

Companion code for [Graph Data Structure: Adjacency Matrix and Adjacency List, BFS and DFS in C, C++, Java, Python and C#](https://www.mycplus.com/computer-science/data-structures/graph-data-structure/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `graph.py` | `Graph`, a simple undirected graph over vertex ids `0` to `V - 1` with a `V` by `V` adjacency matrix and sorted adjacency lists, containing `add_edge`, `has_edge`, `list_has_edge`, `bfs`, `dfs`, `components` and the counts, plus the `iterative_dfs` engine |
| `graph_demo.py` | Builds the article's 7-vertex graph, compares the matrix and list lookups and prints BFS, distances, DFS and the component count: the `ordered` output |
| `tests/test_graph.py` | `unittest` tests against a sorted adjacency model over 100,000 random operations, reference BFS and recursive DFS, union-find components, a 1,000,000-vertex path and the demo output check |
| `tests/expected/` | The exact output of the demo |

The graph keeps both representations from the start. The adjacency matrix is a list of `V` lists of `V` booleans, so `has_edge` is one cell read. The adjacency lists are `V` lists of neighbour ids kept in ascending order, so a traversal reads only the neighbours a vertex has. `add_edge` updates both, ignores a self-loop, a duplicate edge and a vertex id outside the graph, and reports whether the edge was stored. `matrix_ones()` and `list_entries()` both return `2E` for a simple undirected graph, and they exist so the two representations can be compared directly.

`bfs` returns the visit order and a distance list: the queue starts with the source, a vertex is marked visited when it is enqueued, and neighbours are enqueued in ascending id order, so each distance is the fewest unweighted edges from the source and every unreachable vertex reports -1. `dfs` uses an explicit stack, pushes neighbours in reverse ascending id order and checks visited when it pops; the order is the recursive preorder with sorted neighbours, and no Python call stack is involved. `components` runs the same list walk from every unvisited vertex.

The two representations answer different questions. A matrix cell read is constant time, but the matrix costs `V` squared booleans, and scanning a row to find a vertex's neighbours costs `V` even when the graph is sparse. The lists cost `V + 2E` entries and answer `list_has_edge` in the degree of the endpoint, which is why BFS and DFS read the lists. The demo prints both counts and both membership answers side by side, so the 18 matrix ones and the 18 list entries come from the same 9 edges.

The traversal engine is a module function over adjacency lists, `iterative_dfs`, and `Graph.dfs` delegates to it. The matrix sets a practical vertex cap: at 50,000 vertices a `V` by `V` matrix would hold 2.5 billion cells, and at 1,000,000 vertices it cannot be allocated at all. The adjacency list is the representation for large graphs: the large-graph test builds a path adjacency list directly and calls `iterative_dfs`, and no Python recursion limit stops the walk at about 1,000 frames. This is the representation trade-off the article measures, not a shortcut.

Requires Python 3.10 or later. No third-party packages are needed to run the code; CI installs pinned versions of `ruff` (0.16.9) and `mypy` (2.3.1) for checking.

## Run and test

```sh
python3 graph_demo.py
python3 -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.10 to 3.14, on Linux and Windows.
- `ruff check` and `mypy --strict` report nothing.
- The graph agrees with a sorted adjacency model over 100,000 random add, membership, neighbour and count operations, where the generated vertex pairs also include self-loops, duplicates, reversed duplicates and ids outside the graph.
- The matrix lookup, the list search and the adjacency lists agree on every ordered pair of a random graph.
- BFS order and distances match a level-by-level reference on 500 random graphs, from every source.
- DFS preorder matches the recursive reference on 500 random graphs, from every source, and the demo graph prints the order in the article.
- Components match a union-find model on random graphs, including disconnected graphs, isolated vertices, the empty graph and one vertex.
- A 1,000,000-vertex path is visited by the iterative DFS without recursion.
- Self-loops, duplicate edges, reversed duplicates and out of range vertex ids are ignored and leave the counts unchanged.
- The demo prints exactly the output shown in the article.

No timing or memory figure is printed, so every line this example outputs is checked.
