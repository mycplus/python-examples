# Union-Find in Python

[![union-find](https://github.com/mycplus/python-examples/actions/workflows/union-find.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/union-find.yml)

Companion code for [Union-Find (Disjoint Set) in C, C++ and Python: Path Compression and Union by Rank](https://www.mycplus.com/computer-science/data-structures/union-find/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `union_find.py` | `UnionFind` over the elements 0 to n - 1: iterative `find` with full path compression, `union_sets` by rank, `connected`, `component_count`, and the `rank_of` and `tree_size` diagnostics |
| `union_find_demo.py` | Builds the article's six-element forest, including one repeated union and both connected queries, and prints the ten-line `ordered` output |
| `depth_experiment.py` | The four-policy depth experiment over 10,000 elements joined in a chain: neither optimisation, compression only, rank only, and both |
| `pitfalls/recursive_find.py` | A recursive find on a 10,000-node chain, which raises `RecursionError` at Python's default limit |
| `tests/test_union_find.py` | `unittest` tests against a set model over 100,000 random unions, the rank and compression rules, an 8,192-element balanced forest, out-of-range calls, the demo output and the depth table |
| `tests/expected/` | The exact output of the demo |

The forest is one list of parent indexes over the elements 0 to n - 1. A root is an element whose parent is itself, and `find` walks parent links until it reaches the root, then points every element on that path straight at the root. That is full path compression, so the next find of an element is one hop. `find` is iterative rather than recursive because a chain can be 10,000 links long before the first compression, and recursion at that depth raises `RecursionError`.

`union_sets` merges two sets only when they are different. The root with the smaller rank is attached under the root with the larger rank, and the rank of a root is an upper bound on the height of its tree. Equal ranks attach the second root under the first and increment the first rank, which is the convention the demo and the depth table depend on. The size list holds the number of elements in each root's tree, and `component_count` is a maintained count, so it is right after every call: a union of two elements that are already connected reports False and never decrements the count.

With union by rank and path compression, a sequence of m operations on n elements costs O(m alpha(n)) time, where alpha is the inverse Ackermann function and is at most 4 for any n that fits in memory. Only the parent, rank and size lists are stored, so the memory is O(n). Neither optimisation is enough on its own for the worst case: the depth experiment joins 10,000 elements in a chain, which without either leaves a 9,999-link chain and 49,995,000 parent links over the 10,000 finds, while path compression alone cuts that to 19,997 links and union by rank alone leaves a star of depth 1 for this particular input.

Validation is explicit. The constructor raises `ValueError` when n is less than 1. An index outside the forest is a documented input error, reported cleanly and without changing anything: `find`, `rank_of` and `tree_size` return -1, and `union_sets` and `connected` return False. Python would silently read a negative index from the end of a list, so the methods check the range instead of trusting the lookup.

Requires Python 3.10 or later. No third-party packages are needed to run the code; CI installs pinned versions of `ruff` (0.16.9) and `mypy` (2.3.1) for checking.

## Run and test

```sh
python3 union_find_demo.py
python3 depth_experiment.py
python3 pitfalls/recursive_find.py
python3 -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.10 to 3.14 on Linux.
- `ruff check` and `mypy --strict` report nothing.
- A new forest is n singleton sets: parent[i] is i, rank is 0, size is 1 and the component count is n.
- The rank rule attaches a lower rank under a higher rank, and equal ranks attach the second root under the first and raise the first rank by one.
- A union of elements that are already connected reports False and leaves the component count, the rank and the tree size unchanged.
- `find` on a direct chain points every element on the path at the root, and an 8,192-element balanced forest of depth 13 and rank 13 flattens to depth 1 after every element is found once.
- `tree_size` counts the set of every element, and `rank_of` reports the rank of the root that `find` reaches.
- The forest agrees with a set model over 100,000 random unions, including repeated and out-of-range pairs, with the component count checked after every call and the root, size and rank invariants checked every 1,000 calls.
- Every out-of-range call reports the documented result and leaves the forest unchanged, and a negative index is not read from the end of a list.
- The demo prints exactly the output shown in the article.
- The depth experiment prints the four deterministic rows shown in the article and measured on the same input as the C and C++ versions.
- The recursive find on a 10,000-node chain raises `RecursionError`.

The depth table is deterministic and every line of it is checked, so every line this example outputs is checked.
