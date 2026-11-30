# Binary Search Tree in Python

[![binary-search-tree](https://github.com/mycplus/python-examples/actions/workflows/binary-search-tree.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/binary-search-tree.yml)

Companion code for [Binary Search Tree in C, C++, Java, Python and C#: Ordered Operations and the Three Delete Cases](https://www.mycplus.com/computer-science/data-structures/binary-search-tree/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `bst.py` | `BinarySearchTree`, generic over comparable keys: insert, erase, contains, min, max, successor, predecessor, floor, ceiling, rank, select, height, size and in-order |
| `bst_demo.py` | Builds the article's eight-key tree, exercises the ordered operations, deletes the leaf, one-child and two-child cases, and prints the article's `ordered` output |
| `tests/test_bst.py` | `unittest` tests against a sorted `list` and `bisect` model, plus the demo output check |
| `tests/expected/` | The exact output of the demo |

A unique-key tree ordered by the natural `<` comparison of its keys. Every node stores the number of keys in its subtree, so `rank` and `select` count or skip whole subtrees instead of walking the tree. A duplicate insert changes nothing. Height is counted in edges: an empty tree is -1 and a single node is 0. Absence is reported with `None`, so `None` cannot be used as a key. `in_order()` returns a new list.

`select` is rank-indexed, not 1-based. `rank(key)` is the number of stored keys strictly less than `key`, and `select(k)` returns the key with exactly `k` stored keys smaller than it, so `select(0)` is the minimum, `select(size() - 1)` is the maximum, and `rank(select(k))` is `k` for every valid `k`. A `k` outside 0 to `size() - 1` reports absence. `successor` and `predecessor` answer for keys that are not stored as well: the smallest stored key greater than the argument and the largest stored key smaller than it, like `upper_bound` and `lower_bound`, so they agree with `floor` and `ceiling` on absent keys.

The demo prints the word delete for the three removal cases; the method is `erase`. The two-child case replaces the erased key with its in-order successor.

Requires Python 3.10 or later. No third-party packages are needed to run the code; CI installs pinned versions of `ruff` (0.16.9) and `mypy` (2.3.1) for checking.

## Run and test

```sh
python3 bst_demo.py
python3 -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.10 to 3.14, on Linux and Windows.
- `ruff check` and `mypy --strict` report nothing.
- The tree agrees with a sorted-list `bisect` model over 100,000 random insert, erase, contains, min, max, successor, predecessor, floor, ceiling, rank and select operations, including duplicate inserts, absent keys and churn.
- Subtree sizes are cross-checked through rank and select: every stored key reports its own rank, select returns the key with that rank, and rank(select(k)) is k after churn.
- Rank and select boundaries: rank below the minimum is 0, rank above the maximum is the size, select(0) is the minimum, select(size - 1) is the maximum, and select outside 0 to size - 1 reports absence.
- Successor and predecessor agree with the model for absent keys: successor is the next stored key above, predecessor the next stored key below.
- An empty tree reports size 0, height -1 and no key for every query.
- Large keys, including values beyond 2**63, order correctly.
- The demo prints exactly the output shown in the article.

No timing or memory figure is printed, so every line this example outputs is checked.
