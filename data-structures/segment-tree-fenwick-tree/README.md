# Segment Tree and Fenwick Tree in Python

[![segment-tree-fenwick-tree](https://github.com/mycplus/python-examples/actions/workflows/segment-tree-fenwick-tree.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/segment-tree-fenwick-tree.yml)

Companion code for [Segment Tree and Fenwick Tree (Binary Indexed Tree) in C++ and Python: Range Sums with Point Updates](https://www.mycplus.com/computer-science/data-structures/segment-tree-fenwick-tree/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `range_sum.py` | `PrefixArray`, `Fenwick` and `SegmentTree` over integer values: `build`, `add`, inclusive `sum`, `total`, and the segment tree's `height` |
| `range_sum_demo.py` | Builds the values 1 to 8 in all three structures, applies one update, compares the answers, and prints the nine-line `ordered` output |
| `workload_experiment.py` | The deterministic xorshift64 mixed workload at N = 10,000 and M = 5,000 with 500 updates and 4,500 range sums, timed per structure, with equal checksums |
| `pitfalls/fenwick_off_by_one.py` | A prefix sum that walks the update direction, so it reports 52 where the correct sum is 15 |
| `pitfalls/segment_tree_misses_right.py` | A half-open query behind the inclusive interface, so it reports 12 where the correct sum is 18 |
| `tests/test_range_sum.py` | `unittest` tests against a plain list, the Fenwick layout and the segment tree height, invalid calls, the demo output, the experiment stream and the table |
| `tests/expected/` | The exact output of the demo |

Three structures answer the same questions over integer values indexed from 0 to n - 1. `build(values)` initialises from a list of at least one value, `add(index, delta)` changes one value, `sum(left, right)` returns the inclusive sum, and `total()` returns the sum of the whole list. The segment tree adds `height()`, the number of edges below the root. Every sum is a Python integer, so the checksums cannot overflow at either scale. Invalid input is explicit rather than silent: `build` raises `ValueError` for an empty list, and `add` and `sum` raise `IndexError` for an index or range outside 0 to n - 1, so a negative index is never read from the end of a list.

The prefix array stores `prefix[i]`, the sum of the first i values, so a range sum is the difference of two entries and costs O(1). The price is the update: one changed value shifts every prefix after the index, so `add` rebuilds the suffix in O(n), which is the cost the experiment measures.

The Fenwick tree stores n + 1 slots in one list and leaves slot 0 unused. Slot i covers `lowbit(i) = i & -i` values, so tree[4] covers values 0 to 3 and tree[6] covers values 4 and 5. A prefix sum removes the low bit from the 1-indexed end of the prefix and an update adds it, so both walks visit O(log n) slots and the tree needs no padding.

The segment tree pads the leaves to the next power of two and stores a complete binary tree in one list with the root at index 1, where node k has children 2k and 2k + 1. A range query walks down recursively and returns a node as soon as its whole span is inside the requested range, so the cost is O(log n). The height is reported in edges: eight values give height 3, 10,000 values give height 14 and a single value gives height 0. The padded leaves hold 0 and are never counted.

`workload_experiment.py` runs the same experiment as the C++ version at a smaller scale: 10,000 values and 5,000 operations against 100,000 values and 20,000 operations. The generator is the same 64-bit xorshift seeded with 88172645463325252, and the draw order, update indices and query bounds follow the same pattern: the first N draws are the values in 1 to 1000, then every tenth operation is an update that draws an index and a delta, and every other operation draws two indexes and sums the inclusive range between them. Every structure replays the same operations from a fresh copy of the same values, every query adds its result to a checksum, and all three structures print the same checksum, 7906140745, on the 10,000-value run. The timings are one run on one machine and are indicative; the article reports both scales and explains the difference.

Requires Python 3.10 or later. No third-party packages are needed to run the code; CI installs pinned versions of `ruff` (0.16.9) and `mypy` (2.3.1) for checking.

## Run and test

```sh
python3 range_sum_demo.py
python3 workload_experiment.py
python3 pitfalls/fenwick_off_by_one.py
python3 pitfalls/segment_tree_misses_right.py
python3 -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.10 to 3.14, on Linux and Windows.
- `ruff check` and `mypy --strict` report nothing.
- The prefix array matches a plain list for sums and totals; an update rebuilds the suffix, and a second build replaces the contents and the length.
- The Fenwick tree has n + 1 slots with slot 0 unused, the low-bit layout for the values 1 to 8, an update that walks up and a build that replaces the contents.
- The segment tree pads the leaves to a power of two, the padded leaves are 0, the height is 0, 1 and 14 for 1, 2 and 10,000 values, and the sums are inclusive.
- The three structures agree with a plain list over 10,000 random operations on 257 values, including negative deltas and random inclusive ranges.
- An index or range outside the values raises `IndexError` and leaves the structure unchanged; an empty build raises `ValueError`.
- The demo prints exactly the output shown in the article.
- The experiment's first five build values, last build value, first update index and delta, first query bounds and the checksum 7906140745 are fixed, and all three structures report that checksum.
- The two pitfalls print the wrong sum beside the correct one: 52 against 15 for the Fenwick walk and 12 against 18 for the half-open segment tree query.

The demo, the experiment's deterministic lines and all three checksums are checked, so every deterministic line this example outputs is checked; the timings are one measured run.
