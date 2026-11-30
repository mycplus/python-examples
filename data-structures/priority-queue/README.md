# Priority Queue in Python

[![priority-queue](https://github.com/mycplus/python-examples/actions/workflows/priority-queue.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/priority-queue.yml)

Companion code for [Priority Queue and Binary Heap in C, C++, Java, Python and C#](https://www.mycplus.com/computer-science/data-structures/priority-queue/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `heap.py` | `MinHeap`, generic over comparable priorities: add, peek, pop, change_priority, size, is_empty and heapify, with stable integer handles and an index map |
| `heap_demo.py` | Pushes, pops, changes the priority of one handle and builds a heap with heapify, and prints the article's `ordered` output |
| `tests/test_heap.py` | `unittest` tests against a sorted `bisect` model, layout checks and the demo output check |
| `tests/expected/` | The exact output of the demo |

A minimum binary heap over priorities ordered by `<`: a smaller number is a higher priority. The heap is a complete binary tree stored in a 0-based list, so the smallest priority is at index 0 and every parent is at most as small as its children. `add` returns an integer handle that stays valid until that element is popped, and a dictionary maps the handle to the element's list index. That pair of tools turns `change_priority` into two O(log n) repairs instead of a search, and `heapify` builds from an existing iterable in O(n) by repairing the internal nodes from the bottom up.

`peek` and `pop` raise `IndexError` when the heap is empty. Equal priorities are allowed but not ordered: the heap property is `parent <= child`, so two equal priorities may come back in either order and only the sequence of priority values is observable. A handle stops being valid when its element is popped; passing it to `change_priority` is documented invalid input, so the call reports `False` and leaves the heap unchanged. `heapify` assigns handles 0 to n - 1 in input order, so a built heap can still address its elements by input index.

The standard library's `heapq` gives the same min-heap order with functions over a plain list, and it has no decrease-key: a program that lowers a priority usually pushes the new entry and skips the stale copy when it reaches the top. The class here keeps the handle and the index map instead, so a priority change repairs only the path between the changed element and the root, while the array remains a plain Python list.

Requires Python 3.10 or later. No third-party packages are needed to run the code; CI installs pinned versions of `ruff` (0.16.9) and `mypy` (2.3.1) for checking.

## Run and test

```sh
python3 heap_demo.py
python3 -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.10 to 3.14, on Linux and Windows.
- `ruff check` and `mypy --strict` report nothing.
- The heap agrees with a sorted-list `bisect` model over 100,000 random add, pop, peek and change_priority operations, with duplicate priorities present and the size kept bounded so entries leave as well as arrive.
- The array layout is checked directly: after every 1,000 operations the heap property holds for every parent and child, and every live handle in the index map points at the entry that holds it.
- A churn test adds 100,000 random priorities and pops the minimum whenever more than 100 are live, then drains the rest in non-decreasing order.
- `change_priority` is tested in both directions: a raised priority moves down and a lowered priority moves up.
- A handle stays valid for the life of its element, and a handle whose element was popped reports `False` without changing the heap or its size.
- Duplicate priorities are all kept, and the demo and tests never depend on the order between equal priorities.
- `heapify` from a random list pops the same sequence as repeated `add`, works on an empty and a single-element list, leaves its input unchanged, and exposes handles 0 to n - 1 in input order.
- An empty heap reports size 0 and is_empty, and peek and pop raise `IndexError`.
- String priorities and integers from -2**64 to 2**64 order correctly.
- The demo prints exactly the output shown in the article.

No timing or memory figure is printed, so every line this example outputs is checked.
