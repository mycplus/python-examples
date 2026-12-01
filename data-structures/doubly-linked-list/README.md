# Doubly Linked List in Python

[![doubly-linked-list](https://github.com/mycplus/python-examples/actions/workflows/doubly-linked-list.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/doubly-linked-list.yml)

Companion code for [Doubly Linked List in C, C++, Java, Python and C#: Sentinels, Circular Lists and O(1) Removal](https://www.mycplus.com/computer-science/data-structures/doubly-linked-list/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `dlist.py` | `CircularList`, generic over comparable values: one private sentinel node, public `Node` handles from `find`, and `push_back`, `push_front`, `front`, `back`, `pop_front`, `pop_back`, `insert_before`, `insert_after`, `remove_value`, `remove_node`, `rotate_left`, `size`, `is_empty`, `forward`, `reverse` and `clear` |
| `dlist_demo.py` | Builds the article's list at both ends, searches and edits it, removes from both ends, rotates it and clears it: the `ordered` output |
| `tests/test_dlist.py` | `unittest` tests against a plain-list model over 100,000 random operations, the ring invariants, node-handle removal, rotation, a 100,000-node list and the demo output check |
| `tests/expected/` | The exact output of the demo |

The list is a ring with one private sentinel node. The sentinel's `next` is the first stored node and its `prev` is the last, so an empty list has the sentinel pointing at itself in both directions. Pushing and popping at either end updates the same four pointers whether the list is empty or not, and a forward walk stops when it reaches the sentinel instead of testing for a null on every step. The size is a field, so `size()` is O(1) and never walks the ring.

Values are compared with `==`, which is all `find`, `insert_before`, `insert_after` and `remove_value` need, so the class is generic over comparable values. Absence is reported with `None`, so `None` is the missing marker and is not a supported stored value.

`find` returns the node itself as a handle. `remove_node(handle)` unlinks it in O(1) with no search, which is what a list node is for in a cache: the cache stores the handle beside the key and removes the least recently used node without walking. A handle is live while its node is linked into a list; `remove_node` reports False for a dead handle, and every handle dies at `clear()`. A removed node is detached from its neighbours and left pointing at itself, so a kept dead handle retains nothing of the list.

`rotate_left(k)` moves the sentinel rather than the values: after walking to the k-th node it re-seats the sentinel between the k-th and the k+1-th node in six pointer writes, so a rotation by one costs six writes whatever the size. A `k` of 0 or a multiple of the size changes nothing, and a negative `k` rotates to the right. The extra pointer per node is what buys the reverse walk through `prev`, removal of a node already held and the constant-time rotation; a singly linked list has none of the three.

Requires Python 3.10 or later. No third-party packages are needed to run the code; CI installs pinned versions of `ruff` (0.16.9) and `mypy` (2.3.1) for checking.

## Run and test

```sh
python3 dlist_demo.py
python3 -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.10 to 3.14, on Linux and Windows.
- `ruff check` and `mypy --strict` report nothing.
- The list agrees with a plain-list model over 100,000 random push, pop, front, back, find, insert before, insert after, remove by value, remove by handle, rotate and clear operations, including duplicate values and absent values.
- The ring invariants hold every 1,000 operations: `sentinel.next.prev` is the sentinel, `sentinel.prev.next` is the sentinel, `node.next.prev` is the node and `node.prev.next` is the node, and the maintained size equals the number of nodes in the forward walk.
- The forward walk equals the model, and the reverse walk equals the forward walk reversed.
- Every node is removed through a handle, a second removal of the same handle reports False, and the size follows each removal.
- `rotate_left(k)` matches the model, equals `k` single rotations, and changes nothing when `k` is 0 or a multiple of the size, on lists from empty to 64 values.
- Every operation on the empty list returns `None` or False and leaves the list empty.
- A 100,000-node list is built with `push_back`, walked forward and reverse, and cleared back to the empty ring.
- The demo prints exactly the output shown in the article.

No timing or memory figure is printed, so every line this example outputs is checked.
