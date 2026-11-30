# Queue in Python

[![queue](https://github.com/mycplus/python-examples/actions/workflows/queue.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/queue.yml)

Companion code for [Queue Implementation in C, C++, Java, Python and C#](https://www.mycplus.com/computer-science/data-structures/queue-implementation/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `queues.py` | `ArrayQueue` (growable circular array), `RingQueue` (fixed capacity) and `LinkedQueue` |
| `array_queue_demo.py` | Pushes, pops, grows and wraps both array queues, and prints the article's `array_queue` output |
| `linked_queue_demo.py` | Pushes, pops and drains a `LinkedQueue`, and prints the article's `linked_queue` output |
| `deque_demo.py` | `collections.deque` operations and a monotonic deque sliding-window maximum |
| `tests/test_queues.py` | `unittest` tests for the three queues, the deque demo and the demo outputs |
| `tests/expected/` | The exact output of each of the three demos |

Requires Python 3.10 or later. No third-party packages are needed to run the code; CI installs pinned versions of `ruff` (0.16.9) and `mypy` (2.3.1) for checking.

## Run and test

```sh
python3 array_queue_demo.py
python3 linked_queue_demo.py
python3 deque_demo.py
python3 -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.10 to 3.14, on Linux and Windows.
- `ruff check` and `mypy --strict` report nothing.
- Every queue agrees with `collections.deque` over 100,000 random operations.
- `ArrayQueue` keeps FIFO order when it grows after its tail has wrapped.
- `RingQueue` uses every slot of its capacity, rejects the push that does not fit, and stays FIFO over 100,000 push and pop pairs at capacity 8.
- `pop()` and `front()` on an empty queue raise `QueueUnderflowError`, a subclass of `IndexError`.
- A 1,000,000-element `ArrayQueue`, `LinkedQueue` and `RingQueue` drain in FIFO order.
- The monotonic deque returns `3 3 5 5 6 7` for the article's sliding-window input.
- The three demos print exactly the output shown in the article.

No timing or memory figure is printed, so every line this example outputs is checked.
