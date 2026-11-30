"""collections.deque operations and a monotonic deque sliding-window maximum.

Run:  python3 deque_demo.py
"""
from __future__ import annotations

from collections import deque


def sliding_window_max(values: list[int], width: int) -> list[int]:
    """Return the maximum of every window of width consecutive values.

    A monotonic deque holds indexes whose values decrease from left to right.
    Each index enters and leaves the deque at most once, so the scan is O(n)
    instead of O(n * width) for a nested loop.
    """
    if width <= 0:
        raise ValueError("window width must be positive")
    candidates: deque[int] = deque()
    maxima: list[int] = []
    for index, value in enumerate(values):
        while candidates and candidates[0] <= index - width:
            candidates.popleft()
        while candidates and values[candidates[-1]] <= value:
            candidates.pop()
        candidates.append(index)
        if index >= width - 1:
            maxima.append(values[candidates[0]])
    return maxima


def main() -> None:
    print("deque")
    items: deque[int] = deque()
    items.appendleft(2)
    items.append(3)
    print(f"push_front 2, push_back 3 -> front {items[0]}, "
          f"back {items[-1]}, size {len(items)}")
    items.appendleft(1)
    items.append(4)
    print(f"push_front 1, push_back 4 -> front {items[0]}, "
          f"back {items[-1]}, size {len(items)}")
    print(f"pop_front -> {items.popleft()}, pop_back -> {items.pop()}, "
          f"size {len(items)}")
    maxima = sliding_window_max([1, 3, -1, -3, 5, 3, 6, 7], 3)
    print(f"sliding window max, k = 3: {' '.join(str(value) for value in maxima)}")


if __name__ == "__main__":
    main()
