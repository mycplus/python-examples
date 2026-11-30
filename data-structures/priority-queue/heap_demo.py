"""The priority queue demo: pushes, pops, one priority change and one heapify.

Run:  python3 heap_demo.py
"""
from __future__ import annotations

from collections.abc import Iterable

from heap import MinHeap


def join_input(priorities: Iterable[int]) -> str:
    """Format an input sequence as comma-separated numbers."""
    return ", ".join(str(priority) for priority in priorities)


def join_popped(priorities: Iterable[int]) -> str:
    """Format a popped sequence as space-separated numbers."""
    return " ".join(str(priority) for priority in priorities)


def drain(heap: MinHeap[int]) -> list[int]:
    """Pop every priority until the heap is empty and return them in order."""
    popped: list[int] = []
    while not heap.is_empty():
        popped.append(heap.pop())
    return popped


def main() -> None:
    print("binary heap priority queue, smaller number is higher priority")
    heap: MinHeap[int] = MinHeap()
    pushed = (42, 17, 93, 8, 55, 23, 71)
    for priority in pushed:
        heap.add(priority)
    print(f"push {join_input(pushed)} -> size {heap.size()}, peek {heap.peek()}")
    print(f"pop until empty: {join_popped(drain(heap))} -> size {heap.size()}")
    heap.add(4)
    handle_61 = heap.add(61)
    heap.add(19)
    heap.add(88)
    print(f"push 4, 61, 19, 88 -> peek {heap.peek()}")
    # The handle comes from the add call above; nothing searches for 61.
    heap.change_priority(handle_61, 2)
    print(f"change 61 to 2 -> peek {heap.peek()}, size {heap.size()}")
    print(f"pop until empty: {join_popped(drain(heap))} -> size {heap.size()}")
    built = (9, 3, 7, 1, 8, 2)
    heap = MinHeap.heapify(built)
    print(f"heapify {join_input(built)} -> peek {heap.peek()}, size {heap.size()}")
    print(f"pop until empty: {join_popped(drain(heap))} -> size {heap.size()}")


if __name__ == "__main__":
    main()
