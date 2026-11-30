"""A generic minimum binary heap priority queue with stable handles.

Smaller priorities are served first.  The heap is a complete binary tree stored
in a 0-based list, so the smallest priority is at index 0 and every parent is at
most as small as its children.  Each added priority receives an integer handle
that stays valid until that element is popped, and a dictionary maps handles to
their current list indexes.  The handle and the map turn a change of priority
into two O(log n) repairs instead of an O(n) search, which is the decrease-key
operation that ``heapq`` does not provide.

The demo script next to this file prints the article's output:

    python3 heap_demo.py

All operations are O(log n) worst case except ``peek``, ``size`` and
``is_empty``, which are O(1), and ``heapify``, which is O(n) for n priorities:

    add(priority) -> int               insert and return the stable handle
    peek() -> priority                 IndexError when the heap is empty
    pop() -> priority                  IndexError when the heap is empty
    change_priority(handle, priority) -> bool
    size() -> int
    is_empty() -> bool
    heapify(priorities) -> MinHeap     classmethod; bottom-up build

Equal priorities are allowed, and equal priorities are not ordered: the heap
property is ``parent <= child``, so two equal priorities may come back in
either order and only the sequence of priority values is observable.  A handle
becomes invalid when its element is popped; passing a dead handle to
``change_priority`` is invalid input that reports False and changes nothing.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Generic, Protocol, TypeVar


class Comparable(Protocol):
    """The priority contract: a strict less-than comparison, consistent with equality."""

    def __lt__(self, other: Any, /) -> bool:
        """Report whether this priority is strictly less than other."""


P = TypeVar("P", bound=Comparable)


class _Entry(Generic[P]):
    """One heap element: a stable handle and the priority it currently holds."""

    __slots__ = ("handle", "priority")

    def __init__(self, handle: int, priority: P) -> None:
        self.handle = handle
        self.priority = priority


class MinHeap(Generic[P]):
    """A minimum binary heap with stable integer handles and an index map.

    The list holds the elements in heap order and ``_positions`` maps every
    live handle to the list index of its element, so a handle is found without
    a search.  ``heapify`` assigns handles 0 to n - 1 in the order of its input,
    so a heap built from a list can address its elements by input index.
    """

    def __init__(self) -> None:
        self._entries: list[_Entry[P]] = []
        self._positions: dict[int, int] = {}
        self._next_handle = 0

    def add(self, priority: P) -> int:
        """Insert a priority and return the stable handle of the new element."""
        handle = self._append(priority)
        self._sift_up(len(self._entries) - 1)
        return handle

    def peek(self) -> P:
        """Return the smallest priority.  IndexError when the heap is empty."""
        if not self._entries:
            raise IndexError("peek from an empty heap")
        return self._entries[0].priority

    def pop(self) -> P:
        """Remove and return the smallest priority.  IndexError when empty."""
        last = len(self._entries) - 1
        if last < 0:
            raise IndexError("pop from an empty heap")
        root = self._entries[0]
        self._swap(0, last)
        self._entries.pop()
        del self._positions[root.handle]
        if self._entries:
            self._sift_down(0)
        return root.priority

    def change_priority(self, handle: int, priority: P) -> bool:
        """Move an existing element to a new priority.

        Raises no exception for an unknown handle: a popped handle is invalid
        input, so the call reports False and leaves the heap unchanged.  The
        return value reports whether the handle was live.
        """
        index = self._positions.get(handle)
        if index is None:
            return False
        entry = self._entries[index]
        if priority < entry.priority:
            entry.priority = priority
            self._sift_up(index)
        elif entry.priority < priority:
            entry.priority = priority
            self._sift_down(index)
        return True

    def size(self) -> int:
        """Return the number of priorities in the heap."""
        return len(self._entries)

    def is_empty(self) -> bool:
        """Report whether the heap holds no priorities."""
        return not self._entries

    @classmethod
    def heapify(cls, priorities: Iterable[P]) -> MinHeap[P]:
        """Build a heap in O(n) by repairing the internal nodes bottom-up.

        The input is left unchanged.  Handles are 0 to n - 1 in input order.
        """
        heap: MinHeap[P] = cls()
        for priority in priorities:
            heap._append(priority)
        for index in range(len(heap._entries) // 2 - 1, -1, -1):
            heap._sift_down(index)
        return heap

    def _append(self, priority: P) -> int:
        """Append a new element after the last one and return its handle."""
        handle = self._next_handle
        self._next_handle += 1
        self._entries.append(_Entry(handle, priority))
        self._positions[handle] = len(self._entries) - 1
        return handle

    def _swap(self, first: int, second: int) -> None:
        """Exchange two entries and keep their positions in the map in step."""
        entries = self._entries
        entries[first], entries[second] = entries[second], entries[first]
        self._positions[entries[first].handle] = first
        self._positions[entries[second].handle] = second

    def _sift_up(self, index: int) -> None:
        """Move the entry at index up while it is smaller than its parent."""
        entries = self._entries
        while index > 0:
            parent = (index - 1) // 2
            if not entries[index].priority < entries[parent].priority:
                return
            self._swap(index, parent)
            index = parent

    def _sift_down(self, index: int) -> None:
        """Move the entry at index down while a child is smaller than it."""
        entries = self._entries
        size = len(entries)
        while True:
            child = 2 * index + 1
            if child >= size:
                return
            right = child + 1
            if right < size and entries[right].priority < entries[child].priority:
                child = right
            if not entries[child].priority < entries[index].priority:
                return
            self._swap(index, child)
            index = child
