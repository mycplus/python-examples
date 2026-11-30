"""Three FIFO queues: a growable circular array, a fixed ring and a linked list.

The two array queues keep a head index and a count, so a full buffer and an
empty buffer are told apart without giving up a slot.  The queues are generic,
and the demo scripts next to this file print the article's output:

    python3 array_queue_demo.py
    python3 linked_queue_demo.py
    python3 deque_demo.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


class QueueUnderflowError(IndexError):
    """Raised by pop() or front() on an empty queue."""


class ArrayQueue(Generic[T]):
    """A growable circular array with a head index and a count.

    The physical list is the storage.  ``head`` marks the oldest element and
    ``count`` says how many slots hold live elements, so the queue is empty
    exactly when the count is 0 and full exactly when the count reaches the
    capacity.  The buffer doubles when a push finds it full.
    """

    def __init__(self) -> None:
        self._items: list[T] = []
        self._head = 0
        self._count = 0
        self._capacity = 0

    def _grow(self) -> None:
        """Double the buffer and copy the live elements in FIFO order."""
        old_capacity = self._capacity
        copied: list[T] = []
        for offset in range(self._count):
            copied.append(self._items[(self._head + offset) % old_capacity])
        self._items = copied
        self._head = 0
        self._capacity = old_capacity * 2 if old_capacity else 1

    def push(self, value: T) -> None:
        if self._count == self._capacity:
            self._grow()
        tail = (self._head + self._count) % self._capacity
        if tail == len(self._items):
            # The list has not wrapped yet, so the tail is its end.
            self._items.append(value)
        else:
            self._items[tail] = value
        self._count += 1

    def pop(self) -> T:
        if self._count == 0:
            raise QueueUnderflowError("pop from an empty queue")
        value = self._items[self._head]
        self._head = (self._head + 1) % self._capacity
        self._count -= 1
        return value

    def front(self) -> T:
        if self._count == 0:
            raise QueueUnderflowError("front of an empty queue")
        return self._items[self._head]

    def is_empty(self) -> bool:
        return self._count == 0

    def __len__(self) -> int:
        return self._count


class RingQueue(Generic[T]):
    """A fixed-capacity circular array; push returns False when it is full.

    Capacity counts slots, not one less: a ring of capacity 8 holds 8 values.
    The physical list grows as the first pushes arrive and then stays at
    capacity length, while head and count move around the ring.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("ring capacity must be positive")
        self._items: list[T] = []
        self._head = 0
        self._count = 0
        self._capacity = capacity

    def push(self, value: T) -> bool:
        if self._count == self._capacity:
            return False
        tail = (self._head + self._count) % self._capacity
        if tail == len(self._items):
            # The list has not wrapped yet, so the tail is its end.
            self._items.append(value)
        else:
            self._items[tail] = value
        self._count += 1
        return True

    def pop(self) -> T:
        if self._count == 0:
            raise QueueUnderflowError("pop from an empty queue")
        value = self._items[self._head]
        self._head = (self._head + 1) % self._capacity
        self._count -= 1
        return value

    def front(self) -> T:
        if self._count == 0:
            raise QueueUnderflowError("front of an empty queue")
        return self._items[self._head]

    def is_empty(self) -> bool:
        return self._count == 0

    def full(self) -> bool:
        return self._count == self._capacity

    def __len__(self) -> int:
        return self._count


@dataclass
class _Node(Generic[T]):
    value: T
    next: _Node[T] | None


class LinkedQueue(Generic[T]):
    """A singly linked list with a head pointer and a tail pointer."""

    def __init__(self) -> None:
        self._head: _Node[T] | None = None
        self._tail: _Node[T] | None = None
        self._size = 0

    def push(self, value: T) -> None:
        node: _Node[T] = _Node(value, None)
        if self._tail is None:
            self._head = node
        else:
            self._tail.next = node
        self._tail = node
        self._size += 1

    def pop(self) -> T:
        if self._head is None:
            raise QueueUnderflowError("pop from an empty queue")
        node = self._head
        self._head = node.next
        if self._head is None:
            self._tail = None
        self._size -= 1
        return node.value

    def front(self) -> T:
        if self._head is None:
            raise QueueUnderflowError("front of an empty queue")
        return self._head.value

    def is_empty(self) -> bool:
        return self._head is None

    def __len__(self) -> int:
        return self._size
