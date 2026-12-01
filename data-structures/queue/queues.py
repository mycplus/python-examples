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
from typing import Generic, TypeVar, cast

T = TypeVar("T")


class QueueUnderflowError(IndexError):
    """Raised by pop() or front() on an empty queue."""


class ArrayQueue(Generic[T]):
    """A growable circular array with a head index and a count.

    ``head`` marks the oldest element and ``count`` says how many slots hold
    live elements, so the queue is empty exactly when the count is 0 and full
    exactly when the count reaches the capacity.  The buffer doubles when a
    push finds it full.  Free slots hold None.
    """

    def __init__(self) -> None:
        self._items: list[T | None] = [None] * 8
        self._head = 0
        self._count = 0

    def _grow(self) -> None:
        """Double the buffer and copy the live elements in FIFO order."""
        old = self._items
        grown: list[T | None] = [None] * (2 * len(old))
        for offset in range(self._count):
            grown[offset] = old[(self._head + offset) % len(old)]
        self._items = grown
        self._head = 0

    def push(self, value: T) -> None:
        if self._count == len(self._items):
            self._grow()
        self._items[(self._head + self._count) % len(self._items)] = value
        self._count += 1

    def pop(self) -> T:
        if self._count == 0:
            raise QueueUnderflowError("pop from an empty queue")
        value = self._items[self._head]
        self._items[self._head] = None  # release the reference
        self._head = (self._head + 1) % len(self._items)
        self._count -= 1
        return cast(T, value)

    def front(self) -> T:
        if self._count == 0:
            raise QueueUnderflowError("front of an empty queue")
        return cast(T, self._items[self._head])

    def is_empty(self) -> bool:
        return self._count == 0

    def __len__(self) -> int:
        return self._count


class RingQueue(Generic[T]):
    """A fixed-capacity circular array; push returns False when it is full.

    Capacity counts slots, not one less: a ring of capacity 8 holds 8 values.
    Free slots hold None, and pop clears the slot it empties so the ring does
    not keep popped objects alive.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("ring capacity must be positive")
        self._items: list[T | None] = [None] * capacity
        self._head = 0
        self._count = 0

    def push(self, value: T) -> bool:
        if self._count == len(self._items):
            return False
        self._items[(self._head + self._count) % len(self._items)] = value
        self._count += 1
        return True

    def pop(self) -> T:
        if self._count == 0:
            raise QueueUnderflowError("pop from an empty queue")
        value = self._items[self._head]
        self._items[self._head] = None  # release the reference
        self._head = (self._head + 1) % len(self._items)
        self._count -= 1
        return cast(T, value)

    def front(self) -> T:
        if self._count == 0:
            raise QueueUnderflowError("front of an empty queue")
        return cast(T, self._items[self._head])

    def is_empty(self) -> bool:
        return self._count == 0

    def full(self) -> bool:
        return self._count == len(self._items)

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
