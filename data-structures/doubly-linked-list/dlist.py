"""A circular doubly linked list with one sentinel node and O(1) node removal.

The list is a ring of nodes.  One private sentinel node holds the two ends: the
sentinel's ``next`` is the first stored node and the sentinel's ``prev`` is the
last, so an empty list has the sentinel pointing at itself in both directions.
The sentinel never stores a value, and no boundary case is left to a null check:
inserting at either end, removing from either end and walking in either
direction are the same code in the middle of the ring as at an end.  The size is
a maintained count, not a walk.

The demo script next to this file prints the article's output:

    python3 dlist_demo.py

Absence is reported with ``None``.  ``None`` is the missing marker, so it is not
supported as a stored value: do not push it and do not search for it.

Costs, with n stored values:

    push_back(value) / push_front(value)        O(1)
    front() / back()                            O(1)
    pop_front() / pop_back()                    O(1)
    find(value) -> Node | None                  O(n)
    insert_before(value, new_value) -> bool     O(n), the search
    insert_after(value, new_value) -> bool      O(n), the search
    remove_value(value) -> bool                 O(n), the search
    remove_node(node) -> bool                   O(1), no search
    rotate_left(k)                              O(k) pointer work
    size() / is_empty()                         O(1)
    forward() / reverse()                       O(n)
    clear()                                     O(n)

``find`` returns the node itself as a handle.  Holding that handle makes removal
O(1), which is the reason a list node is worth exposing at all: a cache or an
index stores the handle beside the value.  A handle is live while its node is
linked into a list; after ``remove_node`` or ``clear`` the handle is dead and
``remove_node`` reports False for it.  A removed node is left pointing at
itself, so a kept dead handle retains nothing of the list.
"""
from __future__ import annotations

from typing import Any, Generic, Protocol, TypeVar


class Comparable(Protocol):
    """The value contract: an equality comparison, used by every search."""

    def __eq__(self, other: Any, /) -> bool:
        """Report whether this value equals other."""


T = TypeVar("T", bound=Comparable)


class Node(Generic[T]):
    """One node of the ring, and the public handle that ``find`` returns.

    A node holds a value and its two neighbours.  The list's sentinel is a node
    of this type too, but it is never handed out.  ``_linked`` marks a node that
    belongs to a list: the list sets it when it links the node and clears it when
    it removes the node, which is how ``remove_node`` recognises a dead handle.
    The constructor is not part of the contract; nodes arrive through ``find``.
    """

    __slots__ = ("_linked", "next", "prev", "value")

    value: T
    prev: Node[T]
    next: Node[T]
    _linked: bool

    def __init__(self, value: T) -> None:
        self.value = value
        self.prev = self
        self.next = self
        self._linked = False


class _Sentinel(Node[T]):
    """The ring's fixed anchor, a node that holds no stored value."""

    def __init__(self) -> None:
        self.prev = self
        self.next = self
        self._linked = True


class CircularList(Generic[T]):
    """A circular doubly linked list with one private sentinel node.

    ``CircularList()`` starts as an empty ring whose sentinel points at itself.
    Every operation keeps the two ends on the sentinel, so the stored values are
    the nodes reached by following ``next`` from the sentinel until it comes
    back, and ``prev`` reaches the same nodes in the opposite order.
    """

    def __init__(self) -> None:
        self._sentinel: Node[T] = _Sentinel[T]()
        self._size = 0

    def push_back(self, value: T) -> None:
        """Append value after the last stored value, before the sentinel."""
        self._insert_before(self._sentinel, value)

    def push_front(self, value: T) -> None:
        """Prepend value before the first stored value, after the sentinel."""
        self._insert_after(self._sentinel, value)

    def front(self) -> T | None:
        """Return the first value, or None when the list is empty."""
        sentinel = self._sentinel
        if sentinel.next is sentinel:
            return None
        return sentinel.next.value

    def back(self) -> T | None:
        """Return the last value, or None when the list is empty."""
        sentinel = self._sentinel
        if sentinel.prev is sentinel:
            return None
        return sentinel.prev.value

    def pop_front(self) -> T | None:
        """Remove and return the first value, or None when the list is empty."""
        node = self._sentinel.next
        if node is self._sentinel:
            return None
        self._unlink(node)
        return node.value

    def pop_back(self) -> T | None:
        """Remove and return the last value, or None when the list is empty."""
        node = self._sentinel.prev
        if node is self._sentinel:
            return None
        self._unlink(node)
        return node.value

    def find(self, value: T) -> Node[T] | None:
        """Return the first node holding value, or None when no node does."""
        sentinel = self._sentinel
        node = sentinel.next
        while node is not sentinel:
            if node.value == value:
                return node
            node = node.next
        return None

    def insert_before(self, value: T, new_value: T) -> bool:
        """Insert new_value before the first node holding value.

        Report whether value was found.  An absent value inserts nothing.
        """
        node = self.find(value)
        if node is None:
            return False
        self._insert_before(node, new_value)
        return True

    def insert_after(self, value: T, new_value: T) -> bool:
        """Insert new_value after the first node holding value.

        Report whether value was found.  An absent value inserts nothing.
        """
        node = self.find(value)
        if node is None:
            return False
        self._insert_after(node, new_value)
        return True

    def remove_node(self, node: Node[T]) -> bool:
        """Remove a node in O(1) through a handle, without searching.

        Report whether the handle was live.  A dead handle changes nothing.
        A handle from another list is invalid input: every handle this class
        returns comes from this list.
        """
        if not node._linked:
            return False
        self._unlink(node)
        return True

    def remove_value(self, value: T) -> bool:
        """Remove the first node holding value, reporting whether it was found."""
        node = self.find(value)
        if node is None:
            return False
        return self.remove_node(node)

    def rotate_left(self, k: int) -> None:
        """Move the first k values to the end, in O(k) pointer work.

        A value of 0 or a multiple of the size changes nothing.  A negative k
        rotates to the right by the same rule.  The relative order of the nodes
        never changes: only the sentinel is re-seated between the k-th and the
        k+1-th node, which is what makes one rotation six pointer writes.
        """
        if self._size < 2:
            return
        steps = k % self._size
        if steps == 0:
            return
        sentinel = self._sentinel
        old_first = sentinel.next
        old_last = sentinel.prev
        new_last = old_first
        for _ in range(steps - 1):
            new_last = new_last.next
        new_first = new_last.next
        # The two cut neighbours of the old sentinel position become adjacent.
        old_last.next = old_first
        old_first.prev = old_last
        # Re-seat the sentinel between the k-th and the k+1-th node.
        sentinel.next = new_first
        new_first.prev = sentinel
        sentinel.prev = new_last
        new_last.next = sentinel

    def size(self) -> int:
        """Return the maintained number of stored values."""
        return self._size

    def is_empty(self) -> bool:
        """Report whether the list stores no values."""
        return self._size == 0

    def forward(self) -> list[T]:
        """Return every value first to last, as a new list."""
        values: list[T] = []
        sentinel = self._sentinel
        node = sentinel.next
        while node is not sentinel:
            values.append(node.value)
            node = node.next
        return values

    def reverse(self) -> list[T]:
        """Return every value last to first, walking the prev links."""
        values: list[T] = []
        sentinel = self._sentinel
        node = sentinel.prev
        while node is not sentinel:
            values.append(node.value)
            node = node.prev
        return values

    def clear(self) -> None:
        """Remove every node, leaving the empty ring, and kill every handle."""
        sentinel = self._sentinel
        node = sentinel.next
        while node is not sentinel:
            following = node.next
            node.prev = node
            node.next = node
            node._linked = False
            node = following
        sentinel.prev = sentinel
        sentinel.next = sentinel
        self._size = 0

    def _insert_after(self, node: Node[T], value: T) -> None:
        """Link a new node holding value directly after node."""
        new_node = Node(value)
        new_node.next = node.next
        new_node.prev = node
        node.next.prev = new_node
        node.next = new_node
        new_node._linked = True
        self._size += 1

    def _insert_before(self, node: Node[T], value: T) -> None:
        """Link a new node holding value directly before node."""
        new_node = Node(value)
        new_node.prev = node.prev
        new_node.next = node
        node.prev.next = new_node
        node.prev = new_node
        new_node._linked = True
        self._size += 1

    def _unlink(self, node: Node[T]) -> None:
        """Remove a linked node in O(1) and mark its handle dead."""
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = node
        node.next = node
        node._linked = False
        self._size -= 1
