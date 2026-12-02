"""A generic binary search tree with subtree sizes and ordered operations.

A unique-key tree ordered by the natural ``<`` comparison of its keys.  Every
node stores the number of keys in its subtree, and that one extra number makes
``rank`` and ``select`` run in O(height): a walk compares keys to decide left or
right, and the stored sizes count the keys it skips.  Height is counted in
edges: an empty tree is -1 and a single node is 0.

The demo script next to this file prints the article's output:

    python3 bst_demo.py

Absence is reported with ``None``.  ``None`` is the missing marker, so it is not
supported as a key: do not insert it and do not look it up.

Operations, each O(height) worst case and O(log n) while the tree stays balanced:

    insert(key) -> bool          True when the key was new
    contains(key) -> bool
    erase(key) -> bool           True when the key was there
    min() / max() -> key | None
    successor(key) / predecessor(key) -> key | None
    floor(key) / ceiling(key) -> key | None
    rank(key) -> int             number of keys strictly less than key
    select(k) -> key | None      the key whose rank is k
    height() -> int              edges, -1 when empty
    size() -> int
    in_order() -> list           every key, ascending

``select`` is rank-indexed, not 1-based: ``select(0)`` is the minimum,
``select(size() - 1)`` is the maximum, and ``rank(select(k))`` is ``k`` for every
k in range.  ``successor`` and ``predecessor`` also answer for keys that are not
stored: the smallest stored key greater than the argument and the largest
stored key smaller than it, like ``upper_bound`` and ``lower_bound``.
"""
from __future__ import annotations

from typing import Any, Generic, Protocol, TypeVar


class Comparable(Protocol):
    """The key contract: a strict less-than comparison, consistent with equality."""

    def __lt__(self, other: Any, /) -> bool:
        """Report whether this key is strictly less than other."""


K = TypeVar("K", bound=Comparable)


class _Node(Generic[K]):
    """One node: a key, its two children and the size of its subtree."""

    __slots__ = ("key", "left", "right", "size")

    def __init__(self, key: K) -> None:
        self.key = key
        self.left: _Node[K] | None = None
        self.right: _Node[K] | None = None
        self.size = 1


def _size(node: _Node[K] | None) -> int:
    """Return the number of keys stored under a node, or 0 for no node."""
    if node is None:
        return 0
    return node.size


def _insert(root: _Node[K] | None, key: K) -> tuple[_Node[K], bool]:
    """Insert a key under root, returning the new root and whether it was new.

    The walk is a loop, so sorted input that builds a chain as deep as the tree
    is large cannot hit Python's recursion limit.
    """
    if root is None:
        return _Node(key), True
    path: list[_Node[K]] = []
    node = root
    while True:
        path.append(node)
        if key < node.key:
            if node.left is None:
                node.left = _Node(key)
                break
            node = node.left
        elif node.key < key:
            if node.right is None:
                node.right = _Node(key)
                break
            node = node.right
        else:
            return root, False
    for ancestor in path:
        ancestor.size += 1
    return root, True


def _erase(root: _Node[K] | None, key: K) -> tuple[_Node[K] | None, bool]:
    """Erase a key under root, returning the new root and whether it was there.

    The leaf and one-child cases unlink the node.  The two-child case copies the
    in-order successor's key into the node and then unlinks the successor, which
    has no left child, so the tree keeps the same in-order sequence.
    """
    path: list[_Node[K]] = []
    node = root
    while node is not None:
        if key < node.key:
            path.append(node)
            node = node.left
        elif node.key < key:
            path.append(node)
            node = node.right
        else:
            break
    if node is None:
        return root, False
    for ancestor in path:
        ancestor.size -= 1
    if node.left is not None and node.right is not None:
        node.size -= 1
        parent = node
        successor = node.right
        while successor.left is not None:
            successor.size -= 1
            parent = successor
            successor = successor.left
        node.key = successor.key
        if parent is node:
            parent.right = successor.right
        else:
            parent.left = successor.right
        return root, True
    child = node.left if node.left is not None else node.right
    if not path:
        return child, True
    parent = path[-1]
    if parent.left is node:
        parent.left = child
    else:
        parent.right = child
    return root, True


def _height(root: _Node[K] | None) -> int:
    """Return the height in edges, level by level: -1 for no node, 0 for one."""
    height = -1
    level = [root] if root is not None else []
    while level:
        height += 1
        level = [child for node in level for child in (node.left, node.right)
                 if child is not None]
    return height


def _collect(root: _Node[K] | None, keys: list[K]) -> None:
    """Append a subtree's keys to a list in ascending order, with an explicit stack."""
    stack: list[_Node[K]] = []
    node = root
    while node is not None or stack:
        while node is not None:
            stack.append(node)
            node = node.left
        node = stack.pop()
        keys.append(node.key)
        node = node.right


class BinarySearchTree(Generic[K]):
    """A unique-key binary search tree with subtree sizes and ordered operations.

    There is no place for a None key: None is how every lookup reports absence.
    """

    def __init__(self) -> None:
        self._root: _Node[K] | None = None

    def insert(self, key: K) -> bool:
        """Insert a key.  A duplicate changes nothing.  Return whether it was new.

        None is rejected with TypeError, because None is how lookups report absence.
        """
        if key is None:
            raise TypeError("None keys are not supported: None reports absence")
        self._root, inserted = _insert(self._root, key)
        return inserted

    def contains(self, key: K) -> bool:
        """Report whether the key is in the tree."""
        node = self._root
        while node is not None:
            if key < node.key:
                node = node.left
            elif node.key < key:
                node = node.right
            else:
                return True
        return False

    def erase(self, key: K) -> bool:
        """Remove the key if it is present.  Return whether it was there."""
        self._root, removed = _erase(self._root, key)
        return removed

    def min(self) -> K | None:
        """Return the smallest key, or None when the tree is empty."""
        node = self._root
        if node is None:
            return None
        while node.left is not None:
            node = node.left
        return node.key

    def max(self) -> K | None:
        """Return the largest key, or None when the tree is empty."""
        node = self._root
        if node is None:
            return None
        while node.right is not None:
            node = node.right
        return node.key

    def successor(self, key: K) -> K | None:
        """Return the smallest key strictly greater than key, or None.

        The key itself does not have to be stored, so this behaves like
        ``upper_bound``: successor(45) is the smallest key above 45.
        """
        node = self._root
        result: K | None = None
        while node is not None:
            if key < node.key:
                result = node.key
                node = node.left
            else:
                node = node.right
        return result

    def predecessor(self, key: K) -> K | None:
        """Return the largest key strictly less than key, or None.

        The key itself does not have to be stored, so this behaves like
        ``lower_bound``: predecessor(45) is the largest key below 45.
        """
        node = self._root
        result: K | None = None
        while node is not None:
            if node.key < key:
                result = node.key
                node = node.right
            else:
                node = node.left
        return result

    def floor(self, key: K) -> K | None:
        """Return the largest key less than or equal to key, or None."""
        node = self._root
        result: K | None = None
        while node is not None:
            if key < node.key:
                node = node.left
            else:
                result = node.key
                node = node.right
        return result

    def ceiling(self, key: K) -> K | None:
        """Return the smallest key greater than or equal to key, or None."""
        node = self._root
        result: K | None = None
        while node is not None:
            if node.key < key:
                node = node.right
            else:
                result = node.key
                node = node.left
        return result

    def rank(self, key: K) -> int:
        """Return the number of keys strictly less than key."""
        count = 0
        node = self._root
        while node is not None:
            if key < node.key:
                node = node.left
            elif node.key < key:
                count += _size(node.left) + 1
                node = node.right
            else:
                return count + _size(node.left)
        return count

    def select(self, k: int) -> K | None:
        """Return the key whose rank is k, or None when k is outside 0 to size - 1.

        The rank is the number of stored keys strictly less than the key, so
        select(0) is the minimum and rank(select(k)) is k.
        """
        node = self._root
        while node is not None:
            left = _size(node.left)
            if k < left:
                node = node.left
            elif k == left:
                return node.key
            else:
                k -= left + 1
                node = node.right
        return None

    def height(self) -> int:
        """Return the height in edges: -1 for an empty tree, 0 for one node."""
        return _height(self._root)

    def size(self) -> int:
        """Return the number of keys."""
        return _size(self._root)

    def in_order(self) -> list[K]:
        """Return every key in ascending order as a new list."""
        keys: list[K] = []
        _collect(self._root, keys)
        return keys
