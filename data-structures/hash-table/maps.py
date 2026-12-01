"""Two hash maps: separate chaining and open addressing with linear probing.

Both maps are generic over a hashable key type, use Python's ``hash()`` and
``==`` on the keys, start at 8 buckets or slots, and double before an insert
would push the live entries over three quarters of the capacity.  Rehashing
recomputes every bucket or slot from the current capacity.

``ChainMap`` keeps one list of key and value pairs per bucket.  ``OpenMap``
keeps parallel key, value and state lists and marks a removed slot as a
tombstone, so a lookup for another key does not stop at the hole.  An insert
reuses the first tombstone it meets, and a rehash drops every tombstone.

``get()`` returns ``None`` for a missing key.  ``None`` values are not
supported, because ``None`` is the missing marker.

The demo scripts next to this file print the article's output:

    python3 chain_demo.py
    python3 open_demo.py
"""
from __future__ import annotations

from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")

_INITIAL_CAPACITY = 8

_EMPTY = 0
_OCCUPIED = 1
_TOMBSTONE = 2


def _grow_needed(live: int, capacity: int) -> bool:
    """True when one more live entry would push live / capacity above 0.75."""
    return (live + 1) > (capacity * 3) // 4


class ChainMap(Generic[K, V]):
    """A separate-chaining hash map with one list of pairs per bucket."""

    def __init__(self) -> None:
        self._buckets: list[list[tuple[K, V]]] = [
            [] for _ in range(_INITIAL_CAPACITY)
        ]
        self._live = 0

    def _bucket_index(self, key: K) -> int:
        return hash(key) % len(self._buckets)

    def _resize(self, new_capacity: int) -> None:
        """Double the bucket array and move every live entry to its new bucket."""
        entries = [entry for bucket in self._buckets for entry in bucket]
        self._buckets = [[] for _ in range(new_capacity)]
        for key, value in entries:
            self._buckets[hash(key) % new_capacity].append((key, value))

    def put(self, key: K, value: V) -> None:
        """Insert a new key or overwrite the value of an existing one."""
        bucket = self._buckets[self._bucket_index(key)]
        for index, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                bucket[index] = (key, value)
                return
        if _grow_needed(self._live, len(self._buckets)):
            self._resize(len(self._buckets) * 2)
        self._buckets[self._bucket_index(key)].append((key, value))
        self._live += 1

    def get(self, key: K) -> V | None:
        """Return the value for a key, or None when the key is missing."""
        for existing_key, value in self._buckets[self._bucket_index(key)]:
            if existing_key == key:
                return value
        return None

    def remove(self, key: K) -> bool:
        """Remove a key and report whether it was there."""
        bucket = self._buckets[self._bucket_index(key)]
        for index, (existing_key, _) in enumerate(bucket):
            if existing_key == key:
                bucket.pop(index)
                self._live -= 1
                return True
        return False

    def contains(self, key: K) -> bool:
        """Report whether the map holds the key."""
        bucket = self._buckets[self._bucket_index(key)]
        return any(existing_key == key for existing_key, _ in bucket)

    def size(self) -> int:
        """Return the number of live entries."""
        return self._live

    def capacity(self) -> int:
        """Return the number of buckets."""
        return len(self._buckets)


class OpenMap(Generic[K, V]):
    """An open-addressing hash map with linear probing and tombstones."""

    def __init__(self) -> None:
        self._keys: list[K | None] = [None] * _INITIAL_CAPACITY
        self._values: list[V | None] = [None] * _INITIAL_CAPACITY
        self._states: list[int] = [_EMPTY] * _INITIAL_CAPACITY
        self._live = 0
        self._tombstones = 0

    def _locate(self, key: K) -> tuple[int, bool]:
        """Return (slot, found) for a key, probing at most capacity slots.

        The returned slot is the key's slot when found, and otherwise the slot
        an insert should use: the first tombstone on the probe path, or the
        first empty slot when no tombstone came earlier.
        """
        capacity = len(self._keys)
        start = hash(key) % capacity
        first_tombstone = -1
        for step in range(capacity):
            index = (start + step) % capacity
            state = self._states[index]
            if state == _EMPTY:
                if first_tombstone != -1:
                    return first_tombstone, False
                return index, False
            if state == _TOMBSTONE:
                if first_tombstone == -1:
                    first_tombstone = index
            elif self._keys[index] == key:
                return index, True
        if first_tombstone != -1:
            return first_tombstone, False
        raise RuntimeError("hash table is full")

    def _resize(self, new_capacity: int) -> None:
        """Rebuild at new_capacity, reinserting every live entry without tombstones."""
        old_keys = self._keys
        old_values = self._values
        old_states = self._states
        self._keys = [None] * new_capacity
        self._values = [None] * new_capacity
        self._states = [_EMPTY] * new_capacity
        for index, state in enumerate(old_states):
            if state != _OCCUPIED:
                continue
            key = old_keys[index]
            value = old_values[index]
            slot = hash(key) % new_capacity
            while self._states[slot] == _OCCUPIED:
                slot = (slot + 1) % new_capacity
            self._keys[slot] = key
            self._values[slot] = value
            self._states[slot] = _OCCUPIED
        self._tombstones = 0

    def put(self, key: K, value: V) -> None:
        """Insert a new key or overwrite the value of an existing one."""
        index, found = self._locate(key)
        if found:
            self._values[index] = value
            return
        # Tombstones count toward the threshold too: double when the live
        # entries need it, otherwise rebuild at the same size to drop them.
        capacity = len(self._keys)
        if _grow_needed(self._live, capacity):
            self._resize(capacity * 2)
            index, _ = self._locate(key)
        elif _grow_needed(self._live + self._tombstones, capacity):
            self._resize(capacity)
            index, _ = self._locate(key)
        if self._states[index] == _TOMBSTONE:
            self._tombstones -= 1  # the insert reuses the tombstone
        self._keys[index] = key
        self._values[index] = value
        self._states[index] = _OCCUPIED
        self._live += 1

    def get(self, key: K) -> V | None:
        """Return the value for a key, or None when the key is missing."""
        index, found = self._locate(key)
        if not found:
            return None
        return self._values[index]

    def remove(self, key: K) -> bool:
        """Remove a key, leaving a tombstone, and report whether it was there."""
        index, found = self._locate(key)
        if not found:
            return False
        self._keys[index] = None
        self._values[index] = None
        self._states[index] = _TOMBSTONE
        self._live -= 1
        self._tombstones += 1
        return True

    def contains(self, key: K) -> bool:
        """Report whether the map holds the key."""
        _, found = self._locate(key)
        return found

    def size(self) -> int:
        """Return the number of live entries."""
        return self._live

    def capacity(self) -> int:
        """Return the number of slots."""
        return len(self._keys)

    def tombstones(self) -> int:
        """Return the number of tombstone slots."""
        return self._tombstones
