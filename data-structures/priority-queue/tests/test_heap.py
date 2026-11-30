"""Tests for the generic minimum binary heap in heap.py.

Run from the example directory, which puts heap.py and heap_demo.py on sys.path:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import bisect
import io
import pathlib
import random
import unittest
from collections.abc import Callable
from contextlib import redirect_stdout
from typing import TypeVar

import heap_demo
from heap import Comparable, MinHeap

HERE = pathlib.Path(__file__).resolve().parent

OPERATIONS = 100_000
CHURN_CYCLES = 100_000
CHURN_LIVE = 100
SEED = 20261201

PRIORITY_LOW = -500
PRIORITY_HIGH = 500

LIVE_LIMIT = 200

Q = TypeVar("Q", bound=Comparable)


def run_main(main: Callable[[], None]) -> str:
    """Capture everything a demo's main() prints."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main()
    return buffer.getvalue()


def check_heap(test: unittest.TestCase, heap: MinHeap[Q]) -> None:
    """Check the array layout: the heap property and the handle position map.

    The public API does not return the array, so the test reads the two private
    fields directly: every live handle must point at the entry that holds it,
    and every parent must be at most as small as its children.
    """
    entries = heap._entries
    positions = heap._positions
    test.assertEqual(len(positions), len(entries))
    test.assertEqual(set(positions), {entry.handle for entry in entries})
    for index, entry in enumerate(entries):
        test.assertEqual(positions[entry.handle], index)
        if index > 0:
            parent = (index - 1) // 2
            test.assertFalse(entry.priority < entries[parent].priority)


class SortedModel:
    """A sorted multiset of priorities that mirrors one MinHeap."""

    def __init__(self) -> None:
        self.priorities: list[int] = []

    def insert(self, priority: int) -> None:
        """Add one priority to the multiset."""
        self.priorities.insert(bisect.bisect_left(self.priorities, priority), priority)

    def pop_min(self) -> int:
        """Remove and return the smallest priority."""
        return self.priorities.pop(0)

    def change(self, old: int, new: int) -> None:
        """Replace one copy of old with new."""
        del self.priorities[bisect.bisect_left(self.priorities, old)]
        self.insert(new)

    def size(self) -> int:
        """Return the number of priorities."""
        return len(self.priorities)

    def peek(self) -> int:
        """Return the smallest priority."""
        return self.priorities[0]


class EmptyHeapTest(unittest.TestCase):
    def test_empty_heap_reports_empty_and_raises(self) -> None:
        heap: MinHeap[int] = MinHeap()
        self.assertEqual(heap.size(), 0)
        self.assertTrue(heap.is_empty())
        check_heap(self, heap)
        with self.assertRaises(IndexError):
            heap.peek()
        with self.assertRaises(IndexError):
            heap.pop()
        self.assertFalse(heap.change_priority(0, 10))
        self.assertFalse(heap.change_priority(-1, 10))
        self.assertEqual(heap.size(), 0)
        self.assertTrue(heap.is_empty())
        check_heap(self, heap)


class BasicOperationsTest(unittest.TestCase):
    def test_add_peek_pop_and_size(self) -> None:
        heap: MinHeap[int] = MinHeap()
        handles = [heap.add(priority) for priority in (5, 1, 4, 2, 3)]
        self.assertEqual(len(set(handles)), 5)
        self.assertEqual(heap.size(), 5)
        self.assertFalse(heap.is_empty())
        self.assertEqual(heap.peek(), 1)
        self.assertEqual(heap.size(), 5)
        check_heap(self, heap)
        self.assertEqual([heap.pop() for _ in range(5)], [1, 2, 3, 4, 5])
        self.assertEqual(heap.size(), 0)
        self.assertTrue(heap.is_empty())
        check_heap(self, heap)

    def test_single_element_round_trip(self) -> None:
        heap: MinHeap[int] = MinHeap()
        handle = heap.add(7)
        self.assertEqual(heap.peek(), 7)
        self.assertEqual(heap.pop(), 7)
        self.assertEqual(heap.size(), 0)
        self.assertFalse(heap.change_priority(handle, 1))
        check_heap(self, heap)

    def test_duplicates_are_all_kept(self) -> None:
        heap: MinHeap[int] = MinHeap()
        values = (7, 3, 7, 3, 7)
        handles = [heap.add(priority) for priority in values]
        self.assertEqual(heap.size(), 5)
        check_heap(self, heap)
        self.assertEqual([heap.pop() for _ in range(5)], [3, 3, 7, 7, 7])
        for handle in handles:
            self.assertFalse(heap.change_priority(handle, 0))
        check_heap(self, heap)


class ChangePriorityTest(unittest.TestCase):
    def test_change_moves_up_and_down(self) -> None:
        heap: MinHeap[int] = MinHeap()
        first = heap.add(30)
        second = heap.add(10)
        third = heap.add(20)
        self.assertEqual(heap.peek(), 10)
        # Raising a priority moves that element down: 10 becomes 40.
        self.assertTrue(heap.change_priority(second, 40))
        check_heap(self, heap)
        self.assertEqual(heap.peek(), 20)
        # Lowering a priority moves that element up: 30 becomes 5.
        self.assertTrue(heap.change_priority(first, 5))
        check_heap(self, heap)
        self.assertEqual(heap.peek(), 5)
        self.assertTrue(heap.change_priority(third, 0))
        self.assertEqual(heap.peek(), 0)
        check_heap(self, heap)
        self.assertEqual([heap.pop(), heap.pop(), heap.pop()], [0, 5, 40])

    def test_change_to_the_same_priority_is_valid(self) -> None:
        heap: MinHeap[int] = MinHeap()
        handle = heap.add(5)
        heap.add(9)
        self.assertTrue(heap.change_priority(handle, 5))
        check_heap(self, heap)
        self.assertEqual(heap.peek(), 5)
        self.assertEqual(heap.size(), 2)

    def test_dead_handle_is_rejected_without_changing_the_heap(self) -> None:
        heap: MinHeap[int] = MinHeap()
        dead = heap.add(5)
        live = heap.add(9)
        self.assertEqual(heap.pop(), 5)
        check_heap(self, heap)
        self.assertFalse(heap.change_priority(dead, 0))
        check_heap(self, heap)
        self.assertEqual(heap.size(), 1)
        self.assertEqual(heap.peek(), 9)
        self.assertTrue(heap.change_priority(live, 1))
        self.assertEqual(heap.peek(), 1)
        self.assertEqual(heap.pop(), 1)
        self.assertTrue(heap.is_empty())
        check_heap(self, heap)


class HeapifyTest(unittest.TestCase):
    def test_heapify_matches_repeated_add(self) -> None:
        rng = random.Random(SEED + 1)
        for _ in range(50):
            size = rng.randrange(0, 200)
            priorities = [
                rng.randrange(PRIORITY_LOW, PRIORITY_HIGH + 1) for _ in range(size)
            ]
            built: MinHeap[int] = MinHeap.heapify(priorities)
            added: MinHeap[int] = MinHeap()
            for priority in priorities:
                added.add(priority)
            self.assertEqual(built.size(), len(priorities))
            check_heap(self, built)
            while not added.is_empty():
                self.assertEqual(built.pop(), added.pop())
            self.assertTrue(built.is_empty())
            check_heap(self, built)

    def test_heapify_leaves_input_unchanged(self) -> None:
        data = [5, 1, 4, 2, 3]
        heap: MinHeap[int] = MinHeap.heapify(data)
        self.assertEqual(data, [5, 1, 4, 2, 3])
        self.assertEqual(heap.peek(), 1)
        check_heap(self, heap)

    def test_heapify_handles_follow_input_order(self) -> None:
        heap: MinHeap[int] = MinHeap.heapify([9, 3, 7, 1, 8, 2])
        self.assertEqual(heap.size(), 6)
        self.assertEqual(heap.peek(), 1)
        # Input index 0 holds 9; input index 3 holds the current minimum, 1.
        self.assertTrue(heap.change_priority(0, 0))
        self.assertEqual(heap.peek(), 0)
        self.assertTrue(heap.change_priority(3, 100))
        self.assertEqual(heap.peek(), 0)
        check_heap(self, heap)
        self.assertEqual([heap.pop() for _ in range(6)], [0, 2, 3, 7, 8, 100])

    def test_heapify_empty_and_single(self) -> None:
        empty: MinHeap[int] = MinHeap.heapify([])
        self.assertTrue(empty.is_empty())
        self.assertEqual(empty.size(), 0)
        check_heap(self, empty)
        single: MinHeap[int] = MinHeap.heapify([42])
        self.assertEqual(single.peek(), 42)
        self.assertTrue(single.change_priority(0, 1))
        self.assertEqual(single.pop(), 1)
        self.assertTrue(single.is_empty())
        check_heap(self, single)


class GenericPriorityTest(unittest.TestCase):
    def test_string_priorities(self) -> None:
        heap: MinHeap[str] = MinHeap()
        handles: dict[str, int] = {}
        for name in ("carol", "alice", "bob"):
            handles[name] = heap.add(name)
        self.assertEqual(heap.peek(), "alice")
        check_heap(self, heap)
        self.assertTrue(heap.change_priority(handles["carol"], "aaron"))
        self.assertEqual(heap.peek(), "aaron")
        popped = [heap.pop(), heap.pop(), heap.pop()]
        self.assertEqual(popped, ["aaron", "alice", "bob"])
        self.assertTrue(heap.is_empty())

    def test_large_int_priorities(self) -> None:
        heap: MinHeap[int] = MinHeap()
        for priority in (2**64, -(2**64), 0, 2**63):
            heap.add(priority)
        check_heap(self, heap)
        self.assertEqual(heap.pop(), -(2**64))
        self.assertEqual(heap.pop(), 0)
        self.assertEqual(heap.pop(), 2**63)
        self.assertEqual(heap.pop(), 2**64)


class DifferentialTest(unittest.TestCase):
    def test_100000_random_operations_with_churn(self) -> None:
        rng = random.Random(SEED)
        heap: MinHeap[int] = MinHeap()
        model = SortedModel()
        live: dict[int, int] = {}
        for step in range(OPERATIONS):
            if model.size() >= LIVE_LIMIT:
                roll = 5
            else:
                roll = rng.randrange(10)
            if roll < 5:
                priority = rng.randrange(PRIORITY_LOW, PRIORITY_HIGH + 1)
                handle = heap.add(priority)
                live[handle] = priority
                model.insert(priority)
            elif roll < 7:
                popped = heap.pop()
                self.assertEqual(popped, model.pop_min())
                # Equal priorities are unordered, so the heap may have popped a
                # different handle than the model's minimum priority suggests.
                # The live handle that left the position map is the one popped.
                dead = next(handle for handle in live if handle not in heap._positions)
                del live[dead]
            elif roll < 9:
                handle = rng.choice(list(live))
                priority = rng.randrange(PRIORITY_LOW, PRIORITY_HIGH + 1)
                old = live[handle]
                self.assertTrue(heap.change_priority(handle, priority))
                live[handle] = priority
                model.change(old, priority)
            else:
                self.assertEqual(heap.peek(), model.peek())
            self.assertEqual(heap.size(), model.size())
            self.assertEqual(heap.is_empty(), model.size() == 0)
            if step % 1000 == 0:
                check_heap(self, heap)
        while not heap.is_empty():
            self.assertEqual(heap.pop(), model.pop_min())
        self.assertTrue(heap.is_empty())
        check_heap(self, heap)

    def test_100000_churn_cycles(self) -> None:
        rng = random.Random(SEED + 2)
        heap: MinHeap[int] = MinHeap()
        model = SortedModel()
        for cycle in range(CHURN_CYCLES):
            priority = rng.randrange(-(10**9), 10**9)
            heap.add(priority)
            model.insert(priority)
            if model.size() > CHURN_LIVE:
                self.assertEqual(heap.pop(), model.pop_min())
            self.assertEqual(heap.size(), model.size())
            if cycle % 1000 == 0:
                check_heap(self, heap)
                self.assertEqual(heap.peek(), model.peek())
        while not heap.is_empty():
            self.assertEqual(heap.pop(), model.pop_min())
        check_heap(self, heap)


class DemoOutputTest(unittest.TestCase):
    def test_expected_file_is_ascii_lf_and_final_newline(self) -> None:
        data = (HERE / "expected" / "ordered.txt").read_bytes()
        self.assertTrue(data.isascii())
        self.assertNotIn(b"\r", data)
        self.assertTrue(data.endswith(b"\n"))
        self.assertFalse(data.endswith(b"\n\n"))
        self.assertNotIn(b"\n\n", data)
        text = data.decode("ascii")
        for line in text.split("\n")[:-1]:
            self.assertEqual(line, line.rstrip())

    def test_demo_prints_expected_output(self) -> None:
        expected = (HERE / "expected" / "ordered.txt").read_text(encoding="ascii")
        self.assertEqual(run_main(heap_demo.main), expected)


if __name__ == "__main__":
    unittest.main()
