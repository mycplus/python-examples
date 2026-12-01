"""Tests for the circular doubly linked list in dlist.py.

Run from the example directory, which puts dlist.py and dlist_demo.py on
sys.path:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import pathlib
import random
import unittest
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout
from typing import TypeVar

import dlist_demo
from dlist import CircularList, Comparable, Node

HERE = pathlib.Path(__file__).resolve().parent

SEED = 20261201
OPERATIONS = 100_000
INVARIANTS_EVERY = 1_000
VALUE_POOL = 64
MODEL_CAP = 512
BIG_SIZE = 100_000

HANDLE_VALUES = 1_000
WALK_OPERATIONS = 2_000

V = TypeVar("V", bound=Comparable)


def run_main(main: Callable[[], None]) -> str:
    """Capture everything a demo's main() prints."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main()
    return buffer.getvalue()


def find_node(items: CircularList[V], value: V) -> Node[V]:
    """Return find()'s handle, failing the test when the value is absent."""
    node = items.find(value)
    if node is None:
        raise AssertionError(f"expected to find {value!r} in the list")
    return node


def node_at(items: CircularList[int], index: int) -> Node[int]:
    """Return the node at a 0-based position, reached from the sentinel."""
    node = items._sentinel.next
    for _ in range(index):
        node = node.next
    return node


def build(values: Sequence[int]) -> CircularList[int]:
    """Build a list whose forward walk is values, one push_back per value."""
    items: CircularList[int] = CircularList()
    for value in values:
        items.push_back(value)
    return items


def check_invariants(test: unittest.TestCase, items: CircularList[int]) -> None:
    """Check the ring, the maintained size and both walks against each other."""
    sentinel = items._sentinel
    size = items.size()
    test.assertEqual(items.is_empty(), size == 0)
    test.assertIs(sentinel.next.prev, sentinel)
    test.assertIs(sentinel.prev.next, sentinel)
    forward: list[int] = []
    node = sentinel.next
    while node is not sentinel:
        test.assertIs(node.next.prev, node)
        test.assertIs(node.prev.next, node)
        forward.append(node.value)
        node = node.next
        test.assertLessEqual(len(forward), size, "the forward walk passed the size")
    test.assertEqual(len(forward), size)
    test.assertEqual(forward, items.forward())
    backward: list[int] = []
    node = sentinel.prev
    while node is not sentinel:
        backward.append(node.value)
        node = node.prev
    test.assertEqual(backward, items.reverse())
    test.assertEqual(backward, list(reversed(forward)))


class ListModel:
    """A plain Python list with the same observable operations as the list."""

    def __init__(self) -> None:
        self.values: list[int] = []

    def push_back(self, value: int) -> None:
        self.values.append(value)

    def push_front(self, value: int) -> None:
        self.values.insert(0, value)

    def front(self) -> int | None:
        return self.values[0] if self.values else None

    def back(self) -> int | None:
        return self.values[-1] if self.values else None

    def pop_front(self) -> int | None:
        return self.values.pop(0) if self.values else None

    def pop_back(self) -> int | None:
        return self.values.pop() if self.values else None

    def find_index(self, value: int) -> int | None:
        for index, stored in enumerate(self.values):
            if stored == value:
                return index
        return None

    def insert_before(self, value: int, new_value: int) -> bool:
        index = self.find_index(value)
        if index is None:
            return False
        self.values.insert(index, new_value)
        return True

    def insert_after(self, value: int, new_value: int) -> bool:
        index = self.find_index(value)
        if index is None:
            return False
        self.values.insert(index + 1, new_value)
        return True

    def remove_value(self, value: int) -> bool:
        index = self.find_index(value)
        if index is None:
            return False
        del self.values[index]
        return True

    def rotate_left(self, k: int) -> None:
        if not self.values:
            return
        steps = k % len(self.values)
        self.values = self.values[steps:] + self.values[:steps]

    def size(self) -> int:
        return len(self.values)

    def is_empty(self) -> bool:
        return not self.values

    def clear(self) -> None:
        self.values = []


class DifferentialTest(unittest.TestCase):
    """100,000 random operations against the plain-list model."""

    def test_random_operations_match_the_model(self) -> None:
        rng = random.Random(SEED)
        items: CircularList[int] = CircularList()
        model = ListModel()
        for step in range(OPERATIONS):
            roll = rng.randrange(12)
            if roll < 2:
                value = rng.randrange(VALUE_POOL)
                items.push_back(value)
                model.push_back(value)
            elif roll < 4:
                value = rng.randrange(VALUE_POOL)
                items.push_front(value)
                model.push_front(value)
            elif roll == 4:
                self.assertEqual(items.front(), model.front())
                self.assertEqual(items.back(), model.back())
            elif roll == 5:
                self.assertEqual(items.pop_front(), model.pop_front())
            elif roll == 6:
                self.assertEqual(items.pop_back(), model.pop_back())
            elif roll == 7:
                value = rng.randrange(VALUE_POOL)
                index = model.find_index(value)
                node = items.find(value)
                self.assertEqual(node is not None, index is not None)
                if node is not None and index is not None:
                    self.assertIs(node, node_at(items, index))
                    if rng.randrange(2) == 0:
                        self.assertTrue(items.remove_node(node))
                        self.assertFalse(items.remove_node(node))
                        del model.values[index]
            elif roll == 8:
                value = rng.randrange(VALUE_POOL)
                new_value = rng.randrange(VALUE_POOL)
                self.assertEqual(
                    items.insert_before(value, new_value),
                    model.insert_before(value, new_value),
                )
            elif roll == 9:
                value = rng.randrange(VALUE_POOL)
                new_value = rng.randrange(VALUE_POOL)
                self.assertEqual(
                    items.insert_after(value, new_value),
                    model.insert_after(value, new_value),
                )
            elif roll == 10:
                value = rng.randrange(VALUE_POOL)
                self.assertEqual(
                    items.remove_value(value), model.remove_value(value)
                )
            else:
                steps = rng.randrange(6)
                items.rotate_left(steps)
                model.rotate_left(steps)
                if rng.randrange(8) == 0:
                    items.clear()
                    model.clear()
            # The model is a plain list, so cap it to keep inserts and walks cheap.
            if model.size() > MODEL_CAP:
                items.clear()
                model.clear()
            self.assertEqual(items.size(), model.size())
            self.assertEqual(items.is_empty(), model.is_empty())
            if step % INVARIANTS_EVERY == 0:
                check_invariants(self, items)
                self.assertEqual(items.forward(), model.values)
                self.assertEqual(items.reverse(), list(reversed(model.values)))
        check_invariants(self, items)
        self.assertEqual(items.forward(), model.values)
        self.assertEqual(items.reverse(), list(reversed(model.values)))


class NodeHandleTest(unittest.TestCase):
    """Removal in O(1) through the handle that find returns."""

    def test_remove_every_node_through_handles(self) -> None:
        rng = random.Random(SEED + 1)
        items: CircularList[int] = CircularList()
        handles: dict[int, Node[int]] = {}
        for value in range(HANDLE_VALUES):
            items.push_back(value)
            handles[value] = find_node(items, value)
        order = list(range(HANDLE_VALUES))
        rng.shuffle(order)
        remaining = set(range(HANDLE_VALUES))
        for position, value in enumerate(order):
            node = handles[value]
            self.assertEqual(node.value, value)
            self.assertTrue(items.remove_node(node))
            self.assertFalse(items.remove_node(node))
            remaining.remove(value)
            self.assertEqual(items.size(), len(remaining))
            if position % 137 == 0:
                check_invariants(self, items)
                self.assertEqual(items.forward(), sorted(remaining))
        self.assertEqual(items.size(), 0)
        self.assertTrue(items.is_empty())
        self.assertEqual(items.forward(), [])
        self.assertEqual(items.reverse(), [])
        check_invariants(self, items)

    def test_removing_the_end_nodes_keeps_the_ring(self) -> None:
        items = build([1, 2, 3])
        self.assertTrue(items.remove_node(find_node(items, 1)))
        self.assertEqual(items.forward(), [2, 3])
        self.assertEqual(items.reverse(), [3, 2])
        self.assertTrue(items.remove_node(find_node(items, 3)))
        self.assertEqual(items.forward(), [2])
        self.assertEqual(items.reverse(), [2])
        self.assertTrue(items.remove_node(find_node(items, 2)))
        self.assertEqual(items.size(), 0)
        self.assertEqual(items.front(), None)
        self.assertEqual(items.back(), None)
        check_invariants(self, items)


class KnownOperationTest(unittest.TestCase):
    """Searched insert and remove act on the first matching node."""

    def test_insert_before_and_after_use_the_first_match(self) -> None:
        items = build([1, 2, 1, 2])
        self.assertTrue(items.insert_before(2, 9))
        self.assertEqual(items.forward(), [1, 9, 2, 1, 2])
        self.assertTrue(items.insert_after(1, 8))
        self.assertEqual(items.forward(), [1, 8, 9, 2, 1, 2])
        self.assertFalse(items.insert_before(7, 0))
        self.assertFalse(items.insert_after(7, 0))
        self.assertEqual(items.size(), 6)
        self.assertEqual(items.reverse(), [2, 1, 2, 9, 8, 1])

    def test_remove_value_uses_the_first_match(self) -> None:
        items = build([1, 2, 1, 2])
        self.assertTrue(items.remove_value(2))
        self.assertEqual(items.forward(), [1, 1, 2])
        self.assertTrue(items.remove_value(1))
        self.assertEqual(items.forward(), [1, 2])
        self.assertFalse(items.remove_value(5))
        self.assertEqual(items.size(), 2)

    def test_clear_kills_handles_and_the_ring(self) -> None:
        items = build([4, 5, 6])
        node = find_node(items, 5)
        items.clear()
        self.assertFalse(items.remove_node(node))
        self.assertEqual(node.value, 5)
        self.assertEqual(items.size(), 0)
        self.assertTrue(items.is_empty())
        check_invariants(self, items)

    def test_values_of_another_type(self) -> None:
        words: CircularList[str] = CircularList()
        words.push_back("beta")
        words.push_front("alpha")
        self.assertEqual(words.forward(), ["alpha", "beta"])
        node = words.find("beta")
        if node is not None:
            self.assertEqual(node.value, "beta")
            self.assertTrue(words.remove_node(node))
        self.assertEqual(words.forward(), ["alpha"])
        self.assertEqual(words.reverse(), ["alpha"])


class EmptyListTest(unittest.TestCase):
    """Every operation on the empty list and on a single value."""

    def test_every_operation_on_the_empty_list(self) -> None:
        items: CircularList[int] = CircularList()
        self.assertEqual(items.size(), 0)
        self.assertTrue(items.is_empty())
        self.assertIsNone(items.front())
        self.assertIsNone(items.back())
        self.assertIsNone(items.pop_front())
        self.assertIsNone(items.pop_back())
        self.assertIsNone(items.find(1))
        self.assertFalse(items.insert_before(1, 2))
        self.assertFalse(items.insert_after(1, 2))
        self.assertFalse(items.remove_value(1))
        self.assertFalse(items.remove_node(Node(1)))
        self.assertEqual(items.forward(), [])
        self.assertEqual(items.reverse(), [])
        items.rotate_left(0)
        items.rotate_left(5)
        items.rotate_left(-3)
        items.clear()
        self.assertEqual(items.size(), 0)
        self.assertTrue(items.is_empty())
        check_invariants(self, items)

    def test_one_value_comes_out_of_both_ends(self) -> None:
        items = build([7])
        self.assertEqual(items.front(), 7)
        self.assertEqual(items.back(), 7)
        self.assertEqual(items.forward(), [7])
        self.assertEqual(items.reverse(), [7])
        items.rotate_left(1)
        items.rotate_left(3)
        self.assertEqual(items.forward(), [7])
        self.assertEqual(items.pop_front(), 7)
        self.assertTrue(items.is_empty())
        check_invariants(self, items)
        items.push_front(8)
        self.assertEqual(items.pop_back(), 8)
        self.assertTrue(items.is_empty())
        check_invariants(self, items)


class RotationTest(unittest.TestCase):
    """Rotation against the model, against single rotations and at multiples."""

    def test_rotation_matches_the_model(self) -> None:
        rng = random.Random(SEED + 2)
        for size in (0, 1, 2, 3, 5, 10, 33):
            values = [rng.randrange(100) for _ in range(size)]
            for k in range(2 * size + 2):
                items = build(values)
                model = ListModel()
                for value in values:
                    model.push_back(value)
                items.rotate_left(k)
                model.rotate_left(k)
                self.assertEqual(items.forward(), model.values)
                self.assertEqual(items.reverse(), list(reversed(model.values)))
                self.assertEqual(items.size(), size)

    def test_rotation_by_k_equals_k_single_rotations(self) -> None:
        rng = random.Random(SEED + 3)
        for size in (0, 1, 2, 4, 17, 64):
            values = [rng.randrange(100) for _ in range(size)]
            for k in range(size + 4):
                many = build(values)
                one = build(values)
                many.rotate_left(k)
                for _ in range(k):
                    one.rotate_left(1)
                self.assertEqual(many.forward(), one.forward())
                self.assertEqual(many.reverse(), one.reverse())

    def test_rotation_by_a_multiple_of_size_changes_nothing(self) -> None:
        for size in (1, 2, 5, 10):
            values = list(range(size))
            items = build(values)
            for k in (0, size, 2 * size, 3 * size):
                items.rotate_left(k)
                self.assertEqual(items.forward(), values)
                self.assertEqual(items.reverse(), list(reversed(values)))

    def test_negative_rotation_moves_to_the_right(self) -> None:
        values = [0, 1, 2, 3, 4]
        for k in (1, 2, 5):
            right = build(values)
            left = build(values)
            right.rotate_left(-k)
            left.rotate_left(len(values) - k % len(values))
            self.assertEqual(right.forward(), left.forward())


class WalksTest(unittest.TestCase):
    """The forward walk and the reverse walk agree after churn."""

    def test_forward_and_reverse_agree(self) -> None:
        rng = random.Random(SEED + 4)
        items: CircularList[int] = CircularList()
        model: list[int] = []
        for _ in range(WALK_OPERATIONS):
            value = rng.randrange(1_000)
            if rng.randrange(2) == 0:
                items.push_back(value)
                model.append(value)
            else:
                items.push_front(value)
                model.insert(0, value)
            if model and rng.randrange(4) == 0:
                if rng.randrange(2) == 0:
                    self.assertEqual(items.pop_front(), model.pop(0))
                else:
                    self.assertEqual(items.pop_back(), model.pop())
        self.assertEqual(items.forward(), model)
        self.assertEqual(items.reverse(), list(reversed(model)))
        self.assertEqual(items.reverse(), items.forward()[::-1])
        self.assertEqual(items.size(), len(model))


class BigListTest(unittest.TestCase):
    """A 100,000-node list is built, walked both ways and cleared."""

    def test_hundred_thousand_nodes_built_and_cleared(self) -> None:
        items: CircularList[int] = CircularList()
        for value in range(BIG_SIZE):
            items.push_back(value)
        self.assertEqual(items.size(), BIG_SIZE)
        self.assertEqual(items.front(), 0)
        self.assertEqual(items.back(), BIG_SIZE - 1)
        expected = list(range(BIG_SIZE))
        self.assertEqual(items.forward(), expected)
        self.assertEqual(items.reverse(), expected[::-1])
        check_invariants(self, items)
        items.clear()
        self.assertEqual(items.size(), 0)
        self.assertTrue(items.is_empty())
        self.assertEqual(items.forward(), [])
        self.assertEqual(items.reverse(), [])
        check_invariants(self, items)


class DemoOutputTest(unittest.TestCase):
    """The demo output, compared byte for byte with tests/expected/ordered.txt."""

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
        self.assertEqual(run_main(dlist_demo.main), expected)


if __name__ == "__main__":
    unittest.main()
