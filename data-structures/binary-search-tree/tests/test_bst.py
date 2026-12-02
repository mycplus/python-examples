"""Tests for the generic binary search tree in bst.py.

Run from the example directory, which puts bst.py and bst_demo.py on sys.path:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import bisect
import io
import math
import pathlib
import random
import unittest
from collections import deque
from collections.abc import Callable
from contextlib import redirect_stdout

import bst_demo
from bst import BinarySearchTree

HERE = pathlib.Path(__file__).resolve().parent

OPERATIONS = 100_000
CHURN_CYCLES = 100_000
CHURN_LIVE = 100
SEED = 20261130

KEY_LOW = -500
KEY_HIGH = 500


def run_main(main: Callable[[], None]) -> str:
    """Capture everything a demo's main() prints."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main()
    return buffer.getvalue()


class SortedModel:
    """A sorted list that answers every ordered query with bisect.

    ranks are zero-based: rank(key) is the number of keys strictly less than
    key, and select(rank) is the inverse for every stored key.
    """

    def __init__(self) -> None:
        self.keys: list[int] = []

    def insert(self, key: int) -> bool:
        index = bisect.bisect_left(self.keys, key)
        if index < len(self.keys) and self.keys[index] == key:
            return False
        self.keys.insert(index, key)
        return True

    def erase(self, key: int) -> bool:
        index = bisect.bisect_left(self.keys, key)
        if index < len(self.keys) and self.keys[index] == key:
            del self.keys[index]
            return True
        return False

    def contains(self, key: int) -> bool:
        index = bisect.bisect_left(self.keys, key)
        return index < len(self.keys) and self.keys[index] == key

    def size(self) -> int:
        return len(self.keys)

    def min(self) -> int | None:
        return self.keys[0] if self.keys else None

    def max(self) -> int | None:
        return self.keys[-1] if self.keys else None

    def successor(self, key: int) -> int | None:
        index = bisect.bisect_right(self.keys, key)
        return self.keys[index] if index < len(self.keys) else None

    def predecessor(self, key: int) -> int | None:
        index = bisect.bisect_left(self.keys, key) - 1
        return self.keys[index] if index >= 0 else None

    def floor(self, key: int) -> int | None:
        index = bisect.bisect_right(self.keys, key) - 1
        return self.keys[index] if index >= 0 else None

    def ceiling(self, key: int) -> int | None:
        index = bisect.bisect_left(self.keys, key)
        return self.keys[index] if index < len(self.keys) else None

    def rank(self, key: int) -> int:
        return bisect.bisect_left(self.keys, key)

    def select(self, k: int) -> int | None:
        if 0 <= k < len(self.keys):
            return self.keys[k]
        return None

    def in_order(self) -> list[int]:
        return list(self.keys)


class EmptyTreeTest(unittest.TestCase):
    def test_size_and_height(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        self.assertEqual(tree.size(), 0)
        self.assertEqual(tree.height(), -1)
        self.assertEqual(tree.in_order(), [])

    def test_every_lookup_is_absent(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        self.assertFalse(tree.contains(42))
        self.assertFalse(tree.erase(42))
        self.assertIsNone(tree.min())
        self.assertIsNone(tree.max())
        self.assertIsNone(tree.successor(42))
        self.assertIsNone(tree.predecessor(42))
        self.assertIsNone(tree.floor(42))
        self.assertIsNone(tree.ceiling(42))
        self.assertEqual(tree.rank(42), 0)
        for k in (-1, 0, 1):
            self.assertIsNone(tree.select(k))
        self.assertEqual(tree.size(), 0)

    def test_one_node_height_is_zero(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        self.assertTrue(tree.insert(7))
        self.assertEqual(tree.size(), 1)
        self.assertEqual(tree.height(), 0)
        self.assertEqual(tree.min(), 7)
        self.assertEqual(tree.max(), 7)
        self.assertEqual(tree.rank(7), 0)
        self.assertEqual(tree.select(0), 7)


class DemoContractTest(unittest.TestCase):
    """The values the article's ordered output promises."""

    def build(self) -> BinarySearchTree[int]:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in (50, 30, 70, 20, 40, 60, 80, 25):
            self.assertTrue(tree.insert(key))
        return tree

    def test_size_height_and_min_max(self) -> None:
        tree = self.build()
        self.assertEqual(tree.size(), 8)
        self.assertEqual(tree.height(), 3)
        self.assertEqual(tree.min(), 20)
        self.assertEqual(tree.max(), 80)

    def test_contains_floor_and_ceiling(self) -> None:
        tree = self.build()
        self.assertTrue(tree.contains(40))
        self.assertFalse(tree.contains(45))
        self.assertEqual(tree.floor(45), 40)
        self.assertEqual(tree.ceiling(45), 50)

    def test_rank_and_select_are_inverse(self) -> None:
        tree = self.build()
        keys = tree.in_order()
        self.assertEqual(keys, [20, 25, 30, 40, 50, 60, 70, 80])
        self.assertEqual(tree.rank(40), 3)
        self.assertEqual(tree.select(3), 40)
        for index, key in enumerate(keys):
            self.assertEqual(tree.rank(key), index)
            self.assertEqual(tree.select(index), key)

    def test_successor_and_predecessor(self) -> None:
        tree = self.build()
        self.assertEqual(tree.successor(40), 50)
        self.assertEqual(tree.predecessor(40), 30)
        self.assertIsNone(tree.successor(80))
        self.assertIsNone(tree.predecessor(20))

    def test_duplicate_insert_changes_nothing(self) -> None:
        tree = self.build()
        self.assertFalse(tree.insert(40))
        self.assertFalse(tree.insert(20))
        self.assertFalse(tree.insert(80))
        self.assertEqual(tree.size(), 8)
        self.assertEqual(tree.height(), 3)
        self.assertEqual(tree.in_order(), [20, 25, 30, 40, 50, 60, 70, 80])


class DeleteCaseTest(unittest.TestCase):
    def test_leaf(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in (50, 30, 70, 20, 40, 60, 80):
            tree.insert(key)
        self.assertTrue(tree.erase(20))
        self.assertFalse(tree.contains(20))
        self.assertEqual(tree.in_order(), [30, 40, 50, 60, 70, 80])
        self.assertEqual(tree.size(), 6)

    def test_one_child(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in (50, 30, 20, 25):
            tree.insert(key)
        self.assertTrue(tree.erase(20))
        self.assertEqual(tree.in_order(), [25, 30, 50])
        self.assertEqual(tree.min(), 25)
        self.assertEqual(tree.size(), 3)

    def test_two_children_uses_the_in_order_successor(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in (50, 30, 70, 20, 40, 60, 80):
            tree.insert(key)
        self.assertTrue(tree.erase(50))
        self.assertFalse(tree.contains(50))
        self.assertEqual(tree.in_order(), [20, 30, 40, 60, 70, 80])
        self.assertEqual(tree.min(), 20)
        self.assertEqual(tree.max(), 80)
        self.assertEqual(tree.rank(60), 3)
        self.assertEqual(tree.select(3), 60)

    def test_erase_absent_key(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in (1, 2, 3):
            tree.insert(key)
        self.assertFalse(tree.erase(0))
        self.assertFalse(tree.erase(4))
        self.assertEqual(tree.in_order(), [1, 2, 3])

    def test_erase_everything_empties_the_tree(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        keys = [5, 2, 8, 1, 3, 7, 9, 4, 6]
        for key in keys:
            tree.insert(key)
        for key in keys:
            self.assertTrue(tree.erase(key))
        self.assertEqual(tree.size(), 0)
        self.assertEqual(tree.height(), -1)
        self.assertEqual(tree.in_order(), [])
        self.assertIsNone(tree.min())
        self.assertIsNone(tree.max())


class BoundaryTest(unittest.TestCase):
    def test_rank_and_select_boundaries(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in (10, 20, 30, 40, 50):
            tree.insert(key)
        self.assertEqual(tree.rank(5), 0)
        self.assertEqual(tree.rank(55), 5)
        self.assertEqual(tree.rank(10), 0)
        self.assertEqual(tree.rank(50), 4)
        self.assertEqual(tree.select(0), 10)
        self.assertEqual(tree.select(4), 50)
        self.assertIsNone(tree.select(-1))
        self.assertIsNone(tree.select(5))
        self.assertIsNone(tree.select(100))

    def test_lookup_boundaries(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in (10, 20, 30):
            tree.insert(key)
        self.assertIsNone(tree.floor(9))
        self.assertIsNone(tree.ceiling(31))
        self.assertEqual(tree.floor(10), 10)
        self.assertEqual(tree.ceiling(30), 30)
        self.assertEqual(tree.floor(29), 20)
        self.assertEqual(tree.ceiling(11), 20)

    def test_large_keys(self) -> None:
        smallest = -(2**63)
        largest = 2**63 - 1
        huge = 10**30
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in (huge, smallest, largest, 0):
            self.assertTrue(tree.insert(key))
        self.assertEqual(tree.min(), smallest)
        self.assertEqual(tree.max(), huge)
        self.assertEqual(tree.in_order(), [smallest, 0, largest, huge])
        self.assertEqual(tree.rank(largest), 2)
        self.assertEqual(tree.select(2), largest)
        self.assertIsNone(tree.successor(huge))
        self.assertIsNone(tree.predecessor(smallest))


class GenericKeyTest(unittest.TestCase):
    def test_string_keys(self) -> None:
        tree: BinarySearchTree[str] = BinarySearchTree()
        for name in ("carol", "alice", "bob", "dave"):
            self.assertTrue(tree.insert(name))
        self.assertFalse(tree.insert("bob"))
        self.assertEqual(tree.in_order(), ["alice", "bob", "carol", "dave"])
        self.assertEqual(tree.min(), "alice")
        self.assertEqual(tree.max(), "dave")
        self.assertEqual(tree.floor("bz"), "bob")
        self.assertEqual(tree.ceiling("bz"), "carol")
        self.assertEqual(tree.rank("carol"), 2)
        self.assertEqual(tree.select(2), "carol")
        self.assertEqual(tree.successor("carol"), "dave")
        self.assertEqual(tree.predecessor("carol"), "bob")
        self.assertTrue(tree.erase("bob"))
        self.assertEqual(tree.in_order(), ["alice", "carol", "dave"])

    def test_none_key_is_rejected(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        with self.assertRaises(TypeError):
            tree.insert(None)  # type: ignore[arg-type]
        self.assertEqual(tree.size(), 0)

    def test_in_order_returns_a_new_list(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in (2, 1, 3):
            tree.insert(key)
        keys = tree.in_order()
        keys.append(99)
        keys[0] = 42
        self.assertEqual(tree.in_order(), [1, 2, 3])


class DifferentialTest(unittest.TestCase):
    def check_augmentation(self, tree: BinarySearchTree[int], model: SortedModel) -> None:
        """Cross-check subtree sizes through rank and select on every key."""
        keys = model.in_order()
        self.assertEqual(tree.in_order(), keys)
        for index, key in enumerate(keys):
            self.assertEqual(tree.rank(key), index)
            self.assertEqual(tree.select(index), key)
        self.assertIsNone(tree.select(-1))
        self.assertIsNone(tree.select(len(keys)))

    def test_100000_mixed_operations_against_sorted_list(self) -> None:
        rng = random.Random(SEED)
        tree: BinarySearchTree[int] = BinarySearchTree()
        model = SortedModel()
        for step in range(OPERATIONS):
            key = rng.randrange(KEY_LOW, KEY_HIGH + 1)
            roll = rng.randrange(10)
            if roll < 4:
                self.assertEqual(tree.insert(key), model.insert(key))
            elif roll < 7:
                self.assertEqual(tree.erase(key), model.erase(key))
            else:
                self.assertEqual(tree.contains(key), model.contains(key))
            self.assertEqual(tree.size(), model.size())
            slot = step % 8
            if slot == 0:
                self.assertEqual(tree.min(), model.min())
                self.assertEqual(tree.max(), model.max())
            elif slot == 1:
                self.assertEqual(tree.successor(key), model.successor(key))
                self.assertEqual(tree.predecessor(key), model.predecessor(key))
            elif slot == 2:
                self.assertEqual(tree.floor(key), model.floor(key))
                self.assertEqual(tree.ceiling(key), model.ceiling(key))
            elif slot == 3:
                rank = model.rank(key)
                self.assertEqual(tree.rank(key), rank)
                self.assertEqual(tree.select(rank), model.ceiling(key))
            elif slot == 4:
                self.assertEqual(tree.in_order(), model.in_order())
            elif slot == 5:
                self.check_height(tree)
            if step % 1000 == 0:
                self.check_augmentation(tree, model)
        self.check_augmentation(tree, model)

    def check_height(self, tree: BinarySearchTree[int]) -> None:
        """Check the height against the bounds a binary tree of this size has."""
        size = tree.size()
        height = tree.height()
        if size == 0:
            self.assertEqual(height, -1)
            return
        self.assertGreaterEqual(height, 0)
        self.assertLessEqual(height, size - 1)
        self.assertGreaterEqual(height, math.ceil(math.log2(size + 1)) - 1)

    def test_100000_churn_cycles(self) -> None:
        rng = random.Random(SEED + 1)
        tree: BinarySearchTree[int] = BinarySearchTree()
        model = SortedModel()
        live: deque[int] = deque()
        for cycle in range(CHURN_CYCLES):
            key = rng.randrange(-(10**9), 10**9)
            if tree.insert(key):
                self.assertTrue(model.insert(key))
                live.append(key)
            if len(live) > CHURN_LIVE:
                oldest = live.popleft()
                self.assertTrue(tree.erase(oldest))
                self.assertTrue(model.erase(oldest))
            self.assertEqual(tree.size(), len(live))
            self.assertEqual(tree.size(), model.size())
            if cycle % 1000 == 0:
                self.assertEqual(tree.min(), min(live))
                self.assertEqual(tree.max(), max(live))
                self.assertEqual(tree.in_order(), model.in_order())
                middle = len(model.keys) // 2
                self.assertEqual(tree.select(middle), model.select(middle))
                self.assertEqual(tree.rank(model.keys[middle]), middle)
        self.check_augmentation(tree, model)


class SortedInputTest(unittest.TestCase):
    """Sorted input builds a chain; every operation must still work without recursion."""

    KEYS = 5_000  # five times the default recursion limit of 1,000

    def test_ascending_chain(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in range(self.KEYS):
            self.assertTrue(tree.insert(key))
        self.assertEqual(tree.size(), self.KEYS)
        self.assertEqual(tree.height(), self.KEYS - 1)
        self.assertEqual(tree.in_order(), list(range(self.KEYS)))
        self.assertEqual(tree.rank(self.KEYS - 1), self.KEYS - 1)
        self.assertEqual(tree.select(self.KEYS - 1), self.KEYS - 1)
        for key in range(0, self.KEYS, 2):
            self.assertTrue(tree.erase(key))
        self.assertEqual(tree.in_order(), list(range(1, self.KEYS, 2)))
        self.assertEqual(tree.size(), self.KEYS // 2)

    def test_descending_chain_erased_from_the_deep_end(self) -> None:
        tree: BinarySearchTree[int] = BinarySearchTree()
        for key in reversed(range(self.KEYS)):
            tree.insert(key)
        self.assertEqual(tree.height(), self.KEYS - 1)
        for key in range(self.KEYS):
            self.assertTrue(tree.erase(key))
        self.assertEqual(tree.size(), 0)
        self.assertEqual(tree.height(), -1)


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
        self.assertEqual(run_main(bst_demo.main), expected)


if __name__ == "__main__":
    unittest.main()
