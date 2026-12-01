"""Tests for the chaining and open-addressing hash maps.

Run from the example directory, which puts maps.py on sys.path:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import pathlib
import random
import unittest
from collections import deque
from collections.abc import Callable
from contextlib import redirect_stdout
from typing import Any

import chain_demo
import open_demo
from maps import ChainMap, OpenMap

HERE = pathlib.Path(__file__).resolve().parent

OPERATIONS = 100_000
CHURN_CYCLES = 100_000
CHURN_LIVE = 100


def run_main(main: Callable[[], None]) -> str:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main()
    return buffer.getvalue()


class Shared:
    """Holder class, so unittest does not collect Base on its own."""

    class Base(unittest.TestCase):
        def make(self) -> Any:
            raise NotImplementedError

        def test_empty_map(self) -> None:
            table = self.make()
            self.assertEqual(table.size(), 0)
            self.assertEqual(table.capacity(), 8)
            self.assertIsNone(table.get(42))
            self.assertFalse(table.contains(42))
            self.assertFalse(table.remove(42))
            self.assertEqual(table.size(), 0)
            self.assertEqual(table.capacity(), 8)

        def test_differential_against_dict(self) -> None:
            rng = random.Random(20261130)
            table = self.make()
            model: dict[int, int] = {}
            value = 0
            for _ in range(OPERATIONS):
                key = rng.randrange(-500, 500)
                roll = rng.randrange(10)
                if roll < 5:
                    value += 1
                    table.put(key, value)
                    model[key] = value
                elif roll < 7:
                    # A duplicate update of a key already in the map.
                    if model:
                        existing = next(iter(model))
                        capacity = table.capacity()
                        value += 1
                        table.put(existing, value)
                        model[existing] = value
                        self.assertEqual(table.capacity(), capacity)
                elif roll < 9:
                    self.assertEqual(table.remove(key), key in model)
                    model.pop(key, None)
                else:
                    self.assertEqual(table.get(key), model.get(key))
                self.assertEqual(table.contains(key), key in model)
                self.assertEqual(table.size(), len(model))
                self.assertLessEqual(table.size() * 4, table.capacity() * 3)
            for key, expected in model.items():
                self.assertEqual(table.get(key), expected)

        def test_duplicate_update_keeps_size(self) -> None:
            table = self.make()
            table.put(7, 1)
            capacity = table.capacity()
            for value in range(2, 22):
                table.put(7, value)
            self.assertEqual(table.size(), 1)
            self.assertEqual(table.capacity(), capacity)
            self.assertEqual(table.get(7), 21)
            self.assertTrue(table.contains(7))

        def test_capacity_policy(self) -> None:
            table = self.make()
            capacities = [table.capacity()]
            for key in range(100):
                table.put(key, key)
                if table.capacity() != capacities[-1]:
                    capacities.append(table.capacity())
            self.assertEqual(capacities, [8, 16, 32, 64, 128, 256])
            self.assertEqual(table.size(), 100)

        def test_growth_keeps_every_entry(self) -> None:
            table = self.make()
            for key in range(1000):
                table.put(key, key * 3)
            self.assertEqual(table.size(), 1000)
            self.assertEqual(table.capacity(), 2048)
            for key in range(1000):
                self.assertEqual(table.get(key), key * 3)
                self.assertTrue(table.contains(key))

        def test_forced_collisions(self) -> None:
            # 256 * i hashes to bucket 0 at every capacity up to 256.
            table = self.make()
            keys = [256 * index for index in range(20)]
            for index, key in enumerate(keys):
                table.put(key, index)
            self.assertEqual(table.size(), 20)
            self.assertEqual(table.capacity(), 32)
            for index, key in enumerate(keys):
                self.assertEqual(table.get(key), index)
            for index in range(0, 20, 2):
                self.assertTrue(table.remove(keys[index]))
            self.assertEqual(table.size(), 10)
            for index, key in enumerate(keys):
                if index % 2:
                    self.assertEqual(table.get(key), index)
                else:
                    self.assertIsNone(table.get(key))
                    self.assertFalse(table.contains(key))

        def test_remove_all_then_reinsert(self) -> None:
            table = self.make()
            for key in range(6):
                table.put(key, key)
            for key in range(6):
                self.assertTrue(table.remove(key))
            self.assertEqual(table.size(), 0)
            self.assertEqual(table.capacity(), 8)
            for key in range(6):
                self.assertIsNone(table.get(key))
                self.assertFalse(table.remove(key))
            for key in range(6):
                table.put(key, key * 2)
            self.assertEqual(table.size(), 6)
            for key in range(6):
                self.assertEqual(table.get(key), key * 2)

        def test_churn_forces_tombstone_reuse_and_resizes(self) -> None:
            table = self.make()
            model: dict[int, int] = {}
            insertion_order: deque[int] = deque()
            capacities = [table.capacity()]
            for number in range(CHURN_CYCLES):
                key = 1_000_000 + number
                table.put(key, number)
                model[key] = number
                insertion_order.append(key)
                if len(model) > CHURN_LIVE:
                    oldest = insertion_order.popleft()
                    self.assertTrue(table.remove(oldest))
                    del model[oldest]
                if table.capacity() != capacities[-1]:
                    capacities.append(table.capacity())
                self.assertEqual(table.size(), len(model))
                self.assertLessEqual(table.size() * 4, table.capacity() * 3)
                if number % 1000 == 0:
                    self.assertEqual(table.get(key), number)
                    self.assertIsNone(table.get(2_000_000))
            self.assertEqual(capacities, [8, 16, 32, 64, 128, 256])
            self.assertEqual(len(capacities) - 1, 5)
            self.assertEqual(table.size(), CHURN_LIVE)
            for key, expected in model.items():
                self.assertEqual(table.get(key), expected)


class ChainMapTest(Shared.Base):
    def make(self) -> ChainMap[int, int]:
        return ChainMap()

    def test_string_keys(self) -> None:
        table: ChainMap[str, int] = ChainMap()
        for name, number in (("alice", 1), ("bob", 2), ("carol", 3)):
            table.put(name, number)
        self.assertEqual(table.size(), 3)
        self.assertEqual(table.get("bob"), 2)
        self.assertTrue(table.remove("bob"))
        self.assertIsNone(table.get("bob"))
        self.assertFalse(table.contains("bob"))
        self.assertEqual(table.get("alice"), 1)


class OpenMapTest(Shared.Base):
    def make(self) -> OpenMap[int, int]:
        return OpenMap()

    def test_tombstone_keeps_later_key_findable(self) -> None:
        table: OpenMap[int, int] = OpenMap()
        for key in (3, 11, 19, 4, 12):
            table.put(key, key)
        self.assertEqual(table.size(), 5)
        self.assertEqual(table.capacity(), 8)
        self.assertTrue(table.remove(11))
        self.assertEqual(table.get(19), 19)
        self.assertIsNone(table.get(11))
        table.put(27, 27)
        self.assertEqual(table.size(), 5)
        self.assertEqual(table.capacity(), 8)
        self.assertEqual(table.get(27), 27)
        self.assertEqual(table.get(19), 19)

    def test_tombstones_count_toward_load(self) -> None:
        table: OpenMap[int, int] = OpenMap()
        for key in range(6):
            table.put(key, key)
        for key in range(3):
            self.assertTrue(table.remove(key))
        self.assertEqual(table.tombstones(), 3)
        # 3 live + 3 tombstones + 1 = 7 > 6: rebuilt at the same size first.
        table.put(6, 6)
        self.assertEqual(table.capacity(), 8)
        self.assertEqual(table.tombstones(), 0)
        self.assertEqual(table.size(), 4)
        table.put(7, 7)
        table.put(8, 8)
        self.assertEqual(table.capacity(), 8)
        table.put(9, 9)  # the seventh live entry doubles the table
        self.assertEqual(table.capacity(), 16)
        for key in range(3, 10):
            self.assertEqual(table.get(key), key)
        self.assertIsNone(table.get(0))

    def test_churn_keeps_empty_slots(self) -> None:
        table: OpenMap[int, int] = OpenMap()
        for key in range(5):
            table.put(key, key)
        for key in range(5, 10_005):
            self.assertTrue(table.remove(key - 5))
            table.put(key, key)
            self.assertLessEqual(
                (table.size() + table.tombstones()) * 4, table.capacity() * 3
            )
        self.assertEqual(table.capacity(), 8)
        self.assertEqual(table.size(), 5)
        self.assertIsNone(table.get(0))

    def test_negative_keys(self) -> None:
        table: OpenMap[int, str] = OpenMap()
        for key in (-1, -2, -3, -9, -17):
            table.put(key, f"value-{key}")
        self.assertEqual(table.size(), 5)
        for key in (-1, -2, -3, -9, -17):
            self.assertEqual(table.get(key), f"value-{key}")
        self.assertTrue(table.remove(-9))
        self.assertIsNone(table.get(-9))
        self.assertEqual(table.get(-17), "value--17")


class DemoOutputTest(unittest.TestCase):
    def check(self, main: Callable[[], None], expected_name: str) -> None:
        expected = (HERE / "expected" / expected_name).read_text(encoding="ascii")
        self.assertEqual(run_main(main), expected.replace("\r", ""))

    def test_expected_files_are_ascii_lf(self) -> None:
        for name in ("chaining.txt", "open_addressing.txt"):
            data = (HERE / "expected" / name).read_bytes()
            self.assertTrue(data.isascii())
            self.assertNotIn(b"\r", data)
            self.assertTrue(data.endswith(b"\n"))
            self.assertFalse(data.endswith(b"\n\n"))

    def test_chaining_demo(self) -> None:
        self.check(chain_demo.main, "chaining.txt")

    def test_open_addressing_demo(self) -> None:
        self.check(open_demo.main, "open_addressing.txt")


if __name__ == "__main__":
    unittest.main()
