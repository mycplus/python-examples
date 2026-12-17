"""Tests for the comprehension, iterator, generator and streaming helpers."""

from __future__ import annotations

import itertools
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipelines

NUMS = [1, 2, 3, 4, 5, 6]


class TestComprehensions(unittest.TestCase):
    def test_comprehension_equals_loop(self) -> None:
        self.assertEqual(pipelines.squares_comp(100), pipelines.squares_loop(100))
        self.assertEqual(pipelines.squares_comp(100), [value * value for value in range(100)])

    def test_filtered_comprehension_and_generator_agree(self) -> None:
        expected = [4, 16, 36]
        self.assertEqual([value * value for value in NUMS if value % 2 == 0], expected)
        self.assertEqual(list(pipelines.even_squares(NUMS)), expected)

    def test_dict_and_set_comprehensions(self) -> None:
        self.assertEqual({value: value * value for value in [1, 2, 3]}, {1: 1, 2: 4, 3: 9})
        self.assertEqual({value % 3 for value in range(10)}, {0, 1, 2})

    def test_comprehension_variable_does_not_leak(self) -> None:
        outer = "outer"
        _ = [outer for outer in range(3)]
        self.assertEqual(outer, "outer")


class TestIterators(unittest.TestCase):
    def test_generator_yields_then_stops(self) -> None:
        generator = pipelines.even_squares(NUMS)
        self.assertEqual(next(generator), 4)
        self.assertEqual(next(generator), 16)
        self.assertEqual(next(generator), 36)
        with self.assertRaises(StopIteration):
            next(generator)

    def test_generator_is_single_use(self) -> None:
        generator = (value * value for value in range(5))
        self.assertEqual(list(generator), [0, 1, 4, 9, 16])
        self.assertEqual(list(generator), [])

    def test_fibonacci_with_islice(self) -> None:
        self.assertEqual(list(itertools.islice(pipelines.fib(), 10)), [0, 1, 1, 2, 3, 5, 8, 13, 21, 34])

    def test_countdown_iterator_protocol(self) -> None:
        countdown = pipelines.Countdown(3)
        self.assertIs(iter(countdown), countdown)
        self.assertEqual(list(countdown), [3, 2, 1])
        with self.assertRaises(StopIteration):
            next(countdown)

    def test_yield_from_matches_nested_comprehension(self) -> None:
        nested = [[1, 2], [3], [4, 5]]
        self.assertEqual(list(pipelines.flatten(nested)), [1, 2, 3, 4, 5])
        self.assertEqual(pipelines.flat_comp(nested), [1, 2, 3, 4, 5])


class TestStreaming(unittest.TestCase):
    def test_count_lines_matches_readlines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "small.log"
            with path.open("w", encoding="utf-8") as handle:
                for index in range(100):
                    handle.write(f"{index},{index % 7}\n")
            self.assertEqual(pipelines.count_lines(path), 100)
            self.assertEqual(pipelines.count_lines(path), len(path.read_text(encoding="utf-8").splitlines()))


if __name__ == "__main__":
    unittest.main()
