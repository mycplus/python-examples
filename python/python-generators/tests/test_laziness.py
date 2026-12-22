"""Tests for the log pipeline, the file readers and the traps."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import laziness


class TestPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.log = Path(self.folder.name) / "requests.log"
        laziness.write_log(self.log, 20_000)

    def test_three_styles_agree(self) -> None:
        expected = (400, sum(index % 97 for index in range(0, 20_000, 50)))
        for style in (laziness.slow_errors_lists, laziness.slow_errors_generators, laziness.slow_errors_loop):
            self.assertEqual(style(self.log), expected)

    def test_generator_memory_does_not_follow_the_file(self) -> None:
        peaks = laziness.peak_by_size(Path(self.folder.name))
        self.assertGreater(peaks["1000000"]["lists"], 50 * peaks["10000"]["lists"])
        self.assertLess(peaks["1000000"]["generators"], 2 * peaks["100000"]["generators"])
        self.assertLess(peaks["1000000"]["generators"], 1000)

    def test_line_counts_agree_on_plain_text(self) -> None:
        self.assertEqual(laziness.count_with_readlines(self.log), 20_000)
        self.assertEqual(laziness.count_with_splitlines(self.log), 20_000)


class TestTraps(unittest.TestCase):
    def test_traps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = laziness.traps(Path(tmp))
        self.assertEqual(result["shares_of_list"], [0.25, 0.25, 0.5])
        self.assertEqual(result["shares_of_generator"], [])
        self.assertEqual(result["shares_fixed_of_generator"], [0.25, 0.25, 0.5])
        self.assertIn("closed file", result["file_closed_too_early"])
        self.assertEqual(result["in_consumes"], [True, False, []])
        self.assertEqual(result["odd_file_lines"], {"iteration": 2, "splitlines": 5})
        self.assertEqual(result["inputs_examined_for_first_ten"], 19)

    def test_sizes(self) -> None:
        result = laziness.sizes()
        self.assertGreater(result["tracemalloc_list_mb"], 4 * result["getsizeof_list"] / 1e6)
        self.assertGreater(result["tee_after_one_copy_is_read_mb"], 30)
        self.assertEqual(result["tee_second_copy_still_has"], 0)


if __name__ == "__main__":
    unittest.main()
