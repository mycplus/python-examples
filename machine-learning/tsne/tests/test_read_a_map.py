"""Tests for read_a_map.py. Small samples and wide limits, because t-SNE differs slightly between machines."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import read_a_map as read


class TestReadAMap(unittest.TestCase):
    def test_similarity_curves(self) -> None:
        rows = read.kernels()
        self.assertEqual(rows["1"]["map"], 0.5)
        self.assertGreater(rows["3"]["map"] / rows["3"]["bell"], 500)

    def test_width_of_a_group_is_lost(self) -> None:
        row = read.group_sizes(seeds=1)["10 times wider"]
        self.assertGreater(row["in_the_data"], 9)
        self.assertAlmostEqual(row["on_the_map"], 1, delta=0.15)

    def test_number_of_rows_is_visible(self) -> None:
        row = read.group_sizes(seeds=1)["4 times as many rows"]
        self.assertAlmostEqual(row["in_the_data"], 1, delta=0.15)
        self.assertGreater(row["on_the_map"], 1.8)

    def test_gap_five_times_as_large_looks_the_same(self) -> None:
        row = read.gaps(seeds=1)["30"]
        self.assertLess(row["on_the_map"], 1.5)

    def test_low_perplexity_makes_islands(self) -> None:
        rows = read.no_groups(perplexities=(5, 30), columns=(2,), seeds=1)["2 columns"]
        self.assertGreater(rows["5"][0], 30)
        self.assertLessEqual(rows["30"][0], 3)

    def test_scaling_matters(self) -> None:
        rows = read.scaling()
        self.assertGreater(rows["standardised"], rows["raw"] + 0.15)

    def test_neighbours_kept(self) -> None:
        X = np.random.default_rng(0).normal(size=(60, 3))
        self.assertEqual(read.neighbours_kept(X, X * 2), 1.0)


if __name__ == "__main__":
    unittest.main()
