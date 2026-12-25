"""Tests for tree_in_use.py, with few draws so that CI stays quick."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tree_in_use as use


class TestTreeInUse(unittest.TestCase):
    def test_noise_breaks_single_linkage(self) -> None:
        X, y = use.DATA["2 clean moons"](1)
        self.assertEqual(use.score(y, X, "single"), 1.0)
        X, y = use.DATA["2 noisy moons"](1)
        self.assertLess(use.score(y, X, "single"), 0.1)
        self.assertGreater(use.score(y, X, "ward"), 0.05)

    def test_row_order_decides_ties(self) -> None:
        rows = use.row_order()
        self.assertEqual((len(rows["single"]), len(rows["ward"])), (1, 1))
        self.assertEqual((len(rows["average"]), len(rows["complete"])), (2, 2))
        self.assertEqual(sum(rows["average"].values()), 120)

    def test_largest_gap(self) -> None:
        tree = np.zeros((9, 4))
        tree[:, 2] = [1, 1, 1, 1, 1, 1, 1, 8, 9]
        self.assertEqual(use.largest_gap(tree), 3)

    def test_gap_rule_finds_groups_that_do_not_exist(self) -> None:
        X, _ = use.DATA["no groups"](0)
        self.assertGreaterEqual(use.largest_gap(use.linkage(X, "ward")), 2)

    def test_ward_on_digits(self) -> None:
        rows = use.digits()
        self.assertGreater(rows["images"]["ward"], rows["images"]["kmeans"])
        self.assertIn([0], rows["tree of average images"]["four groups"])

    def test_scaling_helps_ward(self) -> None:
        rows = use.wine()
        self.assertGreater(rows["standardised"]["ward"]["ari"], rows["raw"]["ward"]["ari"] + 0.3)
        self.assertGreater(rows["standardised"]["average"]["sizes"][0], 170)

    def test_repeated_columns_are_grouped(self) -> None:
        rows = use.repeated_columns(limits=(0.1,))
        self.assertEqual(rows["distance 0.1"]["columns"], 21)
        self.assertGreater(rows["distance 0.1"]["accuracy"], 0.96)

    def test_two_steps(self) -> None:
        self.assertGreater(use.two_steps(rows=5000, draws=1)["two_steps"], 0.8)


if __name__ == "__main__":
    unittest.main()
