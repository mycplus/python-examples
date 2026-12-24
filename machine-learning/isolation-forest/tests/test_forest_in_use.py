"""Tests for forest_in_use.py, with few seeds so that CI stays quick."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import forest_in_use as use
import iso_lab as lab


class TestInUse(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train, cls.X, cls.y, cls.types = use.benchmark()

    def test_exact_depths_agree_with_simulated_trees(self) -> None:
        exact = use.expected_depths((0, 1, 2, 3, 4, 100))
        rng = np.random.default_rng(0)

        def cuts(points, target):
            n = 0
            while len(points) > 1:
                c = rng.uniform(points.min(), points.max())
                points = points[points <= c] if target <= c else points[points > c]
                n += 1
            return n

        points = np.array([0, 1, 2, 3, 4, 100.0])
        for target, value in ((2.0, exact[2]), (100.0, exact[5])):
            self.assertAlmostEqual(np.mean([cuts(points, target) for _ in range(4000)]), value, delta=0.08)

    def test_outlier_depth_is_far_below_the_constant(self) -> None:
        self.assertLess(use.expected_depths((0, 1, 2, 3, 4, 100))[5], lab.c_exact(6) / 2)

    def test_default_threshold_flags_many_normal_rows(self) -> None:
        rows = use.threshold(self.train, self.X, self.y)
        self.assertGreater(rows["auto"]["training_rows_flagged"], 0.15)
        self.assertAlmostEqual(rows["0.01"]["training_rows_flagged"], 0.01, places=3)

    def test_empty_corner_is_missed(self) -> None:
        rows = use.empty_corners(seeds=2)
        self.assertEqual(rows["empty corner (0, 0)"]["flagged_at_1_percent"], "0 of 2")
        self.assertEqual(rows["outside (-5, -5)"]["flagged_at_1_percent"], "2 of 2")
        self.assertGreater(rows["empty corner (0, 0)"]["distance_to_10_nearest"], rows["between the groups (5, 5)"]["distance_to_10_nearest"])

    def test_far_points_get_the_same_score(self) -> None:
        rows = use.far_points(self.train)
        self.assertEqual(rows["10"], rows["1000"])

    def test_small_samples_find_a_clump(self) -> None:
        rows = use.clump(sizes=(64, 4096), seeds=2)
        self.assertGreater(rows["64"], 0.9)
        self.assertLess(rows["4096"], 0.5)
        self.assertLess(rows["neighbours"], 0.1)

    def test_more_trees_agree_better(self) -> None:
        rows = use.seed_agreement(self.train, trees=(10, 300))
        self.assertGreater(rows["300"], rows["10"] + 0.2)

    def test_units_do_not_matter(self) -> None:
        rows = use.scaling(self.train, self.X)
        self.assertGreaterEqual(rows["top_50_kept_after_new_units"], 48)
        self.assertLess(rows["top_50_kept_after_exponential"], 45)


if __name__ == "__main__":
    unittest.main()
