"""Tests for dbscan_in_use.py and quick_start.py, with few draws so that CI stays quick."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dbscan_in_use as use
import dbscan_lab as lab
import quick_start


class TestInUse(unittest.TestCase):
    def test_k_distance_counts_the_point_itself(self) -> None:
        X, _ = make_moons(300, noise=0.05, random_state=0)
        others = NearestNeighbors(n_neighbors=7).fit(X).kneighbors()[0][:, -1]   # without X: other points only
        np.testing.assert_allclose(np.sort(others).round(4), lab.k_distance(X, 8)["sorted_distances"])

    def test_k_distance_is_the_core_threshold(self) -> None:
        X, _ = make_moons(300, noise=0.05, random_state=0)
        eps = lab.k_distance(X, 8)["eps"]
        self.assertEqual(lab.dbscan(X, eps + 1e-9, 8)["core_count"], 280)

    def test_placed_correctly(self) -> None:
        truth = np.array([0, 0, 1, 1])
        self.assertEqual(use.placed_correctly(truth, np.array([5, 5, 2, 2])), 1.0)
        self.assertEqual(use.placed_correctly(truth, np.array([0, 0, -1, -1])), 0.5)
        self.assertEqual(use.placed_correctly(truth, np.array([0, 0, 0, 0])), 0.5)
        self.assertEqual(use.placed_correctly(truth, np.full(4, -1)), 0.0)

    def test_a_little_above_the_knee_is_safer(self) -> None:
        rows = use.knee_draws(draws=10, factors=(1.0, 1.25), sizes=(300,))
        for row in rows.values():
            self.assertGreater(row["good_share_by_factor"]["1.25"], row["good_share_by_factor"]["1.0"])

    def test_one_eps_cannot_place_three_uneven_groups(self) -> None:
        rows = use.uneven_density(draws=2)
        self.assertGreater(rows["DBSCAN, best eps by ARI"]["ari"], 0.98)
        self.assertLess(rows["DBSCAN, best eps by placement"]["placed"], 0.75)
        self.assertGreater(rows["HDBSCAN"]["placed"], 0.98)

    def test_hdbscan_finds_groups_in_even_noise(self) -> None:
        rows = use.no_structure(draws=3)["even square, 1000"]
        self.assertGreater(rows["HDBSCAN"]["clusters"], 3)
        self.assertLess(rows["DBSCAN"]["clusters"], 3)

    def test_stray_points(self) -> None:
        row = use.stray_points(draws=5)["DBSCAN"]
        self.assertGreater(row["flagged_that_are_stray"], 0.9)
        self.assertLess(row["stray_found"], 0.95)

    def test_extra_columns_hurt(self) -> None:
        rows = use.extra_columns(draws=2, extra=(0, 5))
        self.assertGreater(rows["0"]["dbscan_best_possible_ari"], 0.98)
        self.assertLess(rows["5"]["dbscan_best_possible_ari"], 0.6)

    def test_row_order_moves_only_border_points(self) -> None:
        row = use.row_order(draws=40)
        self.assertEqual((row["core_grouping_same"], row["noise_same"]), (40, 40))

    def test_new_points(self) -> None:
        self.assertGreater(use.new_points(draws=3)["placed_correctly"], 0.95)

    def test_quick_start_knee_matches_the_lab(self) -> None:
        X, _ = make_moons(300, noise=0.05, random_state=1)
        self.assertEqual(quick_start.knee_eps(X, 8), lab.k_distance(X, 8)["eps"])


if __name__ == "__main__":
    unittest.main()
