"""Tests for metrics_in_use.py, with few draws so that CI stays quick."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metrics_in_use as use
import quick_start


class TestInUse(unittest.TestCase):
    def test_silhouette_always_picks_something(self) -> None:
        rows = use.choosing_k(draws=2)
        self.assertEqual(rows["5 clear groups"]["silhouette_picks"], {"5": 2})
        self.assertNotIn("2", rows["2 moons"]["silhouette_picks"])
        self.assertNotIn("3", rows["1 large and 2 small groups"]["silhouette_picks"])
        self.assertGreater(rows["no groups, even square"]["best_silhouette_mean"], 0.35)

    def test_baseline_separates_groups_from_none(self) -> None:
        clear, square = use.MAKERS["5 overlapping groups"](1), use.even_square(1)
        self.assertGreater(use.silhouette_score(clear, use.kmeans(clear, 5)), use.random_baseline(clear, 5, draws=5).max())
        self.assertLess(use.silhouette_score(square, use.kmeans(square, 4)), 0.45)

    def test_plain_box_is_fooled_by_correlated_columns(self) -> None:
        X = use.correlated_cloud(1)
        score = use.silhouette_score(X, use.kmeans(X, 3))
        self.assertGreater(score, use.random_baseline(X, 3, draws=5, aligned=False).max())
        self.assertLess(score, use.random_baseline(X, 3, draws=5).max())

    def test_moons_reward_the_wrong_split(self) -> None:
        rows = use.moons_split()
        self.assertGreater(rows["kmeans"]["silhouette"], rows["dbscan"]["silhouette"])
        self.assertEqual((rows["dbscan"]["ari"], rows["dbscan"]["clusters"]), (1.0, 2))

    def test_scaling_reverses_the_ranking(self) -> None:
        rows = use.scaling()
        self.assertGreater(rows["raw"]["3"]["silhouette"], rows["standardised"]["3"]["silhouette"])
        self.assertGreater(rows["standardised"]["3"]["ari"], rows["raw"]["3"]["ari"] + 0.4)

    def test_noise_label_lowers_the_score(self) -> None:
        row = use.noise_label(draws=3)
        self.assertGreater(row["silhouette_without_noise"], row["silhouette_with_noise_as_cluster"] + 0.1)

    def test_only_adjusted_scores_stay_at_zero(self) -> None:
        row = use.chance(draws=100, ks=(50,))["50"]
        self.assertGreater(row["nmi"], 0.1)
        self.assertLess(abs(row["ami"]), 0.01)
        self.assertLess(abs(row["ari"]), 0.01)

    def test_kinds_of_error(self) -> None:
        rows = use.kinds_of_error()
        self.assertGreater(rows["a small group merged into the large one"]["ari"], rows["the large group cut in half"]["ari"])
        self.assertEqual(rows["everything in one cluster"], {"ari": 0.0, "ami": 0.0, "purity": 0.9})

    def test_true_uneven_groups_do_not_win(self) -> None:
        row = use.uneven_groups(draws=3)
        self.assertGreater(row["silhouette_kmeans_2"], row["silhouette_of_true_groups"])

    def test_quick_start_baseline(self) -> None:
        X = np.random.default_rng(0).uniform(size=(200, 2))
        self.assertGreater(quick_start.baseline(X, 4, draws=3), 0.35)


if __name__ == "__main__":
    unittest.main()
