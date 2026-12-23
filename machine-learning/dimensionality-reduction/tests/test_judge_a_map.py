"""Tests for judge_a_map.py. t-SNE differs slightly between machines, so its checks use bounds."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import judge_a_map as judge


class TestScores(unittest.TestCase):
    def test_neighbours_kept_on_a_line(self) -> None:
        X = np.array([[0.0], [1.0], [3.0], [6.0], [10.0], [15.0]])
        Z = np.array([[0.0], [1.0], [3.0], [2.0], [4.0], [5.0]])
        np.testing.assert_array_equal(judge.neighbours_kept(X, X, 1), np.ones(6))
        self.assertAlmostEqual(judge.neighbours_kept(X, Z, 1).mean(), 0.5)

    def test_houses_by_hand(self) -> None:
        h = judge.houses()
        self.assertEqual(h["nearest_on_road"], [2, 1, 2, 3, 4, 5])
        self.assertEqual(h["nearest_on_map"], [2, 1, 4, 3, 3, 5])
        self.assertEqual((h["trust"], h["continuity"], h["kept"]), (0.8333, 0.8333, 0.6667))   # 1 - 2 * 4 / 48, and 4 of 6

    def test_distance_agreement(self) -> None:
        X = np.random.default_rng(0).normal(size=(50, 3))
        self.assertAlmostEqual(judge.distance_agreement(X, 5 * X + 2), 1.0)

    def test_random_scatter_keeps_what_chance_predicts(self) -> None:
        rng = np.random.default_rng(0)
        X, Z = rng.normal(size=(1000, 5)), rng.normal(size=(1000, 2))
        self.assertAlmostEqual(judge.neighbours_kept(X, Z).mean(), 10 / 999, delta=0.005)

    def test_pca_scores_high_and_keeps_few(self) -> None:
        X, _ = load_digits(return_X_y=True)
        row = judge.scores(X, PCA(2, svd_solver="full").fit_transform(X))
        self.assertEqual(row["trust"], 0.83)
        self.assertLess(row["kept"], 0.13)


class TestTsne(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.X, _ = load_digits(return_X_y=True)
        cls.X = cls.X[:600]
        cls.Z = judge.tsne(cls.X)

    def test_pca_start_hardly_uses_the_seed(self) -> None:
        self.assertLess(np.abs(self.Z - judge.tsne(self.X, random_state=7)).mean(), 1)

    def test_random_start_uses_the_seed(self) -> None:
        self.assertGreater(np.abs(judge.tsne(self.X, init="random", random_state=1) - judge.tsne(self.X, init="random", random_state=2)).mean(), 5)

    def test_moving_islands_keeps_trust_and_breaks_distances(self) -> None:
        group = (self.Z[:, 0] > np.median(self.Z[:, 0])).astype(int) + 2 * (self.Z[:, 1] > np.median(self.Z[:, 1])).astype(int)
        moved = judge.move_islands(self.Z, group, seed=1)
        for g in range(4):
            before, after = self.Z[group == g], moved[group == g]
            self.assertAlmostEqual(np.linalg.norm(before[0] - before[-1]), np.linalg.norm(after[0] - after[-1]), places=2)
        self.assertGreater(trustworthiness(self.X, moved, n_neighbors=10), 0.9)

    def test_noise_scores_above_a_half(self) -> None:
        row = judge.pure_noise(n=400)["t-SNE"]
        self.assertGreater(row["trust"], 0.6)
        self.assertLess(row["trust"], 0.9)


if __name__ == "__main__":
    unittest.main()
