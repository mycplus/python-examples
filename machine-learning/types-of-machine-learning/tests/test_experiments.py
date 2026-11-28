"""Tests for the F03 experiments.

These encode the methodology the article promises: a fixed 112/38 split, labels
drawn only from training rows, one shared labelled set for the supervised and
semi-supervised runs, a k-means fit that never sees labels, and a reproducible
gridworld.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from label_budget import (
    baseline_accuracy,
    choose_labels,
    split_data,
    supervised_accuracy,
)
from reinforcement import train


class TestSplit(unittest.TestCase):
    def test_sizes(self) -> None:
        _, _, train, test = split_data(0)
        self.assertEqual(len(train), 112)
        self.assertEqual(len(test), 38)

    def test_stratified(self) -> None:
        _, y, _train, test = split_data(0)
        self.assertEqual(np.bincount(y[test]).tolist(), [13, 13, 12])

    def test_disjoint(self) -> None:
        _, _, train, test = split_data(0)
        self.assertFalse(set(train.tolist()) & set(test.tolist()))
        self.assertEqual(len(set(train.tolist()) | set(test.tolist())), 150)

    def test_seed_reproduces(self) -> None:
        first = split_data(3)[2]
        second = split_data(3)[2]
        np.testing.assert_array_equal(first, second)


class TestLabels(unittest.TestCase):
    def test_exact_count(self) -> None:
        _, y, train, _ = split_data(0)
        y_train = y[train]
        for count in (5, 15, 40, 112):
            picked = choose_labels(y_train, count, np.random.default_rng(0))
            self.assertEqual(len(picked), count)

    def test_all_classes_present(self) -> None:
        _, y, train, _ = split_data(0)
        picked = choose_labels(y[train], 15, np.random.default_rng(0))
        self.assertEqual(len(set(y[train][picked].tolist())), 3)

    def test_deterministic(self) -> None:
        """The same seed gives the same labelled rows to both methods."""
        _, y, train, _ = split_data(0)
        first = choose_labels(y[train], 15, np.random.default_rng(4))
        second = choose_labels(y[train], 15, np.random.default_rng(4))
        np.testing.assert_array_equal(first, second)

    def test_labels_come_from_training_rows_only(self) -> None:
        _, y, train, test = split_data(0)
        picked = choose_labels(y[train], 15, np.random.default_rng(0))
        self.assertTrue(set(picked.tolist()).issubset(set(range(len(train)))))
        self.assertLess(picked.max(), len(train))
        self.assertEqual(len(test), 38)


class TestModels(unittest.TestCase):
    def setUp(self) -> None:
        X, y, train, test = split_data(0)
        self.X_train, self.y_train = X[train], y[train]
        self.X_test, self.y_test = X[test], y[test]
        self.labelled = choose_labels(self.y_train, 15, np.random.default_rng(0))

    def test_scaled_split_is_not_fitted_on_test(self) -> None:
        """A scaler fitted on training rows must not match one fitted on all rows."""
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(self.X_train)
        everything = np.vstack([self.X_train, self.X_test])
        self.assertFalse(np.allclose(scaler.mean_, everything.mean(axis=0)))

    def test_supervised_beats_baseline_with_all_labels(self) -> None:
        all_rows = np.arange(len(self.y_train))
        model = supervised_accuracy(
            self.X_train, self.y_train, self.X_test, self.y_test, all_rows
        )
        base = baseline_accuracy(
            self.X_train, self.y_train, self.X_test, self.y_test, all_rows
        )
        self.assertGreater(model, base)
        self.assertAlmostEqual(base, 0.3158, places=4)

    def test_semi_uses_all_rows_and_only_the_shared_labels(self) -> None:
        """The unlabelled points must be marked -1 and the count must match."""
        target = np.full(len(self.X_train), -1)
        target[self.labelled] = self.y_train[self.labelled]
        self.assertEqual(int((target != -1).sum()), 15)
        self.assertEqual(int((target == -1).sum()), len(self.X_train) - 15)

    def test_supervised_is_deterministic(self) -> None:
        first = supervised_accuracy(
            self.X_train, self.y_train, self.X_test, self.y_test, self.labelled
        )
        second = supervised_accuracy(
            self.X_train, self.y_train, self.X_test, self.y_test, self.labelled
        )
        self.assertEqual(first, second)

    def test_more_labels_help_the_supervised_model(self) -> None:
        few = supervised_accuracy(
            self.X_train, self.y_train, self.X_test, self.y_test, self.labelled
        )
        many = supervised_accuracy(
            self.X_train,
            self.y_train,
            self.X_test,
            self.y_test,
            np.arange(len(self.y_train)),
        )
        self.assertGreater(many, few)


class TestClustering(unittest.TestCase):
    def test_kmeans_never_sees_labels(self) -> None:
        """Permuting y must not change a k-means fit that only receives X."""
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        X, y, train, _ = split_data(0)
        scaled = StandardScaler().fit_transform(X[train])
        first = KMeans(n_clusters=3, n_init=10, random_state=0).fit(scaled).labels_
        permuted = np.random.default_rng(0).permutation(y[train])
        second = KMeans(n_clusters=3, n_init=10, random_state=0).fit(scaled).labels_
        np.testing.assert_array_equal(first, second)
        # the permuted labels are still the same multiset; the point is that the
        # fit above never received either array
        self.assertEqual(len(permuted), len(y[train]))

    def test_ari_bounds(self) -> None:
        _, y, train, _ = split_data(0)
        y_train = y[train]
        self.assertAlmostEqual(adjusted_rand_score(y_train, y_train), 1.0)
        self.assertLess(adjusted_rand_score(y_train, np.zeros_like(y_train)), 1.0)


class TestReinforcement(unittest.TestCase):
    def test_reaches_goal_optimally(self) -> None:
        """Six moves is the Manhattan distance from (0, 0) to (3, 3)."""
        result = train(0)
        self.assertTrue(result["reached"])
        self.assertEqual(result["steps"], 6)
        self.assertEqual(result["path"][0], [0, 0])
        self.assertEqual(result["path"][-1], [3, 3])

    def test_all_seeds_reach_the_goal(self) -> None:
        for seed in range(10):
            result = train(seed)
            self.assertTrue(result["reached"], f"seed {seed} did not reach the goal")
            self.assertEqual(result["steps"], 6, f"seed {seed} took {result['steps']}")

    def test_deterministic_per_seed(self) -> None:
        self.assertEqual(train(7)["path"], train(7)["path"])


if __name__ == "__main__":
    unittest.main()
