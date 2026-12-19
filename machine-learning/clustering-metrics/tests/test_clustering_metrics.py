"""Tests for the clustering metrics, the four-point hand table and the four experiments."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.datasets import load_digits, make_blobs, make_circles, make_moons
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cluster_metrics as cm

X_HAND = np.array([[0.0, 0.0], [2.0, 0.0], [8.0, 0.0], [10.0, 0.0]])
TRUE_HAND = np.array([0, 0, 1, 1])


class TestHand(unittest.TestCase):
    def test_hand_table(self) -> None:
        expected = {
            (0, 0, 1, 1): (0.746, 0.25, 1.0, 1.0),
            (0, 0, 0, 1): (0.0714, 0.4667, 0.0, 0.3437),
            (0, 1, 0, 1): (-0.375, 4.0, -0.5, 0.0),
        }
        for pred, values in expected.items():
            pred_array = np.array(pred)
            got = (
                round(cm.silhouette(X_HAND, pred_array), 4),
                round(cm.davies_bouldin(X_HAND, pred_array), 4),
                round(cm.adjusted_rand(TRUE_HAND, pred_array), 4),
                round(cm.normalized_mutual_info(TRUE_HAND, pred_array), 4),
            )
            self.assertEqual(got, values)

    def test_hand_matches_sklearn(self) -> None:
        for pred in ([0, 0, 1, 1], [0, 0, 0, 1], [0, 1, 0, 1]):
            pred_array = np.array(pred)
            self.assertAlmostEqual(cm.silhouette(X_HAND, pred_array), float(silhouette_score(X_HAND, pred_array)), places=12)
            self.assertAlmostEqual(cm.davies_bouldin(X_HAND, pred_array), float(davies_bouldin_score(X_HAND, pred_array)), places=12)
            self.assertAlmostEqual(cm.adjusted_rand(TRUE_HAND, pred_array), float(adjusted_rand_score(TRUE_HAND, pred_array)), places=12)
            self.assertAlmostEqual(
                cm.normalized_mutual_info(TRUE_HAND, pred_array),
                float(normalized_mutual_info_score(TRUE_HAND, pred_array)),
                places=12,
            )


class TestProperties(unittest.TestCase):
    def test_identities(self) -> None:
        self.assertEqual(cm.adjusted_rand([0, 0, 1, 1], [0, 0, 1, 1]), 1.0)
        self.assertAlmostEqual(cm.adjusted_rand([0, 0, 1, 1], [0, 1, 0, 1]), -0.5, places=12)
        self.assertEqual(cm.adjusted_rand([0, 0, 1, 1], [5, 5, 5, 5]), 0.0)
        self.assertEqual(cm.normalized_mutual_info([0, 0, 1, 1], [5, 5, 5, 5]), 0.0)
        self.assertEqual(cm.normalized_mutual_info([0, 0, 1, 1], [0, 1, 0, 1]), 0.0)

    def test_label_permutation_invariance(self) -> None:
        rng = np.random.default_rng(0)
        true = rng.integers(0, 3, size=40)
        pred = rng.integers(0, 4, size=40)
        permuted = np.array([7, 2, 9, 4])[pred]
        self.assertAlmostEqual(cm.adjusted_rand(true, pred), cm.adjusted_rand(true, permuted), places=12)
        self.assertAlmostEqual(cm.normalized_mutual_info(true, pred), cm.normalized_mutual_info(true, permuted), places=12)

    def test_matches_sklearn_on_random_partitions(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.normal(size=(42, 3))
        true = rng.integers(0, 3, size=42)
        pred = rng.integers(0, 4, size=42)
        self.assertAlmostEqual(cm.silhouette(X, pred), float(silhouette_score(X, pred)), places=8)
        self.assertAlmostEqual(cm.davies_bouldin(X, pred), float(davies_bouldin_score(X, pred)), places=10)
        self.assertAlmostEqual(cm.adjusted_rand(true, pred), float(adjusted_rand_score(true, pred)), places=10)
        self.assertAlmostEqual(cm.normalized_mutual_info(true, pred), float(normalized_mutual_info_score(true, pred)), places=10)

    def test_singleton_silhouette_is_zero(self) -> None:
        X = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
        labels = np.array([0, 0, 1])
        self.assertAlmostEqual(cm.silhouette(X, labels), float(silhouette_score(X, labels)), places=12)
        self.assertEqual(round(cm.silhouette(X, labels), 4), 0.5167)


class TestBlobs(unittest.TestCase):
    def test_three_blobs(self) -> None:
        X, y = make_blobs(n_samples=300, centers=[[-6, 0], [0, 0], [6, 0]], cluster_std=0.8, random_state=0)
        rows = {}
        for k in (2, 3, 4, 5, 6):
            labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
            rows[k] = (
                round(cm.silhouette(X, labels), 4),
                round(cm.davies_bouldin(X, labels), 4),
                round(cm.adjusted_rand(y, labels), 4),
                round(cm.normalized_mutual_info(y, labels), 4),
            )
        self.assertEqual(rows[2], (0.6285, 0.4684, 0.5508, 0.6759))
        self.assertEqual(rows[3], (0.7505, 0.332, 1.0, 1.0))
        self.assertEqual(rows[4], (0.6152, 0.6958, 0.8699, 0.9055))
        self.assertEqual(rows[5], (0.467, 0.9629, 0.7331, 0.8291))
        self.assertEqual(rows[6], (0.3262, 1.1724, 0.5692, 0.7607))
        self.assertEqual(max(rows, key=lambda k: rows[k][0]), 3)
        self.assertEqual(min(rows, key=lambda k: rows[k][1]), 3)
        self.assertEqual(max(rows, key=lambda k: rows[k][2]), 3)
        self.assertEqual(max(rows, key=lambda k: rows[k][3]), 3)


class TestShapes(unittest.TestCase):
    def test_moons(self) -> None:
        X, y = make_moons(n_samples=300, noise=0.05, random_state=0)
        kmeans = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
        self.assertEqual(
            (round(cm.silhouette(X, kmeans), 4), round(cm.davies_bouldin(X, kmeans), 4), round(cm.adjusted_rand(y, kmeans), 4), round(cm.normalized_mutual_info(y, kmeans), 4)),
            (0.4887, 0.78, 0.2408, 0.1835),
        )
        spectral = SpectralClustering(n_clusters=2, affinity="nearest_neighbors", n_neighbors=10, assign_labels="kmeans", random_state=0).fit_predict(X)
        self.assertEqual(
            (round(cm.silhouette(X, spectral), 4), round(cm.davies_bouldin(X, spectral), 4), round(cm.adjusted_rand(y, spectral), 4), round(cm.normalized_mutual_info(y, spectral), 4)),
            (0.3285, 1.1651, 1.0, 1.0),
        )
        single = AgglomerativeClustering(n_clusters=2, linkage="single").fit_predict(X)
        self.assertEqual(
            (round(cm.silhouette(X, single), 4), round(cm.davies_bouldin(X, single), 4), round(cm.adjusted_rand(y, single), 4), round(cm.normalized_mutual_info(y, single), 4)),
            (0.3285, 1.1651, 1.0, 1.0),
        )

    def test_circles(self) -> None:
        X, y = make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=0)
        kmeans = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
        self.assertEqual(
            (round(cm.silhouette(X, kmeans), 4), round(cm.davies_bouldin(X, kmeans), 4), round(cm.adjusted_rand(y, kmeans), 4), round(cm.normalized_mutual_info(y, kmeans), 4)),
            (0.3553, 1.1695, -0.003, 0.0003),
        )
        single = AgglomerativeClustering(n_clusters=2, linkage="single").fit_predict(X)
        self.assertEqual(
            (round(cm.silhouette(X, single), 4), round(cm.davies_bouldin(X, single), 4), round(cm.adjusted_rand(y, single), 4), round(cm.normalized_mutual_info(y, single), 4)),
            (0.1092, 123.5275, 1.0, 1.0),
        )


class TestDigits(unittest.TestCase):
    def test_digits_k11(self) -> None:
        X, y = load_digits(return_X_y=True)
        labels = KMeans(n_clusters=11, n_init=10, random_state=0).fit_predict(X)
        self.assertEqual(round(cm.silhouette(X, labels), 4), 0.183)
        self.assertEqual(round(cm.davies_bouldin(X, labels), 4), 1.9207)
        self.assertEqual(round(cm.adjusted_rand(y, labels), 4), 0.7314)
        self.assertEqual(round(cm.normalized_mutual_info(y, labels), 4), 0.7761)


class TestChance(unittest.TestCase):
    def test_random_labels(self) -> None:
        _X, y = make_blobs(n_samples=100, centers=[[-2, 0], [2, 0]], cluster_std=0.8, random_state=1)
        rng = np.random.default_rng(0)
        rows = {}
        for k in (2, 5, 10, 20):
            aris, nmis = [], []
            for _ in range(500):
                pred = rng.integers(0, k, size=len(y))
                aris.append(cm.adjusted_rand(y, pred))
                nmis.append(cm.normalized_mutual_info(y, pred))
            rows[k] = (round(float(np.mean(aris)), 4), round(float(np.mean(nmis)), 4))
        self.assertEqual(rows[2], (0.0005, 0.0077))
        self.assertEqual(rows[5], (0.0011, 0.0194))
        self.assertEqual(rows[10], (0.0002, 0.033))
        self.assertEqual(rows[20], (0.0001, 0.063))
        self.assertLess(abs(rows[20][0]), 0.001)
        self.assertGreater(rows[20][1], rows[2][1])


if __name__ == "__main__":
    unittest.main()
