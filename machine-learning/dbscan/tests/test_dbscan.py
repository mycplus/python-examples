"""Tests for DBSCAN hand labels, k-distance eps, 10-seed results, sensitivity and HDBSCAN."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from sklearn.cluster import DBSCAN as SKDBSCAN
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dbscan_lab as lab


class TestHand(unittest.TestCase):
    def test_labels_and_counts(self) -> None:
        result = lab.dbscan(lab.HAND_POINTS, lab.HAND_EPS, lab.HAND_MIN_SAMPLES)
        self.assertEqual(result["labels"].tolist(), [0, 0, 0, 0, 1, 1, 1, -1])
        self.assertEqual((result["clusters"], result["core_count"], result["border_count"], result["noise_count"]), (2, 6, 1, 1))
        self.assertEqual(lab.HAND_POINTS[result["border"], 0].tolist(), [0.35])
        self.assertEqual(lab.HAND_POINTS[result["noise"], 0].tolist(), [2.0])

    def test_matches_sklearn(self) -> None:
        result = lab.dbscan(lab.HAND_POINTS, lab.HAND_EPS, lab.HAND_MIN_SAMPLES)
        reference = SKDBSCAN(eps=lab.HAND_EPS, min_samples=lab.HAND_MIN_SAMPLES).fit_predict(lab.HAND_POINTS)
        self.assertEqual(result["labels"].tolist(), reference.tolist())


class TestDatasets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = {}
        cls.knee = {}
        for name in ("moons", "circles"):
            X, y = lab.DATA[name](0)
            knee = lab.k_distance(X, 8)
            cls.knee[name] = knee
            own = lab.dbscan(X, knee["eps"], 8)
            sk = SKDBSCAN(eps=knee["eps"], min_samples=8).fit_predict(X)
            km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
            cls.data[name] = {"X": X, "y": y, "knee": knee, "own": own, "sk": sk, "km": km}

    def test_knee(self) -> None:
        self.assertEqual(round(self.knee["moons"]["eps"], 4), 0.1401)
        self.assertEqual(self.knee["moons"]["knee_index"], 279)
        self.assertEqual(round(self.knee["circles"]["eps"], 4), 0.1952)
        self.assertEqual(self.knee["circles"]["knee_index"], 275)
        self.assertEqual(len(self.knee["moons"]["sorted_distances"]), 300)
        self.assertEqual(len(self.knee["circles"]["sorted_distances"]), 300)

    def test_seed0_moons(self) -> None:
        d = self.data["moons"]
        own = d["own"]
        self.assertEqual((own["clusters"], own["core_count"], own["border_count"], own["noise_count"]), (2, 280, 18, 2))
        self.assertEqual(round(float(adjusted_rand_score(d["y"], own["labels"])), 4), 0.9867)
        self.assertEqual(round(float(adjusted_rand_score(d["y"], d["km"])), 4), 0.2408)
        self.assertTrue((own["labels"] == d["sk"]).all())

    def test_seed0_circles(self) -> None:
        d = self.data["circles"]
        own = d["own"]
        self.assertEqual((own["clusters"], own["core_count"], own["border_count"], own["noise_count"]), (2, 276, 24, 0))
        self.assertEqual(round(float(adjusted_rand_score(d["y"], own["labels"])), 4), 1.0)
        self.assertEqual(round(float(adjusted_rand_score(d["y"], d["km"])), 4), -0.003)
        self.assertTrue((own["labels"] == d["sk"]).all())

    def test_ten_seed_summary(self) -> None:
        for name, expected in (("moons", (0.9692, 0.0709, 0.2416, 0.0123, 1.0, 1.1)), ("circles", (0.9202, 0.1247, -0.0031, 0.0002, 0.9993, 0.2))):
            eps = self.knee[name]["eps"]
            db_ari, km_ari, hdb_ari, noise = [], [], [], []
            for seed in range(10):
                X, y = lab.DATA[name](seed)
                own = lab.dbscan(X, eps, 8)
                db_ari.append(adjusted_rand_score(y, own["labels"]))
                km_ari.append(adjusted_rand_score(y, KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)))
                hdb_ari.append(adjusted_rand_score(y, HDBSCAN(min_cluster_size=20, min_samples=8, copy=True).fit_predict(X)))
                noise.append(own["noise_count"])
            self.assertAlmostEqual(float(sum(db_ari) / 10), expected[0], delta=0.0002)
            self.assertAlmostEqual(float((sum((v - sum(db_ari) / 10) ** 2 for v in db_ari) / 10) ** 0.5), expected[1], delta=0.0002)
            self.assertAlmostEqual(float(sum(km_ari) / 10), expected[2], delta=0.0002)
            self.assertAlmostEqual(float((sum((v - sum(km_ari) / 10) ** 2 for v in km_ari) / 10) ** 0.5), expected[3], delta=0.0002)
            self.assertAlmostEqual(float(sum(hdb_ari) / 10), expected[4], delta=0.0002)
            self.assertAlmostEqual(float(sum(noise) / 10), expected[5], delta=0.0002)

    def test_min_samples_rows(self) -> None:
        X, y = self.data["moons"]["X"], self.data["moons"]["y"]
        eps = self.knee["moons"]["eps"]
        rows = [(ms, round(float(adjusted_rand_score(y, lab.dbscan(X, eps, ms)["labels"])), 4), lab.dbscan(X, eps, ms)["noise_count"]) for ms in (4, 5, 6, 8, 10, 12)]
        self.assertEqual(rows, [(4, 0.9867, 2), (5, 0.9867, 2), (6, 0.9867, 2), (8, 0.9867, 2), (10, 0.8101, 10), (12, 0.2209, 17)])
        X, y = self.data["circles"]["X"], self.data["circles"]["y"]
        eps = self.knee["circles"]["eps"]
        rows = [(ms, round(float(adjusted_rand_score(y, lab.dbscan(X, eps, ms)["labels"])), 4)) for ms in (4, 5, 6, 8, 10, 12)]
        self.assertEqual(rows, [(4, 1.0), (5, 1.0), (6, 1.0), (8, 1.0), (10, 0.5648), (12, 0.7976)])

    def test_eps_collapse(self) -> None:
        circles = self.data["circles"]
        self.assertEqual(round(float(adjusted_rand_score(circles["y"], lab.dbscan(circles["X"], 0.3, 8)["labels"])), 4), 0.0)
        self.assertEqual(lab.dbscan(circles["X"], 0.3, 8)["clusters"], 1)
        self.assertEqual(round(float(adjusted_rand_score(circles["y"], lab.dbscan(circles["X"], 0.2, 8)["labels"])), 4), 1.0)
        moons = self.data["moons"]
        self.assertEqual(round(float(adjusted_rand_score(moons["y"], lab.dbscan(moons["X"], 0.1, 8)["labels"])), 4), 0.1548)
        self.assertEqual(lab.dbscan(moons["X"], 0.1, 8)["clusters"], 17)

    def test_hdbscan_and_sklearn_agreement(self) -> None:
        for name in ("moons", "circles"):
            d = self.data[name]
            hdb = HDBSCAN(min_cluster_size=20, min_samples=8, copy=True).fit_predict(d["X"])
            self.assertEqual(round(float(adjusted_rand_score(d["y"], hdb)), 4), 1.0)
            self.assertEqual(int((hdb == -1).sum()), 0)
            self.assertEqual(round(float(adjusted_rand_score(d["own"]["labels"], d["sk"])), 4), 1.0)

    def test_baseline_ordering(self) -> None:
        for name in ("moons", "circles"):
            d = self.data[name]
            dbscan_ari = adjusted_rand_score(d["y"], d["own"]["labels"])
            kmeans_ari = adjusted_rand_score(d["y"], d["km"])
            self.assertGreater(dbscan_ari, kmeans_ari)
        self.assertLess(self.data["circles"]["knee"]["eps"], 0.2)
        self.assertGreater(self.data["moons"]["knee"]["eps"], 0.1)


if __name__ == "__main__":
    unittest.main()
