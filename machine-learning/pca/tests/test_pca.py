"""Tests for the UL06 hand check, covariance/SVD cross-check, EVR, reconstruction and eigenimages."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pca


class TestHand(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hand = pca.hand_check()

    def test_covariance_and_eigenvalues(self) -> None:
        h = self.hand
        self.assertEqual(h["covariance"], [[1.25, 0.0], [0.0, 0.25]])
        self.assertEqual(h["eigenvalues"], [1.25, 0.25])
        self.assertEqual(h["explained_variance_ratio"], [0.8333, 0.1667])
        self.assertEqual(h["total_variance"], 1.5)
        self.assertEqual(h["mean"], [1.5, 0.5])

    def test_svd_matches_eigen(self) -> None:
        h = self.hand
        self.assertEqual(h["singular_values"], [2.2361, 1.0])
        self.assertEqual(h["eigenvalues_from_svd"], [1.25, 0.25])
        self.assertEqual(h["max_eigenvalue_diff"], 0.0)
        self.assertEqual(h["min_component_alignment"], 1.0)

    def test_hand_mse(self) -> None:
        h = self.hand
        self.assertEqual(h["mse_one_component"], 0.125)
        self.assertEqual(h["mse_one_component_eig"], 0.125)
        self.assertEqual(h["mse_one_component_svd"], 0.125)
        self.assertEqual(h["pca_evr"], [0.8333, 0.1667])


class TestDigits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = pca.digits_analysis()

    def test_shape_and_baseline(self) -> None:
        d = self.data
        self.assertEqual((d["n"], d["p"], d["classes"]), (1797, 64, 10))
        self.assertEqual(d["total_variance"], 1201.4787)
        self.assertEqual(d["mean_variance"], 18.7731)
        self.assertEqual(d["baseline_mse_zero_components"], 18.7731)

    def test_covariance_matches_svd(self) -> None:
        d = self.data
        self.assertEqual(d["max_eigenvalue_diff"], 0.0)
        self.assertEqual(d["min_alignment_first_ten"], 1.0)
        self.assertEqual(d["max_evr_diff_cov_vs_sklearn"], 0.0)
        self.assertEqual(d["max_reconstruction_diff_cov_vs_pca"], 0.0)
        self.assertEqual(d["components_near_zero"], 3)

    def test_cumulative_evr(self) -> None:
        d = self.data
        cumulative = d["cumulative"]
        self.assertEqual(len(cumulative), 64)
        self.assertEqual(cumulative[0], 0.1489)
        self.assertEqual(cumulative[1], 0.2851)
        self.assertEqual(cumulative[9], 0.7382)
        self.assertEqual(cumulative[19], 0.8943)
        self.assertEqual(cumulative[39], 0.9882)
        self.assertEqual(cumulative[49], 0.9995)
        self.assertEqual(cumulative[-1], 1.0)
        self.assertTrue(all(cumulative[i] <= cumulative[i + 1] for i in range(63)))

    def test_thresholds(self) -> None:
        self.assertEqual(self.data["k_for_threshold"], {"0.8": 13, "0.9": 21, "0.95": 29, "0.99": 41})

    def test_mse_values(self) -> None:
        d = self.data
        stats = {row["k"]: row for row in d["k_stats"]}
        self.assertEqual(stats[1]["mse"], 15.9777)
        self.assertEqual(stats[2]["mse"], 13.421)
        self.assertEqual(stats[5]["mse"], 8.5424)
        self.assertEqual(stats[10]["mse"], 4.9143)
        self.assertEqual(stats[20]["mse"], 1.9843)
        self.assertEqual(stats[30]["mse"], 0.7681)
        self.assertEqual(stats[40]["mse"], 0.2215)
        self.assertEqual(stats[50]["mse"], 0.0085)
        self.assertEqual(stats[64]["mse"], 0.0)
        self.assertEqual(len(d["mse_by_k"]), 50)
        self.assertEqual(d["mse_by_k"][0], 15.9777)
        self.assertEqual(d["mse_by_k"][49], 0.0085)

    def test_mse_identity(self) -> None:
        d = self.data
        for row in d["k_stats"]:
            if row["k"] == 64:
                continue
            self.assertAlmostEqual(row["mse_from_evr"], row["mse"], places=4)
        for k, value in enumerate(d["mse_by_k"], start=1):
            expected = d["mean_variance"] * (1 - d["cumulative"][k - 1])
            self.assertAlmostEqual(expected, value, delta=0.001)

    def test_eigenimages(self) -> None:
        images = self.data["eigenimages"]
        self.assertEqual(len(images), 8)
        self.assertEqual([item["component"] for item in images], list(range(1, 9)))
        self.assertEqual([item["evr"] for item in images], [0.1489, 0.1362, 0.1179, 0.0841, 0.0578, 0.0492, 0.0432, 0.0366])
        for item in images:
            self.assertEqual(len(item["values"]), 8)
            self.assertTrue(all(len(row) == 8 for row in item["values"]))
        self.assertAlmostEqual(sum(item["evr"] for item in images), 0.6739, places=4)

    def test_evr_sums_to_one(self) -> None:
        self.assertAlmostEqual(sum(self.data["evr"]), 1.0, places=3)
        self.assertEqual(len(self.data["evr"]), 64)


if __name__ == "__main__":
    unittest.main()
