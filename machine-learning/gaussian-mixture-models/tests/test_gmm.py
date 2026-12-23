"""Tests for UL05: hand EM, BIC, soft/hard/k-means, components and 10 seeds."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gmm_lab as lab

HERE = Path(__file__).resolve().parents[1]
DATA = json.loads((HERE / "results" / "gmm-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((HERE / "results" / "hand-windows.json").read_text(encoding="utf-8"))


class TestHand(unittest.TestCase):
    def test_densities(self) -> None:
        self.assertEqual(round(HAND["weighted_densities"][0][0], 6), 0.211239)
        self.assertEqual(round(HAND["weighted_densities"][0][1], 6), 0.000006)
        self.assertEqual(round(HAND["weighted_densities"][2][0], 6), 0.077711)
        self.assertEqual(round(HAND["weighted_densities"][3][1], 6), 0.140826)

    def test_em_step(self) -> None:
        self.assertEqual(HAND["points"], [0.0, 1.0, 2.0, 5.0])
        self.assertEqual(HAND["initial"], {"weights": [0.6, 0.4], "means": [0.5, 4.5], "variances": [1.0, 1.0]})
        self.assertEqual(HAND["responsibilities"], [[1.0, 0.0], [0.9984, 0.0016], [0.9172, 0.0828], [0.0001, 0.9999]])
        self.assertEqual(HAND["nk"], [2.9156, 1.0844])
        self.assertEqual(HAND["updated"], {"weights": [0.7289, 0.2711], "means": [0.9717, 4.7648], "variances": [0.6571, 0.6566]})
        self.assertEqual((HAND["loglik_before"], HAND["loglik_after"], HAND["loglik_gain"]), (-7.5364, -6.6527, 0.8836))


class TestBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.sup = DATA["datasets"]["sup03"]
        self.var = DATA["datasets"]["variable"]

    def test_protocol_and_sup03_bic(self) -> None:
        s = DATA["settings"]
        self.assertEqual((s["n"], s["d"], s["k_true"], s["covariance"], s["seed"], s["n_init"], s["kmeans_n_init"]), (300, 2, 3, "full", 0, 5, 10))
        self.assertEqual((s["k_range"], s["uncertain_threshold"]), ([1, 2, 3, 4, 5, 6], 0.9))
        self.assertEqual(self.sup["counts"], [100, 100, 100])
        self.assertEqual([(r["k"], r["bic"], r["ari"]) for r in self.sup["bic_table"]], [
            (1, 2548.6, 0.0), (2, 2406.6, 0.5698), (3, 2185.8, 1.0), (4, 2209.4, 0.8699), (5, 2239.3, 0.8363), (6, 2268.4, 0.6861)])
        self.assertEqual((self.sup["best_k"], self.sup["bic_best"], self.sup["n_params_best"]), (3, 2185.8, 17))

    def test_variable_bic(self) -> None:
        self.assertEqual(self.var["counts"], [100, 100, 100])
        self.assertEqual([(r["k"], r["bic"], r["ari"]) for r in self.var["bic_table"]], [
            (1, 2132.8, 0.0), (2, 1993.7, 0.5508), (3, 1895.8, 0.876), (4, 1926.8, 0.7734), (5, 1948.6, 0.6368), (6, 1980.6, 0.6632)])
        self.assertEqual((self.var["best_k"], self.var["bic_best"], self.var["n_params_best"]), (3, 1895.8, 17))

    def test_perfect_assignments(self) -> None:
        self.assertEqual((self.sup["gmm_ari"], self.sup["kmeans_ari"]), (1.0, 1.0))
        a = self.sup["assignment"]
        self.assertEqual(a["hard_sizes"], [100, 100, 100])
        self.assertEqual(a["kmeans_sizes"], [100, 100, 100])
        self.assertEqual(a["soft_expected_sizes"], [100.0, 100.0, 100.0])
        self.assertEqual((a["hard_kmeans_agreement"], a["disagree_count"], a["uncertain_090"]), (300, 0, 0))
        self.assertEqual((a["mean_max_prob"], a["min_max_prob"]), (1.0, 0.9997))
        self.assertEqual(self.sup["weights"], [0.3333, 0.3333, 0.3333])

    def test_variable_assignments(self) -> None:
        self.assertEqual((self.var["gmm_ari"], self.var["kmeans_ari"]), (0.876, 0.8148))
        a = self.var["assignment"]
        self.assertEqual(a["hard_sizes"], [104, 107, 89])
        self.assertEqual(a["kmeans_sizes"], [109, 111, 80])
        self.assertEqual(a["soft_expected_sizes"], [102.89, 103.91, 93.2])
        self.assertEqual((a["uncertain_090"], a["uncertain_095"], a["mean_max_prob"], a["min_max_prob"]), (24, 36, 0.9731, 0.5076))
        self.assertEqual((a["hard_kmeans_agreement"], a["disagree_count"]), (291, 9))
        self.assertEqual(a["disagree_max_probs"], [0.994, 0.999, 0.664, 0.999, 0.692, 0.508, 0.643, 0.989, 0.963])
        self.assertEqual(a["worst_point"], [-1.865, -0.727])
        self.assertEqual(a["worst_responsibilities"], [0.0, 0.4924, 0.5076])
        self.assertEqual((a["worst_hard"], a["worst_kmeans"]), (2, 1))

    def test_components(self) -> None:
        self.assertEqual(self.var["weights"], [0.3439, 0.348, 0.3081])
        self.assertEqual(self.var["means"], [[2.927, -0.055], [-2.974, 0.068], [-0.155, -0.141]])
        covs = self.var["covariance_rows"]
        self.assertEqual(covs[2]["covariance"], [[0.9728, -0.1007], [-0.1007, 1.2797]])
        self.assertEqual(covs[2]["eigenvalues"], [0.9427, 1.3098])
        self.assertEqual(covs[0]["covariance"], [[0.2777, 0.0199], [0.0199, 0.2734]])
        self.assertGreater(covs[2]["eigenvalues"][1], 1.0)
        self.assertLess(covs[0]["eigenvalues"][1], 0.3)

    def test_seeds(self) -> None:
        for name, (gmm_mean, km_mean, km_sd) in (("sup03", (1.0, 1.0, 0.0)), ("variable", (0.876, 0.8207, 0.0039))):
            s = DATA["seeds"][name]
            self.assertEqual(s["best_k_values"], [3] * 10)
            self.assertEqual((s["summary"]["gmm_ari"]["mean"], s["summary"]["gmm_ari"]["std"]), (gmm_mean, 0.0))
            self.assertEqual((s["summary"]["kmeans_ari"]["mean"], s["summary"]["kmeans_ari"]["std"]), (km_mean, km_sd))
            if name == "variable":
                self.assertEqual(s["summary"]["kmeans_ari"]["min"], 0.8148)
                self.assertEqual(s["summary"]["kmeans_ari"]["max"], 0.8233)
            self.assertEqual(s["summary"]["uncertain"]["mean"], 0.0 if name == "sup03" else 24.0)
            self.assertEqual(len(s["rows"]), 10)

    def test_bic_identity_and_scatter(self) -> None:
        for ds in (self.sup, self.var):
            for row in ds["bic_table"]:
                self.assertEqual(row["params"], 6 * row["k"] - 1)
                self.assertEqual(row["bic_from_score"], row["bic"])
        self.assertEqual(len(DATA["scatter"]["variable"]["x"]), 300)
        self.assertEqual(len(DATA["scatter"]["variable"]["uncertain"]), 24)
        self.assertEqual(len(DATA["scatter"]["variable"]["proba"]), 300)


class TestComputation(unittest.TestCase):
    def test_variable_fit(self) -> None:
        X, y = lab.blobs("variable")
        model = lab.fit_gmm(X, 3, seed=0)
        self.assertAlmostEqual(float(model.bic(X)), 1895.8, delta=1.0)
        self.assertAlmostEqual(float(lab.adjusted_rand_score(y, model.predict(X))), 0.876, delta=0.005)
        km = lab.kmeans_labels(X, 3, seed=0)
        self.assertAlmostEqual(float(lab.adjusted_rand_score(y, km)), 0.8148, delta=0.01)
        a = lab.assignment_stats(model, X, y, km)
        self.assertTrue(20 <= a["uncertain_090"] <= 28)
        self.assertTrue(5 <= a["disagree_count"] <= 13)
        for got, want in zip(a["worst_responsibilities"], [0.0, 0.4924, 0.5076]):
            self.assertAlmostEqual(got, want, delta=0.01)
        self.assertEqual(lab.n_params(3, 2), 17)
        self.assertAlmostEqual(float(-2.0 * model.score(X) * 300 + 17 * np.log(300)), 1895.8, delta=1.0)


if __name__ == "__main__":
    unittest.main()
