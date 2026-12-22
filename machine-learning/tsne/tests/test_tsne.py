"""Tests for UL07: hand perplexity, SUP04 agreement, perplexity rows, distances and cluster sizes."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tsne_lab as lab

HERE = Path(__file__).resolve().parents[1]
DATA = json.loads((HERE / "results" / "tsne-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((HERE / "results" / "hand-windows.json").read_text(encoding="utf-8"))


class TestHand(unittest.TestCase):
    def test_perplexity_rows(self) -> None:
        rows = {row["sigma"]: row for row in HAND["rows"]}
        self.assertEqual(rows[0.5]["weights"], [0.1353, 0.1353, 0.0])
        self.assertEqual(rows[0.5]["p"], [0.5, 0.5, 0.0])
        self.assertEqual((rows[0.5]["entropy_bits"], rows[0.5]["perplexity"]), (1.0, 2.0))
        self.assertEqual(rows[1.0]["weights"], [0.6065, 0.6065, 0.0111])
        self.assertEqual(rows[1.0]["p"], [0.4955, 0.4955, 0.0091])
        self.assertEqual((rows[1.0]["entropy_bits"], rows[1.0]["perplexity"]), (1.0655, 2.0929))
        self.assertEqual(rows[2.0]["p"], [0.4223, 0.4223, 0.1554])
        self.assertEqual((rows[2.0]["entropy_bits"], rows[2.0]["perplexity"]), (1.4677, 2.7659))
        self.assertEqual(HAND["trust_hand"]["value"], 0.75)
        self.assertEqual(HAND["perplexity_30"]["value"], 30)


class TestBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = DATA["settings"]
        self.sup = DATA["sup04"]
        self.label = DATA["label_metrics"]
        self.geom = DATA["geometry"]
        self.dist = DATA["distances"]

    def test_protocol_and_sup04(self) -> None:
        s = self.settings
        self.assertEqual((s["rows"], s["features"], s["classes"], s["perplexity"], s["k_trust"]), (1797, 64, 10, 30, 10))
        self.assertEqual((s["init"], s["learning_rate"], s["method"], s["n_components"]), ("pca", "auto", "barnes_hut", 2))
        self.assertEqual((self.sup["trust"], self.sup["continuity"]), (0.9926, 0.9875))
        self.assertEqual((self.sup["pca_trust"], self.sup["pca_continuity"]), (0.83, 0.9505))
        self.assertEqual(DATA["digits"]["total"], 1797)
        self.assertEqual((DATA["digits"]["count_min"], DATA["digits"]["count_max"]), (174, 183))

    def test_label_metrics(self) -> None:
        self.assertEqual(self.label["tsne"], {"trust": 0.9926, "continuity": 0.9875, "one_nn": 0.9878, "five_nn": 0.9889, "silhouette": 0.5546})
        self.assertEqual(self.label["pca2"], {"trust": 0.83, "continuity": 0.9505, "one_nn": 0.5871, "five_nn": 0.6349, "silhouette": 0.1051})
        self.assertEqual(self.label["raw"], {"one_nn": 0.9883, "five_nn": 0.9878, "silhouette": 0.1629})

    def test_perplexity_rows(self) -> None:
        rows = self.DATA["perplexity"]["rows"] if hasattr(self, "DATA") else DATA["perplexity"]["rows"]
        self.assertEqual([row["perplexity"] for row in rows], [5, 10, 15, 20, 30, 40, 50])
        got = [(row["perplexity"], row["summary"]["trust"]["mean"], row["summary"]["continuity"]["mean"], row["summary"]["kl"]["mean"], row["summary"]["one_nn"]["mean"], row["summary"]["five_nn"]["mean"]) for row in rows]
        self.assertEqual(got, [
            (5, 0.991, 0.9831, 0.9438, 0.9872, 0.9889),
            (10, 0.9927, 0.9852, 0.9055, 0.9894, 0.99),
            (15, 0.9923, 0.9862, 0.8555, 0.9905, 0.9911),
            (20, 0.9929, 0.9871, 0.8188, 0.99, 0.9917),
            (30, 0.9926, 0.9875, 0.7536, 0.9878, 0.9889),
            (40, 0.9923, 0.9876, 0.709, 0.9866, 0.9878),
            (50, 0.992, 0.9878, 0.6788, 0.9855, 0.9878),
        ])
        for row in rows:
            self.assertEqual(row["summary"]["trust"]["std"], 0.0)
            self.assertEqual(row["summary"]["continuity"]["std"], 0.0)
            self.assertEqual(len(row["rows"]), 3)

    def test_seed_stability(self) -> None:
        s = DATA["seed_stability"]
        self.assertEqual((s["init"], s["seeds"], s["max_coordinate_diff"]), ("pca", 10, 0.0))
        self.assertEqual(len(s["rows"]), 10)
        self.assertTrue(all(row["trust"] == 0.9926 and row["continuity"] == 0.9875 for row in s["rows"]))
        self.assertEqual(DATA["random_init"]["rows"], [
            {"seed": 0, "trust": 0.9933, "continuity": 0.9871},
            {"seed": 1, "trust": 0.9922, "continuity": 0.987},
            {"seed": 2, "trust": 0.9933, "continuity": 0.9871},
        ])

    def test_geometry(self) -> None:
        self.assertEqual((self.geom["area_ratio"], self.geom["count_ratio"]), (10.58, 1.05))
        self.assertEqual((self.geom["area_vs_count_spearman"], self.geom["area_vs_spread64_spearman"], self.geom["spread_rank_spearman"]), (0.6768, 0.2848, 0.6))
        rows = {row["digit"]: row for row in self.geom["rows"]}
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0], {"digit": 0, "count": 178, "spread64": 19.36, "spread2": 5.22, "area2": 179.6})
        self.assertEqual(rows[1], {"digit": 1, "count": 182, "spread64": 29.87, "spread2": 15.53, "area2": 543.9})
        self.assertEqual(rows[9], {"digit": 9, "count": 180, "spread64": 26.73, "spread2": 18.34, "area2": 1900.1})

    def test_distortion(self) -> None:
        self.assertEqual((self.dist["global_spearman"], self.dist["global_spearman_pca2"]), (0.508, 0.5824))
        self.assertEqual((self.dist["centroid_spearman"], self.dist["centroid_spearman_pca2"]), (0.8172, 0.8138))
        self.assertEqual(len(self.dist["pairs"]), 45)
        self.assertEqual(self.dist["largest64"], {"a": 6, "b": 7, "d64": 43.51, "d2": 68.7, "d_pca2": 31.91, "rank64": 0, "rank2": 7})
        self.assertEqual(self.dist["farthest2"], {"a": 0, "b": 7, "d64": 41.77, "d2": 96.92, "d_pca2": 37.0, "rank64": 4, "rank2": 0})

    def test_synthetic_sizes_and_scatter(self) -> None:
        rows = DATA["synthetic"]["rows"]
        self.assertEqual([(r["cluster"], r["n"], r["orig_spread"], r["spread2"], r["area2"]) for r in rows], [
            (0, 300, 3.06, 8.97, 845.8), (1, 120, 3.08, 4.76, 157.8), (2, 50, 6.14, 5.54, 625.7)])
        self.assertEqual((len(DATA["scatter"]["tsne"]), len(DATA["scatter"]["pca"]), len(DATA["scatter"]["labels"])), (1797, 1797, 1797))
        self.assertEqual(len(set(DATA["scatter"]["labels"])), 10)


class TestComputation(unittest.TestCase):
    def test_seed0_fit(self) -> None:
        X, y = lab.digits()
        Z, kl = lab.fit_tsne(X, perplexity=30, seed=0)
        # KL is optimiser output and moves in the third decimal with the linear-algebra backend.
        self.assertAlmostEqual(float(kl), 0.7536, delta=0.001)
        scores = lab.map_scores(Z, X, y)
        self.assertAlmostEqual(scores["trust"], 0.9926, delta=0.0002)
        self.assertAlmostEqual(scores["continuity"], 0.9875, delta=0.0002)
        self.assertAlmostEqual(scores["one_nn"], 0.9878, delta=0.0002)
        self.assertAlmostEqual(scores["five_nn"], 0.9889, delta=0.0002)

    def test_knn_uses_labels(self) -> None:
        # A point at 0 labelled 1, a point at 0.01 labelled 0 and a point at 100 labelled 0.
        # The nearest neighbour of each of the first two is the other, so both are wrong.
        self.assertEqual(lab.knn_loo(np.array([[0.0], [0.01], [100.0]]), np.array([1, 0, 0]), 1), 1 / 3)


if __name__ == "__main__":
    unittest.main()
