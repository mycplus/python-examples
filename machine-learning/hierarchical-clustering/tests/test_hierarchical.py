"""Tests for UL03: hand merges, SUP03 agreement, linkage choice, cuts and seeds."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hier_lab as lab

HERE = Path(__file__).resolve().parents[1]
DATA = json.loads((HERE / "results" / "hier-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((HERE / "results" / "hand-windows.json").read_text(encoding="utf-8"))


class TestHand(unittest.TestCase):
    def test_distances(self) -> None:
        self.assertEqual(HAND["points"], [0.0, 1.0, 2.0, 4.0, 7.0])
        self.assertEqual(HAND["upper_distances"], [1.0, 2.0, 4.0, 7.0, 1.0, 3.0, 6.0, 2.0, 5.0, 3.0])

    def test_merges_and_cuts(self) -> None:
        rows = {row["method"]: row for row in HAND["rows"]}
        self.assertEqual(rows["single"]["merge_heights"], [1.0, 1.0, 2.0, 3.0])
        self.assertEqual(rows["single"]["clusters"], [[0.0, 1.0, 2.0, 4.0], [7.0]])
        self.assertEqual((rows["single"]["cut"], rows["single"]["cut_cluster_count"]), (2.5, 2))
        self.assertEqual(rows["complete"]["merge_heights"], [1.0, 2.0, 3.0, 7.0])
        self.assertEqual(rows["complete"]["clusters"], [[0.0, 1.0, 2.0], [4.0, 7.0]])
        self.assertEqual((rows["complete"]["cut"], rows["complete"]["cut_cluster_count"]), (5.0, 2))
        self.assertEqual(rows["average"]["merge_heights"], [1.0, 1.5, 3.0, 5.25])
        self.assertEqual(rows["average"]["clusters"], [[0.0, 1.0, 2.0, 4.0], [7.0]])
        self.assertEqual(rows["ward"]["merge_heights"], [1.0, 1.7321, 3.0, 6.9714])
        self.assertEqual(rows["ward"]["clusters"], [[0.0, 1.0, 2.0], [4.0, 7.0]])
        self.assertEqual(rows["ward"]["cut"], 4.9857)


class TestBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.moons = DATA["shapes"]["moons"]
        self.circles = DATA["shapes"]["circles"]

    def test_protocol_and_sup03(self) -> None:
        s = DATA["settings"]
        self.assertEqual((s["n"], s["noise"], s["factor"], s["k"], s["seed"]), (300, 0.05, 0.5,2, 0))
        self.assertEqual(DATA["sup03"]["moons"], {"single_ari": 1.0, "single_silhouette": 0.3285})
        self.assertEqual(DATA["sup03"]["circles"], {"single_ari": 1.0, "single_silhouette": 0.1092})
        self.assertEqual(self.moons["kmeans"], {"ari": 0.2408, "silhouette": 0.4887})
        self.assertEqual(self.circles["kmeans"], {"ari": -0.003, "silhouette": 0.3553})

    def test_moons_rows(self) -> None:
        rows = self.moons["rows"]
        self.assertEqual((rows["single"]["ari"], rows["single"]["silhouette"], rows["single"]["cophenetic"], rows["single"]["sizes"]), (1.0, 0.3285, 0.4736, [150, 150]))
        self.assertEqual((rows["complete"]["ari"], rows["complete"]["silhouette"], rows["complete"]["cophenetic"], rows["complete"]["sizes"]), (0.297, 0.4379, 0.7083, [218, 82]))
        self.assertEqual((rows["average"]["ari"], rows["average"]["silhouette"], rows["average"]["cophenetic"], rows["average"]["sizes"]), (0.4252, 0.4451, 0.7143, [202, 98]))
        self.assertEqual((rows["ward"]["ari"], rows["ward"]["silhouette"], rows["ward"]["cophenetic"], rows["ward"]["sizes"]), (0.2409, 0.4756, 0.7075, [178, 122]))

    def test_circles_rows(self) -> None:
        rows = self.circles["rows"]
        self.assertEqual((rows["single"]["ari"], rows["single"]["silhouette"], rows["single"]["cophenetic"], rows["single"]["sizes"]), (1.0, 0.1092, 0.2786, [150, 150]))
        self.assertEqual((rows["complete"]["ari"], rows["complete"]["silhouette"], rows["complete"]["cophenetic"], rows["complete"]["sizes"]), (-0.0026, 0.3442, 0.6286, [160, 140]))
        self.assertEqual((rows["average"]["ari"], rows["average"]["silhouette"], rows["average"]["cophenetic"], rows["average"]["sizes"]), (0.0097, 0.3259, 0.6443, [185, 115]))
        self.assertEqual((rows["ward"]["ari"], rows["ward"]["silhouette"], rows["ward"]["cophenetic"], rows["ward"]["sizes"]), (0.0082, 0.3327, 0.6179, [176, 124]))

    def test_cuts(self) -> None:
        self.assertEqual((self.moons["rows"]["single"]["h2"], self.moons["rows"]["single"]["root"], self.moons["rows"]["single"]["cut"], self.moons["rows"]["single"]["cut_ari"]), (0.1406, 0.3159, 0.2283, 1.0))
        self.assertEqual((self.moons["rows"]["ward"]["h2"], self.moons["rows"]["ward"]["root"], self.moons["rows"]["ward"]["cut"], self.moons["rows"]["ward"]["cut_ari"]), (9.3108, 18.6537, 13.9823, 0.2409))
        self.assertEqual((self.circles["rows"]["single"]["h2"], self.circles["rows"]["single"]["root"], self.circles["rows"]["single"]["cut"], self.circles["rows"]["single"]["cut_ari"]), (0.1583, 0.277, 0.2176, 1.0))
        for shape in (self.moons, self.circles):
            for method in ("single", "complete", "average", "ward"):
                row = shape["rows"][method]
                self.assertLess(row["h2"], row["cut"])
                self.assertLess(row["cut"], row["root"])
                self.assertEqual(row["cut_sizes"], row["sizes"])
                self.assertEqual(row["cut_ari"], row["ari"])

    def test_seed_ari(self) -> None:
        expected = {
            "moons": {"single": (1.0, 0.0, 1.0, 1.0), "complete": (0.3822, 0.1145, 0.2542, 0.5968), "average": (0.3297, 0.1145, 0.1416, 0.4699), "ward": (0.4427, 0.1484, 0.1175, 0.6282)},
            "circles": {"single": (1.0, 0.0, 1.0, 1.0), "complete": (0.0005, 0.0033, -0.0029, 0.0083), "average": (0.0001, 0.0041, -0.0033, 0.0097), "ward": (0.0026, 0.0061, -0.0018, 0.0182)},
        }
        for name, shape in (("moons", self.moons), ("circles", self.circles)):
            for method, values in expected[name].items():
                s = shape["seeds"][method]["summary"]["ari"]
                self.assertEqual((s["mean"], s["std"], s["min"], s["max"]), values)
                self.assertEqual(len(shape["seeds"][method]["rows"]), 10)

    def test_seed_cophenetic(self) -> None:
        self.assertEqual(self.moons["seeds"]["single"]["summary"]["cophenetic"]["mean"], 0.4713)
        self.assertEqual(self.moons["seeds"]["complete"]["summary"]["cophenetic"]["mean"], 0.7068)
        self.assertEqual(self.moons["seeds"]["average"]["summary"]["cophenetic"]["mean"], 0.7144)
        self.assertEqual(self.moons["seeds"]["ward"]["summary"]["cophenetic"]["mean"], 0.6907)
        self.assertEqual(self.circles["seeds"]["single"]["summary"]["cophenetic"]["mean"], 0.2605)
        self.assertEqual(self.circles["seeds"]["ward"]["summary"]["cophenetic"]["mean"], 0.6237)

    def test_sklearn_agreement(self) -> None:
        for shape in (self.moons, self.circles):
            for method in ("single", "complete", "average", "ward"):
                row = shape["rows"][method]
                self.assertEqual(row["sklearn_ari"], row["ari"])
                self.assertTrue(row["labels_agree_sklearn"])
                self.assertTrue(shape["sklearn_agreement"][method]["same_partition"])

    def test_structure_and_tradeoff(self) -> None:
        self.assertEqual(len(DATA["scatter"]["moons"]["x"]), 300)
        self.assertEqual(len(DATA["scatter"]["circles"]["x"]), 300)
        self.assertEqual(sorted(np.bincount(DATA["scatter"]["moons"]["truth"]).tolist()), [150, 150])
        self.assertEqual(sorted([int(v) for v in np.bincount(DATA["scatter"]["moons"]["single"]) if v > 0]), [150, 150])
        self.assertLess(self.moons["rows"]["single"]["cophenetic"], 0.5)
        self.assertGreater(self.moons["rows"]["complete"]["cophenetic"], 0.7)
        self.assertGreater(self.moons["rows"]["single"]["ari"], self.moons["rows"]["complete"]["ari"])


class TestComputation(unittest.TestCase):
    def test_single_moons_fit(self) -> None:
        X, y = lab.data("moons")
        Z = lab.tree(X, "single")
        labels = lab.cut_labels(Z, 2)
        self.assertEqual(labels.tolist(), (lab.cut_labels(lab.tree(X, "single"), 2)).tolist())
        row = lab.summary(Z, X, y, labels)
        self.assertEqual(row["ari"], 1.0)
        self.assertAlmostEqual(row["silhouette"], 0.3285, delta=0.0005)
        self.assertAlmostEqual(row["cophenetic"], 0.4736, delta=0.0005)
        self.assertEqual(row["sizes"], [150, 150])
        sk = lab.sklearn_labels(X, "single", 2)
        self.assertEqual(lab.adjusted_rand_score(labels, sk), 1.0)


if __name__ == "__main__":
    unittest.main()
