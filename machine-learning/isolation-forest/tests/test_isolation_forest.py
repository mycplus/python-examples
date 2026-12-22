"""Tests for the UL09 path-length hand check, SUP05 agreement, path lengths and stability."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import iso_lab as lab

HERE = Path(__file__).resolve().parents[1]
DATA = json.loads((HERE / "results" / "iso-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((HERE / "results" / "hand-windows.json").read_text(encoding="utf-8"))


class TestHand(unittest.TestCase):
    def test_depths_and_scores(self) -> None:
        self.assertEqual(HAND["c_n"], 2.9)
        self.assertEqual(HAND["anomaly_depth"], 1)
        self.assertEqual(HAND["anomaly_score"], 0.7874)
        self.assertEqual(HAND["normal_mean_depth"], 3.4)
        self.assertEqual(HAND["normal_mean_score"], 0.4467)
        depths = {row["point"]: (row["path_length"], row["score"]) for row in HAND["rows"]}
        self.assertEqual(depths[0.0], (4, 0.3844))
        self.assertEqual(depths[2.0], (3, 0.4882))
        self.assertEqual(depths[100.0], (1, 0.7874))
        self.assertAlmostEqual(lab.c_exact(6), 2.9)


class TestBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.main = DATA["main"]
        self.path = self.main["path"]
        self.settings = DATA["settings"]

    def test_protocol(self) -> None:
        s = self.settings
        self.assertEqual((s["train_normal"], s["test_rows"], s["test_anomalies"], s["test_normal"]), (5000, 3030, 30, 3000))
        self.assertEqual(s["prevalence"], 0.0099)
        self.assertEqual((s["shifted"], s["gap"], s["cluster"]), (10, 10, 10))
        self.assertEqual((s["n_estimators"], s["random_state"], s["max_samples"]), (300, 0, 256))
        self.assertEqual(DATA["scatter"]["x"].__len__(), 3030)

    def test_sup05_agreement(self) -> None:
        m = self.main
        self.assertEqual((m["roc_auc"], m["average_precision"]), (0.895, 0.4639))
        self.assertEqual([(r["k"], r["precision"], r["recall"]) for r in m["ranking"]], [
            (10, 0.7, 0.2333), (20, 0.85, 0.5667), (30, 0.6333, 0.6333), (50, 0.4, 0.6667), (100, 0.2, 0.6667)])
        self.assertEqual(m["top30_total"], 19)
        self.assertEqual(m["top30_types"], {"shifted": 9, "gap": 0, "cluster": 10})
        self.assertEqual(m["threshold"], {"value": 0.6418, "tp": 20, "fp": 46, "fn": 10, "tn": 2954, "precision": 0.303, "recall": 0.6667, "fpr": 0.0153, "accuracy": 0.9815})

    def test_contamination_threshold(self) -> None:
        c = self.main["contamination"]
        self.assertEqual(c, {"value": 0.01, "offset": -0.6418, "threshold": 0.6418, "alerts": 66, "tp": 20, "fp": 46, "score_diff": 0.0})

    def test_path_lengths_by_type(self) -> None:
        g = self.path["groups"]
        self.assertEqual(g["normal"], {"n": 3000, "mean_depth": 7.6933, "sd_depth": 0.4324, "mean_score": 0.4784})
        self.assertEqual(g["shifted"], {"n": 10, "mean_depth": 5.2857, "sd_depth": 0.0932, "mean_score": 0.6828})
        self.assertEqual(g["gap"], {"n": 10, "mean_depth": 7.606, "sd_depth": 0.0165, "mean_score": 0.488})
        self.assertEqual(g["cluster"], {"n": 10, "mean_depth": 5.2963, "sd_depth": 0.0146, "mean_score": 0.6895})
        self.assertEqual((self.path["mean_depth"], self.path["min_depth"], self.path["max_depth"]), (7.6772, 4.39, 7.98))
        self.assertEqual(self.path["effective_mean"], 10.9435)
        self.assertEqual(self.path["c_max_samples"], 10.2448)
        self.assertLessEqual(self.path["score_formula_max_diff"], self.path["score_formula_tolerance"])

    def test_per_type_recall(self) -> None:
        self.assertEqual(self.main["threshold_recall"], {"shifted": 10, "gap": 0, "cluster": 10})
        self.assertEqual(self.main["threshold_recall"]["gap"], 0)
        self.assertEqual(sum(self.main["threshold_recall"].values()), 20)

    def test_seeds(self) -> None:
        s = DATA["seeds"]["summary"]
        self.assertEqual(s["roc_auc"], {"mean": 0.8915, "std": 0.0074, "min": 0.8748, "max": 0.9063})
        self.assertEqual(s["average_precision"], {"mean": 0.4265, "std": 0.0426, "min": 0.3221, "max": 0.466})
        self.assertEqual(s["top30_anomalies"], {"mean": 18.2, "std": 1.5362, "min": 15.0, "max": 20.0})
        self.assertEqual(s["precision_at_30"], {"mean": 0.6066, "std": 0.0512, "min": 0.5, "max": 0.6667})
        self.assertEqual(s["gap_in_top30"], {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0})
        self.assertEqual(s["tp"], {"mean": 20.0, "std": 0.0, "min": 20.0, "max": 20.0})
        self.assertEqual(s["fp"], {"mean": 45.4, "std": 3.0397, "min": 41.0, "max": 52.0})
        self.assertEqual(DATA["seeds"]["rows"][0]["seed"], 0)

    def test_trees(self) -> None:
        rows = {row["n_estimators"]: row for row in DATA["trees"]["rows"]}
        self.assertEqual((rows[10]["roc_auc"], rows[10]["average_precision"], rows[10]["top30_anomalies"]), (0.8742, 0.3973, 13))
        self.assertEqual((rows[100]["roc_auc"], rows[100]["average_precision"], rows[100]["top30_anomalies"]), (0.8915, 0.4723, 20))
        self.assertEqual((rows[300]["roc_auc"], rows[300]["average_precision"], rows[300]["top30_anomalies"]), (0.895, 0.4639, 19))
        self.assertEqual((rows[800]["roc_auc"], rows[800]["average_precision"], rows[800]["top30_anomalies"]), (0.895, 0.461, 19))
        self.assertTrue(all(row["gap_in_top30"] == 0 for row in rows.values()))


class TestComputation(unittest.TestCase):
    def test_generator_and_depths(self) -> None:
        rng = np.random.default_rng(0)
        train_all, train_y, _ = lab.make_data(rng, 5000, 10)
        train = train_all[train_y == 0]
        test, test_y, types = lab.make_data(rng, 3000, 10)
        self.assertEqual((len(train), len(test), int(test_y.sum())), (5000, 3030, 30))
        self.assertEqual({kind: int((types == kind).sum()) for kind in ("normal", "shifted", "gap", "cluster")}, {"normal": 3000, "shifted": 10, "gap": 10, "cluster": 10})
        model = IsolationForest(n_estimators=300, random_state=0).fit(train)
        depths = lab.raw_depths(model, test)
        self.assertEqual(depths.shape, (300, 3030))
        mean_depth = depths.mean(axis=0)
        self.assertEqual(round(float(mean_depth.mean()), 4), 7.6772)
        effective, c_max = lab.effective_depths(model, test)
        self.assertEqual(round(float(effective.mean()), 4), 10.9435)
        self.assertEqual(round(c_max, 4), 10.2448)
        scores = -model.score_samples(test)
        formula = 2.0 ** (-effective / c_max)
        self.assertLessEqual(float(np.max(np.abs(formula - scores))), 1e-11)

    def test_hand_c_formula(self) -> None:
        self.assertEqual(round(lab.c_exact(6), 4), 2.9)
        self.assertEqual(round(lab.c_exact(256), 2), 10.25)


if __name__ == "__main__":
    unittest.main()
