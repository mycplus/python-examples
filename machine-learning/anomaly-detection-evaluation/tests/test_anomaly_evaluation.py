"""Tests for the anomaly-evaluation hand check, detectors, types, thresholds and prevalence."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anomaly_lab as lab


class TestHand(unittest.TestCase):
    def test_alert_policies(self) -> None:
        y = [1] * 30 + [0] * 3000
        cases = {
            "majority": ([1] * 0 + [0] * 3000 + [1] * 0 + [0] * 30, None, 0.0, 0.0, 0.9901),
            "budget": ([1] * 20 + [0] * 2990 + [1] * 10 + [0] * 10, 0.6667, 0.6667, 0.6667, 0.9934),
            "threshold": ([1] * 20 + [0] * 2963 + [1] * 37 + [0] * 10, 0.3509, 0.6667, 0.4598, 0.9845),
        }
        for pred, precision, recall, f1, accuracy in cases.values():
            m = lab.confusion(y, pred)
            self.assertEqual(m["precision"], precision)
            self.assertEqual(m["recall"], recall)
            self.assertEqual(m["f1"], f1)
            self.assertEqual(m["accuracy"], accuracy)
            self.assertEqual(m["tp"] + m["fp"] + m["fn"] + m["tn"], 3030)
        budget = lab.confusion(y, cases["budget"][0])
        self.assertEqual((budget["tp"], budget["fp"], budget["fn"], budget["tn"]), (20, 10, 10, 2990))
        self.assertEqual(budget["fpr"], 0.0033)
        threshold = lab.confusion(y, cases["threshold"][0])
        self.assertEqual((threshold["tp"], threshold["fp"], threshold["fn"], threshold["tn"]), (20, 37, 10, 2963))
        self.assertEqual(threshold["fpr"], 0.0123)


class TestHelpers(unittest.TestCase):
    def test_precision_recall_at_k(self) -> None:
        y = np.array([1, 0, 1, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.1])
        self.assertEqual(lab.precision_recall_at_k(y, scores, 2), (0.5, 0.5))
        self.assertEqual(lab.precision_recall_at_k(y, scores, 4), (0.5, 1.0))

    def test_confusion_and_f1(self) -> None:
        m = lab.confusion([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 2))
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (0.5, 0.5, 0.5))
        self.assertEqual(m["accuracy"], 0.6)


class TestBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(0)
        train_all, train_y, _ = lab.make_data(rng, 5000, 10)
        cls.X_train = train_all[train_y == 0]
        cls.X_test, cls.y_test, cls.types = lab.make_data(rng, 3000, 10)
        cls.test_scores, cls.train_scores = lab.detector_scores(cls.X_train, cls.X_test)

    def test_data_shape(self) -> None:
        self.assertEqual(self.X_train.shape, (5000, 2))
        self.assertEqual(self.X_test.shape, (3030, 2))
        self.assertEqual(int(self.y_test.sum()), 30)
        self.assertEqual(round(float(self.y_test.mean()), 4), 0.0099)
        self.assertEqual(int((self.types == "normal").sum()), 3000)
        for kind in ("shifted", "gap", "cluster"):
            self.assertEqual(int((self.types == kind).sum()), 10)

    def test_ranking(self) -> None:
        expected = {
            "Isolation forest": (0.895, 0.4639, 0.85, 0.5667, 0.6333, 0.6333),
            "One-class SVM": (0.9864, 0.7273, 1.0, 0.6667, 0.6667, 0.6667),
            "LOF": (0.8473, 0.6548, 0.95, 0.6333, 0.6667, 0.6667),
            "kNN distance": (0.9607, 0.6902, 1.0, 0.6667, 0.6667, 0.6667),
            "Mahalanobis": (0.6684, 0.6695, 1.0, 0.6667, 0.6667, 0.6667),
        }
        for name, scores in self.test_scores.items():
            p20, r20 = lab.precision_recall_at_k(self.y_test, scores, 20)
            p30, r30 = lab.precision_recall_at_k(self.y_test, scores, 30)
            got = (
                round(float(roc_auc_score(self.y_test, scores)), 4),
                round(float(average_precision_score(self.y_test, scores)), 4),
                round(p20, 4),
                round(r20, 4),
                round(p30, 4),
                round(r30, 4),
            )
            self.assertEqual(got, expected[name])

    def test_types_at_top_30(self) -> None:
        top30 = {
            name: tuple(int((self.types[np.argsort(-scores)[:30]] == kind).sum()) for kind in ("shifted", "gap", "cluster"))
            for name, scores in self.test_scores.items()
        }
        self.assertEqual(top30["Isolation forest"], (9, 0, 10))
        self.assertEqual(top30["One-class SVM"], (10, 0, 10))
        self.assertEqual(top30["LOF"], (10, 0, 10))
        self.assertEqual(top30["kNN distance"], (10, 0, 10))
        self.assertEqual(top30["Mahalanobis"], (10, 0, 10))
        for key, value in top30.items():
            self.assertEqual(value[1], 0, key)
            self.assertEqual(sum(value) in (19, 20), True)

    def test_top_100_gap_and_recall(self) -> None:
        for name, scores in self.test_scores.items():
            order = np.argsort(-scores)
            self.assertEqual(int((self.types[order[:100]] == "gap").sum()), 0, name)
            self.assertEqual(round(lab.precision_recall_at_k(self.y_test, scores, 100)[1], 4), 0.6667, name)

    def test_threshold_rows(self) -> None:
        expected = {
            "Isolation forest": (0.6418, 20, 46, 10, 2954, 0.303, 0.9815),
            "One-class SVM": (0.0001, 20, 57, 10, 2943, 0.2597, 0.9779),
            "LOF": (1.3744, 20, 57, 10, 2943, 0.2597, 0.9779),
            "kNN distance": (0.4449, 20, 56, 10, 2944, 0.2632, 0.9782),
            "Mahalanobis": (2.8004, 20, 37, 10, 2963, 0.3509, 0.9845),
        }
        for name, scores in self.test_scores.items():
            threshold = float(np.quantile(self.train_scores[name], 0.99))
            m = lab.confusion(self.y_test, scores > threshold)
            got = (round(threshold, 4), m["tp"], m["fp"], m["fn"], m["tn"], m["precision"], m["accuracy"])
            self.assertEqual(got, expected[name], name)

    def test_prevalence_rows(self) -> None:
        expected = {
            3000: (0.0099, 0.895, 0.4639, 0.303, 0.6667, 0.0153, 0.9815),
            570: (0.05, 0.9081, 0.7116, 0.8333, 0.6667, 0.007, 0.9767),
            270: (0.1, 0.9221, 0.7609, 0.9091, 0.6667, 0.0074, 0.96),
            120: (0.2, 0.8669, 0.7821, 0.9524, 0.6667, 0.0083, 0.9267),
        }
        threshold = float(np.quantile(self.train_scores["Isolation forest"], 0.99))
        normal_idx = np.where(self.y_test == 0)[0]
        anomaly_idx = np.where(self.y_test == 1)[0]
        for n_negative, values in expected.items():
            chosen = np.random.default_rng(1).choice(normal_idx, size=n_negative, replace=False)
            idx = np.concatenate([chosen, anomaly_idx])
            y_sub = self.y_test[idx]
            s_sub = self.test_scores["Isolation forest"][idx]
            m = lab.confusion(y_sub, s_sub > threshold)
            got = (
                round(float(y_sub.mean()), 4),
                round(float(roc_auc_score(y_sub, s_sub)), 4),
                round(float(average_precision_score(y_sub, s_sub)), 4),
                m["precision"],
                m["recall"],
                m["fpr"],
                m["accuracy"],
            )
            self.assertEqual(got, values, n_negative)


if __name__ == "__main__":
    unittest.main()
