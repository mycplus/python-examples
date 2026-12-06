"""Tests for the from-scratch metrics against scikit-learn and hand calculations."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metrics


def fitted_scores():
    bunch = load_breast_cancer()
    train_x, test_x, train_y, test_y = train_test_split(
        bunch.data, bunch.target, test_size=0.25, random_state=0, stratify=bunch.target
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(train_x, train_y)
    return test_y, model.predict_proba(test_x)[:, 1]


class TestCountsAndRates(unittest.TestCase):
    def test_counts_sum_to_rows(self) -> None:
        truth = np.array([1, 0, 1, 1, 0, 0])
        score = np.array([0.9, 0.2, 0.6, 0.4, 0.7, 0.1])
        counts = metrics.confusion_counts(truth, score, 0.5)
        self.assertEqual(sum(counts.values()), len(truth))
        self.assertEqual(counts, {"tp": 2, "fp": 1, "fn": 1, "tn": 2})

    def test_threshold_equal_to_score_counts_positive(self) -> None:
        counts = metrics.confusion_counts([1, 0], [0.5, 0.5], 0.5)
        self.assertEqual(counts["tp"], 1)
        self.assertEqual(counts["fp"], 1)

    def test_hand_calculated_metrics(self) -> None:
        counts = {"tp": 50, "fp": 3, "fn": 3, "tn": 87}
        values = metrics.rates(counts)
        self.assertAlmostEqual(values["accuracy"], 137 / 143, places=12)
        self.assertAlmostEqual(values["precision"], 50 / 53, places=12)
        self.assertAlmostEqual(values["recall"], 50 / 53, places=12)
        self.assertAlmostEqual(values["specificity"], 87 / 90, places=12)
        self.assertAlmostEqual(values["f1"], 50 / 53, places=12)
        self.assertAlmostEqual(
            values["mcc"], (50 * 87 - 3 * 3) / np.sqrt(53 * 53 * 90 * 90), places=12
        )

    def test_zero_division_conventions(self) -> None:
        values = metrics.rates({"tp": 0, "fp": 0, "fn": 4, "tn": 6})
        self.assertEqual(values["precision"], 0.0)
        self.assertEqual(values["f1"], 0.0)
        values = metrics.rates({"tp": 0, "fp": 4, "fn": 0, "tn": 6})
        self.assertEqual(values["recall"], 0.0)
        self.assertEqual(values["mcc"], 0.0)

    def test_mcc_matches_sklearn(self) -> None:
        truth, scores = fitted_scores()
        prediction = (scores >= 0.5).astype(int)
        self.assertAlmostEqual(
            metrics.rates(metrics.confusion_counts(truth, scores))["mcc"],
            matthews_corrcoef(truth, prediction),
            places=12,
        )


class TestROC(unittest.TestCase):
    def test_perfect_and_reversed_rankings(self) -> None:
        truth = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(metrics.auc(*metrics.roc_points(truth, [0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(metrics.auc(*metrics.roc_points(truth, [0.9, 0.8, 0.2, 0.1])), 0.0)

    def test_constant_scores_give_half(self) -> None:
        truth = np.array([0, 1, 0, 1, 0, 1])
        fpr, tpr = metrics.roc_points(truth, np.full(6, 0.5))
        self.assertAlmostEqual(metrics.auc(fpr, tpr), 0.5, places=12)

    def test_curve_starts_and_ends_at_corners(self) -> None:
        truth, scores = fitted_scores()
        fpr, tpr = metrics.roc_points(truth, scores)
        self.assertEqual((fpr[0], tpr[0]), (0.0, 0.0))
        self.assertEqual((fpr[-1], tpr[-1]), (1.0, 1.0))

    def test_auc_matches_sklearn_with_ties(self) -> None:
        truth = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0])
        scores = np.array([0.2, 0.8, 0.8, 0.5, 0.5, 0.5, 0.9, 0.1, 0.9, 0.2])
        self.assertAlmostEqual(
            metrics.auc(*metrics.roc_points(truth, scores)),
            roc_auc_score(truth, scores),
            places=12,
        )


class TestPrecisionRecall(unittest.TestCase):
    def test_average_precision_matches_sklearn(self) -> None:
        truth, scores = fitted_scores()
        self.assertAlmostEqual(
            metrics.average_precision(truth, scores),
            average_precision_score(truth, scores),
            places=12,
        )

    def test_precision_and_recall_are_bounded_and_monotone(self) -> None:
        truth, scores = fitted_scores()
        precision, recall = metrics.pr_points(truth, scores)
        self.assertTrue(np.all((precision >= 0) & (precision <= 1)))
        self.assertTrue(np.all((recall >= 0) & (recall <= 1)))
        self.assertTrue(np.all(np.diff(recall) >= 0))

    def test_constant_scores_give_prevalence(self) -> None:
        truth = np.array([0, 0, 0, 1])
        self.assertAlmostEqual(
            metrics.average_precision(truth, np.full(4, 0.7)), 0.25, places=12
        )


class TestMultiClass(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        bunch = load_iris()
        train_x, test_x, train_y, test_y = train_test_split(
            bunch.data, bunch.target, test_size=0.25, random_state=0, stratify=bunch.target
        )
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        model.fit(train_x, train_y)
        cls.truth = test_y
        cls.prediction = model.predict(test_x)
        cls.labels = np.unique(bunch.target)

    def test_averages_match_sklearn(self) -> None:
        for average, ours in (
            ("macro", metrics.macro_scores),
            ("micro", metrics.micro_scores),
            ("weighted", metrics.weighted_scores),
        ):
            precision, recall, f1, _ = precision_recall_fscore_support(
                self.truth, self.prediction, average=average, zero_division=0
            )
            values = ours(self.truth, self.prediction, self.labels)
            self.assertAlmostEqual(values["precision"], precision, places=12)
            self.assertAlmostEqual(values["recall"], recall, places=12)
            self.assertAlmostEqual(values["f1"], f1, places=12)

    def test_micro_f1_equals_accuracy(self) -> None:
        values = metrics.micro_scores(self.truth, self.prediction, self.labels)
        self.assertAlmostEqual(values["f1"], float(np.mean(self.truth == self.prediction)), places=12)


class TestValidation(unittest.TestCase):
    def test_rejects_mismatched_lengths(self) -> None:
        with self.assertRaises(ValueError):
            metrics.confusion_counts([1, 0], [0.9])

    def test_rejects_non_binary_labels(self) -> None:
        with self.assertRaises(ValueError):
            metrics.confusion_counts([0, 2], [0.2, 0.8])

    def test_rejects_single_class(self) -> None:
        with self.assertRaises(ValueError):
            metrics.roc_points([1, 1, 1], [0.2, 0.5, 0.9])

    def test_rejects_non_finite_scores(self) -> None:
        with self.assertRaises(ValueError):
            metrics.confusion_counts([0, 1], [0.2, np.nan])


if __name__ == "__main__":
    unittest.main()
