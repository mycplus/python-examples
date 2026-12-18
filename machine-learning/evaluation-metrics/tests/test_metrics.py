"""Tests for the hand arithmetic, the imbalanced metrics and the regression ranking."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments
import metrics_lab


class TestHand(unittest.TestCase):
    def test_confusion_metrics(self) -> None:
        self.assertEqual(experiments.confusion(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])), (1, 1, 1, 1))
        self.assertEqual(round((8 + 86) / 100, 4), 0.94)
        self.assertEqual(round(8 / 10, 4), 0.8)
        self.assertEqual(round(8 / 12, 4), 0.6667)
        self.assertEqual(round(2 * 0.8 * (2 / 3) / (0.8 + 2 / 3), 4), 0.7273)
        self.assertEqual(round(((2 / 3) + (86 / 88)) / 2, 4), 0.822)

    def test_regression_metrics(self) -> None:
        actual = [10.0, 20.0, 30.0, 40.0]
        predicted = [12.0, 18.0, 33.0, 37.0]
        errors = [predicted_value - actual_value for predicted_value, actual_value in zip(predicted, actual)]
        self.assertEqual(errors, [2.0, -2.0, 3.0, -3.0])
        self.assertEqual(sum(abs(error) for error in errors) / 4, 2.5)
        self.assertEqual(sum(error * error for error in errors) / 4, 6.5)
        self.assertAlmostEqual((6.5) ** 0.5, 2.5495, places=4)
        self.assertEqual(round(1 - 26 / 500, 4), 0.948)


class TestClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.x_train, cls.x_test, cls.y_train, cls.y_test = metrics_lab.classification_data()
        cls.models = {name: model.fit(cls.x_train, cls.y_train) for name, model in metrics_lab.classifier_models().items()}
        cls.rows = {
            name: experiments.classification_metrics(cls.y_test, model.predict_proba(cls.x_test)[:, 1])
            for name, model in cls.models.items()
        }
        cls.prob = cls.models["logistic"].predict_proba(cls.x_test)[:, 1]

    def test_split_sizes_and_prevalence(self) -> None:
        self.assertEqual(self.x_train.shape, (2800, 10))
        self.assertEqual(self.x_test.shape, (1200, 10))
        self.assertEqual(int(self.y_test.sum()), 66)
        self.assertAlmostEqual(float(self.y_test.mean()), 0.055, places=3)

    def test_majority_baseline(self) -> None:
        row = self.rows["majority"]
        self.assertEqual(row["accuracy"], 0.945)
        self.assertEqual(row["balanced_accuracy"], 0.5)
        self.assertEqual(row["recall"], 0.0)
        self.assertEqual(row["pr_auc"], 0.055)
        self.assertEqual(row["roc_auc"], 0.5)
        self.assertEqual(row["log_loss"], 1.9824)
        self.assertEqual(row["brier"], 0.055)

    def test_logistic_metrics(self) -> None:
        row = self.rows["logistic"]
        self.assertEqual(row["accuracy"], 0.9508)
        self.assertEqual(row["balanced_accuracy"], 0.6101)
        self.assertEqual(row["precision"], 0.6522)
        self.assertEqual(row["recall"], 0.2273)
        self.assertEqual(row["f1"], 0.3371)
        self.assertEqual(row["roc_auc"], 0.8704)
        self.assertEqual(row["pr_auc"], 0.4689)
        self.assertEqual(row["log_loss"], 0.1481)
        self.assertEqual(row["brier"], 0.0387)

    def test_balanced_logistic_metrics(self) -> None:
        row = self.rows["logistic balanced"]
        self.assertEqual(row["accuracy"], 0.7858)
        self.assertEqual(row["balanced_accuracy"], 0.7939)
        self.assertEqual(row["recall"], 0.803)
        self.assertEqual(row["f1"], 0.292)

    def test_threshold_choice(self) -> None:
        grid = [
            experiments.threshold_row(self.y_test, self.prob, round(float(threshold), 2))
            for threshold in np.arange(0.01, 0.991, 0.01)
        ]
        best_f1 = max(grid, key=lambda row: (row["f1"], row["threshold"]))
        best_cost = min(grid, key=lambda row: (row["cost"], -row["threshold"]))
        at_half = next(row for row in grid if row["threshold"] == 0.5)
        self.assertEqual(best_f1["threshold"], 0.19)
        self.assertEqual(best_f1["f1"], 0.507)
        self.assertEqual(best_cost["threshold"], 0.11)
        self.assertEqual(best_cost["cost"], 0.2517)
        self.assertEqual(best_cost["fp"], 102)
        self.assertEqual(best_cost["fn"], 20)
        self.assertEqual(at_half["cost"], 0.4317)

    def test_recall_falls_as_threshold_rises(self) -> None:
        rows = [experiments.threshold_row(self.y_test, self.prob, threshold) for threshold in experiments.SWEEP]
        recalls = [row["recall"] for row in rows]
        self.assertEqual(recalls, sorted(recalls, reverse=True))
        self.assertGreater(recalls[0], recalls[-1])
        self.assertLessEqual(rows[-1]["precision"], 1.0)
        self.assertEqual(rows[-1]["precision"], 1.0)


class TestRegression(unittest.TestCase):
    def test_outlier_ranking_flips(self) -> None:
        x_train, x_test, y_train, y_test = metrics_lab.regression_outlier_data()
        rows = {}
        for name, model in metrics_lab.outlier_models().items():
            model.fit(x_train, y_train)
            predicted = model.predict(x_test)
            rows[name] = {
                "mae": float(np.mean(np.abs(y_test - predicted))),
                "rmse": float(np.sqrt(np.mean((y_test - predicted) ** 2))),
                "r2": float(1 - np.sum((y_test - predicted) ** 2) / np.sum((y_test - y_test.mean()) ** 2)),
            }
        self.assertLess(rows["Huber"]["mae"], rows["OLS"]["mae"])
        self.assertLess(rows["OLS"]["rmse"], rows["Huber"]["rmse"])
        self.assertGreater(rows["OLS"]["r2"], rows["Huber"]["r2"])
        self.assertEqual(round(rows["Huber"]["mae"], 4), 2.3405)
        self.assertEqual(round(rows["OLS"]["mae"], 4), 2.5277)
        self.assertEqual(round(rows["OLS"]["rmse"], 4), 5.7594)
        self.assertEqual(round(rows["Huber"]["rmse"], 4), 5.896)

    def test_diabetes_ranking_agrees(self) -> None:
        x_train, x_test, y_train, y_test = metrics_lab.diabetes_data()
        rows = {}
        for name in ("OLS", "Huber", "forest"):
            model = metrics_lab.diabetes_models()[name].fit(x_train, y_train)
            predicted = model.predict(x_test)
            rows[name] = {
                "mae": float(np.mean(np.abs(y_test - predicted))),
                "rmse": float(np.sqrt(np.mean((y_test - predicted) ** 2))),
            }
        ordered_mae = sorted(rows, key=lambda name: rows[name]["mae"])
        ordered_rmse = sorted(rows, key=lambda name: rows[name]["rmse"])
        self.assertEqual(ordered_mae, ["OLS", "Huber", "forest"])
        self.assertEqual(ordered_rmse, ["OLS", "Huber", "forest"])
        self.assertEqual(round(rows["OLS"]["mae"], 4), 44.6176)
        self.assertEqual(round(rows["OLS"]["rmse"], 4), 55.6518)


if __name__ == "__main__":
    unittest.main()
