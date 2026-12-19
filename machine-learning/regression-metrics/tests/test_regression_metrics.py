"""Tests for the hand arithmetic, baselines, outlier sensitivity, R-squared scaling and adjusted R-squared."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hand_check
import regression_lab as lab


class TestHand(unittest.TestCase):
    def test_four_metrics_by_hand(self) -> None:
        rows = {name: hand_check.metrics([1, 2, 3, 4], pred) for name, pred in (
            ("good", [1.2, 1.9, 3.1, 3.8]),
            ("bad", [2.0, 1.0, 5.0, 2.0]),
            ("mean_baseline", [2.5, 2.5, 2.5, 2.5]),
        )}
        self.assertAlmostEqual(rows["good"]["mae"], 0.15, places=10)
        self.assertAlmostEqual(rows["good"]["mse"], 0.025, places=10)
        self.assertAlmostEqual(rows["good"]["rmse"], 0.1581, places=4)
        self.assertAlmostEqual(rows["good"]["r2"], 0.98, places=10)
        self.assertAlmostEqual(rows["bad"]["mae"], 1.5, places=10)
        self.assertAlmostEqual(rows["bad"]["mse"], 2.5, places=10)
        self.assertAlmostEqual(rows["bad"]["rmse"], 1.5811, places=4)
        self.assertAlmostEqual(rows["bad"]["r2"], -1.0, places=10)
        self.assertAlmostEqual(rows["mean_baseline"]["mae"], 1.0, places=10)
        self.assertAlmostEqual(rows["mean_baseline"]["mse"], 1.25, places=10)
        self.assertAlmostEqual(rows["mean_baseline"]["rmse"], 1.118, places=4)
        self.assertAlmostEqual(rows["mean_baseline"]["r2"], 0.0, places=10)
        self.assertAlmostEqual(rows["good"]["sst"], 5.0, places=10)

    def test_perfect_and_mean(self) -> None:
        y = np.array([4.0, 8.0, 12.0])
        perfect = hand_check.metrics(y, y)
        self.assertEqual(perfect["mae"], 0.0)
        self.assertEqual(perfect["rmse"], 0.0)
        self.assertEqual(perfect["r2"], 1.0)
        mean = hand_check.metrics(y, np.full(3, y.mean()))
        self.assertAlmostEqual(mean["r2"], 0.0, places=12)


class TestDelivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = lab.delivery_data()
        cls.y_test = cls.d["y_test"]
        cls.pred = cls.d["pred"]

    def test_data_and_fit(self) -> None:
        self.assertEqual(len(self.d["y"]), 200)
        self.assertEqual(len(self.d["train"]), 150)
        self.assertEqual(len(self.d["test"]), 50)
        self.assertEqual(round(float(self.d["coef"][0]), 4), 15.2543)
        self.assertEqual(round(float(self.d["coef"][1]), 4), 2.4431)
        self.assertEqual(round(self.d["train_mean"], 4), 28.9442)
        self.assertEqual(round(self.d["train_median"], 4), 29.595)
        self.assertEqual(round(self.d["test_mean"], 4), 26.4151)
        self.assertEqual(round(self.d["test_median"], 4), 25.1762)
        self.assertEqual(round(self.d["test_sd"], 4), 7.6463)
        self.assertEqual(self.d["outlier_index"], 21)
        self.assertEqual(round(float(self.y_test[21]), 4), 26.3513)
        self.assertEqual(round(float(self.pred[21]), 4), 30.289)

    def test_clean_metrics(self) -> None:
        m = lab.metrics(self.y_test, self.pred)
        self.assertEqual(round(m["mae"], 4), 1.7874)
        self.assertEqual(round(m["mse"], 4), 5.0268)
        self.assertEqual(round(m["rmse"], 4), 2.2421)
        self.assertEqual(round(m["r2"], 4), 0.914)

    def test_baselines(self) -> None:
        names = ["training mean", "training median", "test mean", "test median"]
        constants = [self.d["train_mean"], self.d["train_median"], self.d["test_mean"], self.d["test_median"]]
        metrics = [lab.metrics(self.y_test, np.full(50, c)) for c in constants]
        self.assertEqual([round(m["mae"], 4) for m in metrics], [6.9979, 7.2, 6.5124, 6.4607])
        self.assertEqual([round(m["rmse"], 4) for m in metrics], [8.0537, 8.2812, 7.6463, 7.746])
        self.assertEqual([round(m["r2"], 4) for m in metrics], [-0.1094, -0.173, 0.0, -0.0263])
        self.assertLess(metrics[3]["mae"], metrics[2]["mae"])
        self.assertLess(metrics[2]["mse"], metrics[3]["mse"])
        self.assertEqual(names[2], "test mean")

    def test_one_outlier(self) -> None:
        expected = {
            0: (1.7874, 5.0268, 2.2421, 0.914),
            20: (2.0299, 9.8766, 3.1427, 0.8509),
            40: (2.4299, 30.7265, 5.5431, 0.6575),
            60: (2.8299, 67.5763, 8.2205, 0.4756),
        }
        for added, values in expected.items():
            y = self.y_test.copy()
            y[21] += added
            m = lab.metrics(y, self.pred)
            self.assertEqual((round(m["mae"], 4), round(m["mse"], 4), round(m["rmse"], 4), round(m["r2"], 4)), values)
        self.assertAlmostEqual(2.4299 - 1.7874, 0.6425, places=4)
        self.assertAlmostEqual(5.5431 - 2.2421, 3.301, places=4)
        self.assertAlmostEqual(5.5431 - 2.2421, 5.14 * (2.4299 - 1.7874), places=2)

    def test_outlier_constants(self) -> None:
        y = self.y_test.copy()
        y[21] += 40
        mean_m = lab.metrics(y, np.full(50, y.mean()))
        median_m = lab.metrics(y, np.full(50, np.median(y)))
        self.assertEqual(round(mean_m["mae"], 4), 7.3636)
        self.assertEqual(round(mean_m["rmse"], 4), 9.4723)
        self.assertEqual(round(mean_m["r2"], 4), 0.0)
        self.assertEqual(round(median_m["mae"], 4), 7.2607)
        self.assertEqual(round(median_m["rmse"], 4), 9.6892)
        self.assertEqual(round(median_m["r2"], 4), -0.0463)
        self.assertLess(median_m["mae"], mean_m["mae"])
        self.assertLess(mean_m["mse"], median_m["mse"])


class TestR2Scale(unittest.TestCase):
    def test_same_errors_different_r2(self) -> None:
        rows = {row["name"]: row for row in lab.r2_scale_data()}
        for name in ("sd10", "sd20"):
            self.assertEqual(round(rows[name]["mae"], 4), 3.8924)
            self.assertEqual(round(rows[name]["mse"], 4), 25.0)
            self.assertEqual(round(rows[name]["rmse"], 4), 5.0)
        self.assertEqual(round(rows["sd10"]["r2"], 4), 0.75)
        self.assertEqual(round(rows["sd20"]["r2"], 4), 0.9375)
        self.assertEqual(round(rows["sd10"]["target_sd"], 4), 10.0)
        self.assertEqual(round(rows["sd20"]["target_sd"], 4), 20.0)


class TestAdjusted(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = lab.adjusted_data()
        cls.rows = cls.d["rows"]

    def test_adjusted_values(self) -> None:
        expected = {
            0: (0.7934, 0.788, 1.8214, 0.8363),
            5: (0.7965, 0.7767, 1.9397, 0.8143),
            10: (0.8018, 0.7663, 2.1697, 0.7677),
            20: (0.8292, 0.7633, 2.627, 0.6594),
        }
        for row in self.rows:
            self.assertEqual(
                (round(row["r2_train"], 4), round(row["adjusted_r2_train"], 4), round(row["rmse_test"], 4), round(row["r2_test"], 4)),
                expected[row["noise_features"]],
            )

    def test_train_rises_while_adjusted_and_test_fall(self) -> None:
        train = [row["r2_train"] for row in self.rows]
        adjusted = [row["adjusted_r2_train"] for row in self.rows]
        test = [row["r2_test"] for row in self.rows]
        self.assertEqual(train, sorted(train))
        self.assertEqual(adjusted, sorted(adjusted, reverse=True))
        self.assertEqual(test, sorted(test, reverse=True))
        self.assertGreater(train[-1], train[0])
        self.assertLess(adjusted[-1], adjusted[0])
        self.assertLess(test[-1], test[0])

    def test_rmse_and_r2_rank_identically(self) -> None:
        by_rmse = sorted(self.rows, key=lambda row: row["rmse_test"])
        by_r2 = sorted(self.rows, key=lambda row: -row["r2_test"])
        self.assertEqual([row["noise_features"] for row in by_rmse], [0, 5, 10, 20])
        self.assertEqual([row["noise_features"] for row in by_r2], [0, 5, 10, 20])

    def test_r2_mse_identity(self) -> None:
        for row in self.rows:
            test_y = np.array([0.0, 1.0, 2.0, 3.0])
            pred = np.array([0.0, 1.0, 2.0, 3.0])
            m = lab.metrics(test_y, pred)
            self.assertEqual(m["r2"], 1.0)
        self.assertAlmostEqual(0.914, 1 - 5.0268 / (7.6463**2), places=3)


if __name__ == "__main__":
    unittest.main()
