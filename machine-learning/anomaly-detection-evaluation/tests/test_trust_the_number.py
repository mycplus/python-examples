"""Tests for trust_the_number.py, with few draws so that CI stays quick."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import trust_the_number as trust


class TestTrust(unittest.TestCase):
    def test_precision_by_hand(self) -> None:
        self.assertAlmostEqual(trust.precision_at(0.01, 0.8, 0.02), 80 / (80 + 198))
        self.assertAlmostEqual(trust.precision_at(0.5, 0.8, 0.02), 0.8 / 0.82)

    def test_formula_agrees_with_counting(self) -> None:
        rows = trust.prevalence()
        self.assertAlmostEqual(rows["simulated, rate 0.02, share 0.01"], rows["0.02"]["0.01"], delta=0.01)

    def test_roc_auc_and_average_precision_disagree(self) -> None:
        rows = trust.ranking(draws=5)
        self.assertGreater(rows["steady"]["roc_auc"], rows["sharp"]["roc_auc"])
        self.assertGreater(rows["sharp"]["average_precision"], rows["steady"]["average_precision"] + 0.2)
        self.assertGreater(rows["sharp"]["found"]["100"], rows["steady"]["found"]["100"])
        self.assertLess(rows["sharp"]["found"]["2000"], rows["steady"]["found"]["2000"])

    def test_few_anomalies_give_wide_ranges(self) -> None:
        rows = trust.sample_size(counts=(30, 1000))
        self.assertGreater(rows["30"]["high"] - rows["30"]["low"], 0.25)
        self.assertLess(rows["1000"]["high"] - rows["1000"]["low"], 0.08)

    def test_cut_from_training_rows_is_too_low(self) -> None:
        rows = trust.threshold(sizes=(500,), draws=4)["500"]
        self.assertGreater(rows["One-class SVM"]["cut_from_training"], rows["One-class SVM"]["cut_from_fresh_rows"])

    def test_partial_labels_flatter_recall(self) -> None:
        rows = trust.partial_labels(draws=20)
        self.assertGreater(rows["recall_measured"], rows["recall_true"] + 0.3)
        self.assertLess(rows["precision_measured"], rows["precision_true"])

    def test_point_adjustment_rewards_random_alarms(self) -> None:
        row = trust.point_adjustment(rates=(0.02,), draws=20)["0.02"]
        self.assertLess(row["f1"], 0.06)
        self.assertGreater(row["f1_adjusted"], 0.6)

    def test_f1(self) -> None:
        self.assertAlmostEqual(trust.f1(np.array([True, True, False]), np.array([True, False, True])), 0.5)


if __name__ == "__main__":
    unittest.main()
