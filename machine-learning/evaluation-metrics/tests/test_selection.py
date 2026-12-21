"""Tests for the validation-based selection helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import selection

LABELS = np.array([0, 0, 1, 1])
PROBS = np.array([0.1, 0.4, 0.3, 0.8])


class TestSelection(unittest.TestCase):
    def test_cost_counts_both_errors(self) -> None:
        # At 0.35 the 0.4 negative is a false alarm and the 0.3 positive is missed.
        self.assertAlmostEqual(selection.cost_per_row(LABELS, PROBS, 0.35, 10), (10 + 1) / 4)

    def test_cheapest_threshold_follows_the_ratio(self) -> None:
        # Expensive misses: catch both positives and accept one false alarm.
        self.assertLessEqual(selection.cheapest_threshold(LABELS, PROBS, 10), 0.3)
        self.assertAlmostEqual(
            selection.cost_per_row(LABELS, PROBS, selection.cheapest_threshold(LABELS, PROBS, 10), 10), 0.25
        )

    def test_three_way_split(self) -> None:
        x_train, x_val, x_test, y_train, y_val, y_test = selection.three_way(0)
        self.assertEqual((len(x_train), len(x_val), len(x_test)), (2400, 800, 800))
        self.assertEqual(int(y_train.sum() + y_val.sum() + y_test.sum()), 219)

    def test_zero_probability_dominates_log_loss(self) -> None:
        # One positive given probability 0 costs about 36 nats, the clipped logarithm.
        self.assertGreater(log_loss([1, 0], [0.0, 0.0], labels=[0, 1]), 18.0)


if __name__ == "__main__":
    unittest.main()
