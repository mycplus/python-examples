"""Tests for the three-way split, the models, the noise dataset and the hand case."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hand_check
import protocol


class TestSplits(unittest.TestCase):
    def test_split_sizes(self) -> None:
        x, y = protocol.load_cancer()
        x_train, x_val, x_test, y_train, y_val, y_test = protocol.split_three(x, y, 0)
        self.assertEqual(x_train.shape, (341, 30))
        self.assertEqual(x_val.shape, (114, 30))
        self.assertEqual(x_test.shape, (114, 30))
        self.assertEqual(len(y_train) + len(y_val) + len(y_test), 569)

    def test_split_is_deterministic(self) -> None:
        x, y = protocol.load_cancer()
        first = protocol.split_three(x, y, 7)
        second = protocol.split_three(x, y, 7)
        third = protocol.split_three(x, y, 8)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
        self.assertFalse(np.array_equal(first[0], third[0]))

    def test_split_is_disjoint_and_complete(self) -> None:
        x = np.arange(100, dtype=float).reshape(-1, 1)
        y = np.array([0] * 50 + [1] * 50)
        x_train, x_val, x_test, _, _, _ = protocol.split_three(x, y, 0)
        train_ids = set(x_train[:, 0].astype(int))
        val_ids = set(x_val[:, 0].astype(int))
        test_ids = set(x_test[:, 0].astype(int))
        self.assertFalse(train_ids & val_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(val_ids & test_ids)
        self.assertEqual(train_ids | val_ids | test_ids, set(range(100)))


class TestModels(unittest.TestCase):
    def test_logistic_pipeline(self) -> None:
        x, y = protocol.load_cancer()
        x_train, x_val, _, y_train, y_val, _ = protocol.split_three(x, y, 0)
        model = protocol.logistic().fit(x_train, y_train)
        accuracy = float((model.predict(x_val) == y_val).mean())
        self.assertGreater(accuracy, 0.9)
        self.assertEqual(len(model.predict(x_val)), len(y_val))

    def test_knn_candidates(self) -> None:
        self.assertEqual(len(protocol.K_CANDIDATES), 30)
        self.assertEqual(protocol.K_CANDIDATES[0], 1)
        self.assertEqual(protocol.K_CANDIDATES[-1], 30)
        x, y = protocol.load_cancer()
        x_train, x_val, _, y_train, y_val, _ = protocol.split_three(x, y, 0)
        model = protocol.knn_model(5).fit(x_train, y_train)
        self.assertEqual(len(model.predict(x_val)), len(y_val))

    def test_noise_and_balanced_labels(self) -> None:
        noise = protocol.noise_matrix(569)
        self.assertEqual(noise.shape, (569, 500))
        labels = protocol.balanced_labels()
        self.assertEqual(len(labels), 569)
        self.assertEqual(int((labels == 0).sum()), 284)
        self.assertEqual(int((labels == 1).sum()), 285)


class TestHand(unittest.TestCase):
    def test_training_cannot_choose(self) -> None:
        self.assertEqual(hand_check.accuracy(hand_check.TRAIN_X, hand_check.TRAIN_Y, 4.5), 1.0)
        self.assertEqual(hand_check.accuracy(hand_check.TRAIN_X, hand_check.TRAIN_Y, 6.5), 1.0)

    def test_validation_selects_the_lower_threshold(self) -> None:
        self.assertEqual(hand_check.accuracy(hand_check.VAL_X, hand_check.VAL_Y, 4.5), 1.0)
        self.assertAlmostEqual(hand_check.accuracy(hand_check.VAL_X, hand_check.VAL_Y, 6.5), 2 / 3, places=12)
        self.assertAlmostEqual(hand_check.accuracy(hand_check.TEST_X, hand_check.TEST_Y, 4.5), 2 / 3, places=12)
        self.assertEqual(hand_check.accuracy(hand_check.TEST_X, hand_check.TEST_Y, 6.5), 1.0)

    def test_bookkeeping(self) -> None:
        train = set(hand_check.TRAIN_X)
        val = set(hand_check.VAL_X)
        test = set(hand_check.TEST_X)
        self.assertEqual(len(train), 6)
        self.assertEqual(len(val), 3)
        self.assertEqual(len(test), 3)
        self.assertFalse(train & val or train & test or val & test)
        self.assertEqual(train | val | test, set(range(1, 13)))


if __name__ == "__main__":
    unittest.main()
