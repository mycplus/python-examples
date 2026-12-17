"""Tests for the digits split, tree voting, probability averaging and OOB."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import forest


class TestData(unittest.TestCase):
    def test_split_shapes(self) -> None:
        x_train, x_test, y_train, _y_test, images = forest.load_split()
        self.assertEqual(tuple(x_train.shape), (1257, 64))
        self.assertEqual(tuple(x_test.shape), (540, 64))
        self.assertEqual(tuple(y_train.shape), (1257,))
        self.assertEqual(len(images), 1797)

    def test_pixel_range(self) -> None:
        x_train, x_test, _, _, _ = forest.load_split()
        self.assertGreaterEqual(float(x_train.min()), 0.0)
        self.assertLessEqual(float(x_test.max()), 1.0)

    def test_ten_classes(self) -> None:
        _, _, y_train, _, _ = forest.load_split()
        self.assertEqual(len(np.unique(y_train)), 10)


class TestThreeTreeForest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        x_train, x_test, y_train, y_test, _ = forest.load_split()
        cls.model = RandomForestClassifier(n_estimators=3, max_features="sqrt", random_state=0).fit(x_train, y_train)
        cls.x_test = x_test
        cls.y_test = y_test

    def test_probability_is_tree_average(self) -> None:
        mean = np.mean([tree.predict_proba(self.x_test[:5]) for tree in self.model.estimators_], axis=0)
        np.testing.assert_allclose(mean, self.model.predict_proba(self.x_test[:5]), atol=1e-12)

    def test_majority_vote_matches_predict(self) -> None:
        vote = forest.tree_vote(self.model, self.x_test[:20])
        np.testing.assert_array_equal(vote, self.model.predict(self.x_test[:20]))

    def test_prediction_is_argmax(self) -> None:
        predicted = self.model.predict(self.x_test[:20])
        probabilities = self.model.predict_proba(self.x_test[:20])
        np.testing.assert_array_equal(predicted, self.model.classes_[probabilities.argmax(axis=1)])


class TestOutOfBag(unittest.TestCase):
    def test_manual_oob_matches_sklearn(self) -> None:
        x_train, _, y_train, _, _ = forest.load_split()
        model = RandomForestClassifier(n_estimators=100, random_state=0, oob_score=True).fit(x_train, y_train)
        self.assertAlmostEqual(forest.manual_oob(model, x_train, y_train), float(model.oob_score_), places=10)

    def test_oob_is_a_rate(self) -> None:
        x_train, _, y_train, _, _ = forest.load_split()
        model = RandomForestClassifier(n_estimators=20, random_state=0, oob_score=True).fit(x_train, y_train)
        value = forest.manual_oob(model, x_train, y_train)
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)

    def test_forest_has_requested_trees(self) -> None:
        x_train, _, y_train, _, _ = forest.load_split()
        model = RandomForestClassifier(n_estimators=7, random_state=0).fit(x_train, y_train)
        self.assertEqual(len(model.estimators_), 7)


if __name__ == "__main__":
    unittest.main()
