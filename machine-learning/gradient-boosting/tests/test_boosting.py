"""Tests for the residual-fitting check and the datasets."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boosting


class TestTiny(unittest.TestCase):
    def setUp(self) -> None:
        self.model = GradientBoostingRegressor(
            n_estimators=3, learning_rate=0.5, max_depth=1, random_state=0
        ).fit(boosting.TINY_X, boosting.TINY_Y)

    def test_init_is_mean(self) -> None:
        initial = float(self.model.init_.constant_[0][0])
        self.assertAlmostEqual(initial, 6.75, places=10)
        np.testing.assert_allclose(self.model.init_.constant_.ravel(), [boosting.TINY_Y.mean()], atol=1e-12)

    def test_first_residuals(self) -> None:
        residuals = boosting.TINY_Y - float(self.model.init_.constant_[0][0])
        np.testing.assert_allclose(residuals, [-4.75, -3.75, -1.75, -0.75, 0.25, 2.25, 3.25, 5.25], atol=1e-12)

    def test_first_tree_leaf_means(self) -> None:
        tree = self.model.estimators_[0][0]
        predicted = tree.predict(boosting.TINY_X)
        np.testing.assert_allclose(predicted[:5], [-2.15] * 5, atol=1e-10)
        np.testing.assert_allclose(predicted[5:], [3.5833333333] * 3, atol=1e-8)

    def test_first_stage_reconstruction(self) -> None:
        initial = float(self.model.init_.constant_[0][0])
        tree = self.model.estimators_[0][0]
        manual = initial + 0.5 * tree.predict(boosting.TINY_X)
        staged = next(iter(self.model.staged_predict(boosting.TINY_X)))
        np.testing.assert_allclose(manual, staged, atol=1e-12)

    def test_full_reconstruction(self) -> None:
        initial = float(self.model.init_.constant_[0][0])
        manual = initial + 0.5 * sum(tree[0].predict(boosting.TINY_X) for tree in self.model.estimators_)
        np.testing.assert_allclose(manual, self.model.predict(boosting.TINY_X), atol=1e-12)

    def test_staged_length(self) -> None:
        staged = list(self.model.staged_predict(boosting.TINY_X))
        self.assertEqual(len(staged), 3)


class TestDatasets(unittest.TestCase):
    def test_diabetes_shapes(self) -> None:
        x_train, x_test, y_train, y_test = boosting.load_diabetes_split()
        self.assertEqual(tuple(x_train.shape), (309, 10))
        self.assertEqual(tuple(x_test.shape), (133, 10))
        self.assertEqual(len(y_train), 309)
        self.assertEqual(len(y_test), 133)

    def test_breast_shapes(self) -> None:
        x_train, x_test, _y_train, _y_test = boosting.load_breast_split()
        self.assertEqual(tuple(x_train.shape), (398, 30))
        self.assertEqual(tuple(x_test.shape), (171, 30))

    def test_boosting_beats_single_tree(self) -> None:
        x_train, x_test, y_train, y_test = boosting.load_diabetes_split()
        tree = DecisionTreeRegressor(random_state=0).fit(x_train, y_train)
        model = GradientBoostingRegressor(n_estimators=50, learning_rate=0.05, random_state=0).fit(x_train, y_train)
        self.assertLess(
            root_mean_squared_error(y_test, model.predict(x_test)),
            root_mean_squared_error(y_test, tree.predict(x_test)),
        )


if __name__ == "__main__":
    unittest.main()
