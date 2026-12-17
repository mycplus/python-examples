"""Tests for the from-scratch AdaBoost, its weights and its agreement with sklearn."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import adaboost


def sklearn_model(features, labels, n_estimators):
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=0),
        n_estimators=n_estimators,
        random_state=0,
    ).fit(features, labels)


class TestTiny(unittest.TestCase):
    def test_errors_and_alphas_match_sklearn(self) -> None:
        scratch = adaboost.train_adaboost(adaboost.TINY_X, adaboost.TINY_Y, n_estimators=3)
        library = sklearn_model(adaboost.TINY_X, adaboost.TINY_Y, 3)
        np.testing.assert_allclose(scratch["errors"], library.estimator_errors_, atol=1e-12)
        np.testing.assert_allclose(scratch["alphas"], library.estimator_weights_, atol=1e-12)

    def test_vote_matches_sklearn(self) -> None:
        scratch = adaboost.train_adaboost(adaboost.TINY_X, adaboost.TINY_Y, n_estimators=3)
        library = sklearn_model(adaboost.TINY_X, adaboost.TINY_Y, 3)
        np.testing.assert_array_equal(adaboost.vote(scratch, adaboost.TINY_X), library.predict(adaboost.TINY_X))

    def test_weights_sum_to_one(self) -> None:
        scratch = adaboost.train_adaboost(adaboost.TINY_X, adaboost.TINY_Y, n_estimators=3)
        for weights in scratch["weights"]:
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)

    def test_misclassified_rows_get_more_weight(self) -> None:
        scratch = adaboost.train_adaboost(adaboost.TINY_X, adaboost.TINY_Y, n_estimators=1)
        weights = scratch["first_weights"]
        predicted = scratch["stumps"][0].predict(adaboost.TINY_X)
        wrong = predicted != adaboost.TINY_Y
        self.assertTrue(wrong.any())
        self.assertGreater(float(weights[wrong].min()), float(weights[~wrong].max()))

    def test_first_alpha_formula(self) -> None:
        scratch = adaboost.train_adaboost(adaboost.TINY_X, adaboost.TINY_Y, n_estimators=1)
        error = scratch["errors"][0]
        self.assertAlmostEqual(scratch["alphas"][0], float(np.log((1 - error) / error)), places=12)
        self.assertAlmostEqual(scratch["alphas"][0], float(np.log(3.0)), places=8)

    def test_first_round_is_two_of_eight(self) -> None:
        scratch = adaboost.train_adaboost(adaboost.TINY_X, adaboost.TINY_Y, n_estimators=3)
        np.testing.assert_allclose(scratch["errors"], [0.25, 1 / 6, 0.3], atol=1e-12)


class TestBreast(unittest.TestCase):
    def test_split_shapes(self) -> None:
        x_train, x_test, y_train, y_test = adaboost.load_split()
        self.assertEqual(tuple(x_train.shape), (398, 30))
        self.assertEqual(tuple(x_test.shape), (171, 30))
        self.assertEqual(len(y_train), 398)
        self.assertEqual(len(y_test), 171)

    def test_matches_sklearn_on_breast(self) -> None:
        x_train, x_test, y_train, y_test = adaboost.load_split()
        scratch = adaboost.train_adaboost(x_train, y_train, n_estimators=30)
        library = sklearn_model(x_train, y_train, 30)
        self.assertLess(float(np.max(np.abs(np.array(scratch["errors"]) - library.estimator_errors_))), 1e-12)
        self.assertLess(float(np.max(np.abs(np.array(scratch["alphas"]) - library.estimator_weights_))), 1e-12)
        predicted = adaboost.vote(scratch, x_test)
        np.testing.assert_array_equal(predicted, library.predict(x_test))
        self.assertEqual(accuracy_score(y_test, predicted), accuracy_score(y_test, library.predict(x_test)))

    def test_vote_is_binary(self) -> None:
        x_train, x_test, y_train, _ = adaboost.load_split()
        scratch = adaboost.train_adaboost(x_train, y_train, n_estimators=10)
        predicted = adaboost.vote(scratch, x_test)
        self.assertEqual(set(np.unique(predicted)), {0, 1})


if __name__ == "__main__":
    unittest.main()
