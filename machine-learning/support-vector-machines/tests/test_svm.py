"""Tests for the tiny SVM, the kernel, the data split and hinge loss."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import svm


class TestTinySVM(unittest.TestCase):
    def test_coefficients_and_margin(self) -> None:
        model = SVC(kernel="linear", C=1.0).fit(svm.TINY_X, svm.TINY_Y)
        np.testing.assert_allclose(model.coef_.ravel(), [-1.0, -1.0], atol=1e-8)
        self.assertAlmostEqual(float(model.intercept_[0]), 3.0, places=8)
        self.assertAlmostEqual(2.0 / float(np.linalg.norm(model.coef_)), np.sqrt(2.0), places=8)

    def test_support_vectors(self) -> None:
        model = SVC(kernel="linear", C=1.0).fit(svm.TINY_X, svm.TINY_Y)
        self.assertEqual(len(model.support_vectors_), 2)

    def test_decision_matches_manual(self) -> None:
        model = SVC(kernel="linear", C=1.0).fit(svm.TINY_X, svm.TINY_Y)
        manual = svm.TINY_X @ model.coef_.ravel() + model.intercept_[0]
        np.testing.assert_allclose(model.decision_function(svm.TINY_X), manual, atol=1e-10)
        np.testing.assert_allclose(manual, [-1.0, -2.0, -2.0, 1.0], atol=1e-8)


class TestKernel(unittest.TestCase):
    def test_rbf_manual_values(self) -> None:
        first = np.array([[1.0, 2.0], [0.0, 0.0]])
        second = np.array([[3.0, 0.0]])
        manual = svm.rbf_kernel_manual(first, second, 0.5).ravel()
        np.testing.assert_allclose(manual, [np.exp(-4.0), np.exp(-4.5)], atol=1e-12)

    def test_rbf_matches_sklearn(self) -> None:
        first = np.array([[1.0, 2.0], [0.0, 0.0]])
        second = np.array([[3.0, 0.0]])
        manual = svm.rbf_kernel_manual(first, second, 0.5).ravel()
        library = rbf_kernel(first, second, gamma=0.5).ravel()
        np.testing.assert_allclose(manual, library, atol=1e-12)

    def test_diagonal_is_one(self) -> None:
        points = np.array([[1.0, 2.0], [0.0, 0.0], [3.0, 0.0]])
        matrix = svm.rbf_kernel_manual(points, points, 0.5)
        np.testing.assert_allclose(np.diag(matrix), [1.0, 1.0, 1.0], atol=1e-12)


class TestDataAndLoss(unittest.TestCase):
    def test_split_shapes(self) -> None:
        x_train, x_test, raw_train, _raw_test, _y_train, _y_test, names = svm.load_split()
        self.assertEqual(tuple(x_train.shape), (398, 30))
        self.assertEqual(tuple(x_test.shape), (171, 30))
        self.assertEqual(tuple(raw_train.shape), (398, 30))
        self.assertEqual(len(names), 30)

    def test_scaled_features_are_centred(self) -> None:
        x_train, _, _, _, _, _, _ = svm.load_split()
        self.assertLess(float(np.abs(x_train.mean(axis=0)).max()), 1e-8)

    def test_hinge_loss_value(self) -> None:
        features = np.array([[1.0], [1.0], [1.0]])
        labels = np.array([1, 0, 1])
        weights = np.array([0.0])
        bias = 0.0
        # margins are 0, 0 and 0, so the hinge loss is 1 for every point
        self.assertAlmostEqual(svm.hinge_loss(features, labels, weights, bias), 1.0, places=8)

    def test_pegasos_training_reduces_hinge(self) -> None:
        x_train, _, _, _, y_train, _, _ = svm.load_split()
        initial = svm.hinge_loss(x_train, y_train, np.zeros(30), 0.0)
        weights, bias = svm.train_pegasos(x_train, y_train, epochs=10, lam=1e-2)
        final = svm.hinge_loss(x_train, y_train, weights, bias)
        self.assertLess(final, initial)


if __name__ == "__main__":
    unittest.main()
