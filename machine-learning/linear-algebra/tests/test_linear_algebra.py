"""Tests for the hand arithmetic, the cosine shifts, least squares and the SVD."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments
import linalg_lab


class TestHand(unittest.TestCase):
    def test_vector_projection(self) -> None:
        u, v = [3, 4], [4, 0]
        self.assertEqual(sum(a * b for a, b in zip(u, v)), 12)
        self.assertEqual(round(12 / (5 * 4), 4), 0.6)
        projection = [12 / 16 * 4, 0.0]
        self.assertEqual(projection, [3.0, 0.0])
        residual = [0.0, 4.0]
        self.assertEqual(sum(a * b for a, b in zip(residual, v)), 0.0)

    def test_matrix_product(self) -> None:
        a = [[1, 2], [3, 4]]
        b = [[5, 6], [7, 8]]
        product = [[sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
        self.assertEqual(product, [[19, 22], [43, 50]])
        transpose = [list(row) for row in zip(*product)]
        flipped = [[sum(b[k][i] * a[j][k] for k in range(2)) for j in range(2)] for i in range(2)]
        self.assertEqual(transpose, flipped)

    def test_least_squares_by_hand(self) -> None:
        xs = np.array([1.0, 2.0, 3.0])
        ys = np.array([2.0, 3.0, 5.0])
        design = np.column_stack([np.ones(3), xs])
        coef = np.linalg.solve(design.T @ design, design.T @ ys)
        self.assertAlmostEqual(coef[0], 1 / 3, places=12)
        self.assertEqual(coef[1], 1.5)
        predicted = design @ coef
        np.testing.assert_allclose(predicted, [1.8333333333, 3.3333333333, 4.8333333333], atol=1e-9)
        errors = ys - predicted
        np.testing.assert_allclose(errors, [1 / 6, -1 / 3, 1 / 6], atol=1e-12)
        self.assertAlmostEqual(float(errors @ errors), 1 / 6, places=12)
        self.assertAlmostEqual(float(np.sum(errors)), 0.0, places=12)
        self.assertAlmostEqual(float(xs @ errors), 0.0, places=12)


class TestCosine(unittest.TestCase):
    def test_raw_and_standardised_rankings(self) -> None:
        x, _y, x_standard = linalg_lab.cancer_data()
        raw = linalg_lab.cosine_to(x, 0)
        z = linalg_lab.cosine_to(x_standard, 0)
        raw_order = np.argsort(-raw)
        z_order = np.argsort(-z)
        self.assertEqual(int(raw_order[1]), 368)
        self.assertEqual(round(float(raw[368]), 4), 0.9996)
        self.assertEqual(int(z_order[1]), 77)
        self.assertEqual(round(float(z[77]), 4), 0.9287)
        overlap = set(raw_order[1:11].tolist()) & set(z_order[1:11].tolist())
        self.assertEqual(len(overlap), 1)
        self.assertEqual(round(float(raw.mean()), 4), 0.9752)
        self.assertEqual(round(float(z.mean()), 4), -0.1192)

    def test_standardised_class_means_are_opposite(self) -> None:
        x, y, x_standard = linalg_lab.cancer_data()
        raw_means = experiments.cosine_between(x[y == 0].mean(axis=0), x[y == 1].mean(axis=0))
        z_means = experiments.cosine_between(x_standard[y == 0].mean(axis=0), x_standard[y == 1].mean(axis=0))
        self.assertEqual(round(raw_means, 4), 0.9943)
        self.assertEqual(round(z_means, 4), -1.0)


class TestLeastSquares(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base, cls.y, cls.design = linalg_lab.diabetes_standardized()
        cls.weights = linalg_lab.normal_equation(cls.design, cls.y)
        cls.residuals = cls.y - cls.design @ cls.weights

    def test_normal_equations_match_sklearn(self) -> None:
        from sklearn.linear_model import LinearRegression

        fitted = LinearRegression().fit(self.base, self.y)
        sklearn_weights = np.r_[fitted.intercept_, fitted.coef_]
        self.assertLess(float(np.max(np.abs(self.weights - sklearn_weights))), 1e-10)
        self.assertEqual(round(float(self.weights[1]), 6), -0.476121)
        self.assertLess(float(np.max(np.abs(self.design.T @ self.residuals))), 1e-9)
        self.assertEqual(round(float(self.residuals @ self.residuals), 2), 1263985.79)

    def test_condition_numbers(self) -> None:
        self.assertEqual(round(float(np.linalg.cond(self.design)), 2), 21.68)
        self.assertEqual(round(float(np.linalg.cond(self.design.T @ self.design)), 1), 470.1)

    def test_exact_duplicate_is_rank_deficient(self) -> None:
        duplicate = linalg_lab.with_duplicate(self.base, 0.0)
        self.assertEqual(int(np.linalg.matrix_rank(duplicate)), 11)
        self.assertEqual(duplicate.shape[1], 12)
        coef, *_ = np.linalg.lstsq(duplicate, self.y, rcond=None)
        self.assertEqual(round(float(coef[1]), 5), -0.23806)
        self.assertEqual(round(float(coef[-1]), 5), -0.23806)
        self.assertLess(float(np.max(np.abs(duplicate @ coef - self.design @ self.weights))), 1e-10)

    def test_near_duplicate_blows_up_coefficients(self) -> None:
        noisy = linalg_lab.with_duplicate(self.base, 1e-8)
        coef = np.linalg.solve(noisy.T @ noisy, noisy.T @ self.y)
        self.assertGreater(float(abs(coef[1])), 1e7)
        self.assertGreater(float(abs(coef[-1])), 1e7)
        self.assertLess(float(coef[1] * coef[-1]), 0.0)
        self.assertLess(float(np.max(np.abs(noisy @ coef - self.design @ self.weights))), 5.0)
        self.assertLess(float(np.sqrt(np.mean((self.y - noisy @ coef) ** 2))), 54.0)


class TestSVD(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, _, cls.x_standard = linalg_lab.cancer_data()
        cls.u, cls.s, cls.vt = np.linalg.svd(cls.x_standard, full_matrices=False)
        cls.ratios = cls.s**2 / np.sum(cls.s**2)
        cls.cumulative = np.cumsum(cls.ratios)

    def test_explained_variance(self) -> None:
        self.assertEqual(round(float(self.cumulative[0]), 4), 0.4427)
        self.assertEqual(round(float(self.cumulative[4]), 4), 0.8473)
        self.assertEqual(round(float(self.cumulative[9]), 4), 0.9516)
        self.assertEqual(round(float(self.cumulative[19]), 4), 0.9956)

    def test_reconstruction_error(self) -> None:
        self.assertEqual(round(linalg_lab.reconstruction_error(self.x_standard, 5), 4), 0.3907)
        self.assertEqual(round(linalg_lab.reconstruction_error(self.x_standard, 10), 4), 0.2201)
        self.assertEqual(round(linalg_lab.reconstruction_error(self.x_standard, 20), 4), 0.0665)
        for k in (1, 2, 3, 5, 10, 15, 20):
            self.assertAlmostEqual(linalg_lab.reconstruction_error(self.x_standard, k), float(np.sqrt(1 - self.cumulative[k - 1])), places=4)

    def test_pca_and_eigenvalues_agree(self) -> None:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=5).fit(self.x_standard)
        self.assertEqual(round(float(pca.explained_variance_ratio_.sum()), 4), 0.8473)
        eigenvalues = np.linalg.eigvalsh(np.cov(self.x_standard, rowvar=False))[::-1]
        np.testing.assert_allclose(eigenvalues[:5], self.s[:5] ** 2 / (len(self.x_standard) - 1), atol=1e-9)

    def test_storage(self) -> None:
        self.assertEqual(self.x_standard.nbytes, 136560)
        self.assertEqual(5 * (self.x_standard.shape[0] + self.x_standard.shape[1]) * 8, 23960)


if __name__ == "__main__":
    unittest.main()
