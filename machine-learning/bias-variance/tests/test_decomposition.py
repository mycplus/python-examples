"""Tests for the bias-variance experiments."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import decomposition


class TestDecomposition(unittest.TestCase):
    def test_identity_holds(self) -> None:
        row = decomposition.decomposition(5, replicates=100)
        self.assertAlmostEqual(
            row["total"], row["bias_squared"] + row["variance"] + row["noise"], places=10
        )

    def test_simulation_matches_theory(self) -> None:
        row = decomposition.decomposition(3, replicates=100)
        self.assertAlmostEqual(row["simulated_mse"], row["total"], delta=0.02)

    def test_bias_falls_with_complexity(self) -> None:
        simple = decomposition.decomposition(1, replicates=100)
        flexible = decomposition.decomposition(9, replicates=100)
        self.assertGreater(simple["bias_squared"], flexible["bias_squared"])

    def test_variance_rises_with_complexity(self) -> None:
        simple = decomposition.decomposition(3, replicates=100)
        flexible = decomposition.decomposition(12, replicates=100)
        self.assertGreater(flexible["variance"], simple["variance"])

    def test_best_degree_is_interior(self) -> None:
        rows = [decomposition.decomposition(degree, replicates=80) for degree in (1, 3, 5, 9, 12)]
        best = min(rows, key=lambda row: row["total"])
        self.assertIn(best["degree"], (3, 5, 7))

    def test_reproducible(self) -> None:
        self.assertEqual(decomposition.decomposition(5, replicates=50), decomposition.decomposition(5, replicates=50))


class TestRidge(unittest.TestCase):
    def test_variance_falls_as_alpha_rises(self) -> None:
        low = decomposition.ridge_decomposition(1e-3, replicates=80)
        high = decomposition.ridge_decomposition(100.0, replicates=80)
        self.assertLess(high["variance"], low["variance"])

    def test_bias_rises_as_alpha_rises(self) -> None:
        low = decomposition.ridge_decomposition(1e-3, replicates=80)
        high = decomposition.ridge_decomposition(100.0, replicates=80)
        self.assertGreater(high["bias_squared"], low["bias_squared"])

    def test_identity_with_noise(self) -> None:
        row = decomposition.ridge_decomposition(1.0, replicates=50)
        self.assertAlmostEqual(
            row["total"], row["bias_squared"] + row["variance"] + decomposition.NOISE_SD**2, places=10
        )


class TestSamples(unittest.TestCase):
    def test_true_curve_bounds(self) -> None:
        self.assertLessEqual(float(decomposition.true_curve(decomposition.GRID).max()), 2.0)
        self.assertGreaterEqual(float(decomposition.true_curve(decomposition.GRID).min()), -2.0)

    def test_design_is_fixed(self) -> None:
        rng = np.random.default_rng(0)
        first_x, _ = decomposition.sample(30, rng)
        second_x, _ = decomposition.sample(30, rng)
        self.assertTrue(np.array_equal(first_x, second_x))

    def test_noise_scale(self) -> None:
        rng = np.random.default_rng(1)
        _, y = decomposition.sample(2000, rng)
        residual = y - decomposition.true_curve(np.linspace(0.05, 0.95, 2000))
        self.assertAlmostEqual(float(np.std(residual, ddof=1)), decomposition.NOISE_SD, delta=0.03)


class TestValidation(unittest.TestCase):
    def test_ridge_rejects_negative_alpha(self) -> None:
        with self.assertRaises(ValueError):
            decomposition.ridge_decomposition(-1.0, replicates=10)


if __name__ == "__main__":
    unittest.main()
