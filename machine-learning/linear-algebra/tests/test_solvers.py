"""Tests for the solver, neighbour and ridge helpers."""

from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import linalg_lab
import solvers


class TestSolvers(unittest.TestCase):
    def test_exact_solver_matches_the_hand_fit(self) -> None:
        design = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
        solution = solvers.exact_least_squares(design, np.array([2.0, 3.0, 5.0]))
        self.assertEqual(solution, [Fraction(1, 3), Fraction(3, 2)])

    def test_lstsq_keeps_digits_that_the_normal_equations_lose(self) -> None:
        base, y, _ = linalg_lab.diabetes_standardized()
        design = linalg_lab.with_duplicate(base, 1e-6, 0)
        truth = float(solvers.exact_least_squares(design, y)[1])
        lstsq = np.linalg.lstsq(design, y, rcond=None)[0][1]
        normal = np.linalg.solve(design.T @ design, design.T @ y)[1]
        self.assertLess(abs(lstsq - truth) / truth, 1e-7)
        self.assertGreater(abs(normal - truth), 1000 * abs(lstsq - truth))

    def test_ridge_zero_is_least_squares(self) -> None:
        _, y, design = linalg_lab.diabetes_standardized()
        plain = np.linalg.lstsq(design, y, rcond=None)[0]
        np.testing.assert_allclose(solvers.ridge(design, y, 0.0), plain, atol=1e-8)

    def test_standardising_improves_cosine_neighbours(self) -> None:
        report = solvers.neighbour_study()
        self.assertEqual(report["raw"]["nearest_same_label_count"], 519)
        self.assertEqual(report["standardised"]["nearest_same_label_count"], 541)
        self.assertLess(report["centred_cosine_minus_correlation"], 1e-12)


if __name__ == "__main__":
    unittest.main()
