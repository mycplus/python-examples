"""Tests for the repeated-run helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optim
import repeats

QUARTER = np.pi / 4
TURNED = np.array([[np.cos(QUARTER), -np.sin(QUARTER)], [np.sin(QUARTER), np.cos(QUARTER)]])
STARTS = np.array([[1.0, 1.0], [1.2, -0.5], [-0.3, 1.1]])


class TestRepeats(unittest.TestCase):
    def test_gradient_descent_ignores_orientation(self) -> None:
        for method, lr in (("gd", 0.009), ("momentum", 0.01)):
            aligned = repeats.valley_steps(method, lr, STARTS, np.eye(2))
            np.testing.assert_array_equal(aligned, repeats.valley_steps(method, lr, STARTS, TURNED))

    def test_adam_depends_on_orientation(self) -> None:
        aligned = np.median(repeats.valley_steps("adam", 0.1, STARTS, np.eye(2)))
        self.assertGreater(np.median(repeats.valley_steps("adam", 0.1, STARTS, TURNED)), aligned * 1.5)

    def test_adam_first_crossing_is_not_settling(self) -> None:
        settled = int(repeats.valley_steps("adam", 0.1, np.array([[1.0, 1.0]]), np.eye(2))[0])
        self.assertEqual(optim.run_quadratic("adam", 0.1)["steps"], 11)
        self.assertGreater(settled, 50)

    def test_saddle_holds_only_the_exact_start(self) -> None:
        saddle = repeats.saddle_study()
        self.assertIsNone(saddle["0.0"]["steps_to_minimum"])
        self.assertEqual(saddle["0.001"]["end"], [0.0, 1.0])
        self.assertEqual(saddle["-0.001"]["end"], [0.0, -1.0])

    def test_single_seed_matches_the_loop_version(self) -> None:
        design, y, _, _ = optim.diabetes_data()
        together = repeats.stochastic_finals(design, y, 0.0005, 1, epochs=2)[:, 0]
        alone, _ = optim.sgd_curve(design, y, 0.0005, epochs=2, seed=0)
        np.testing.assert_allclose(together, alone, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
