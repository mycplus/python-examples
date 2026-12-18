"""Tests for the hand steps, the quadratic runs and the least-squares learning curves."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hand_check
import optim


class TestHand(unittest.TestCase):
    def test_w2_first_three_steps(self) -> None:
        for lr, expected in (
            (0.1, [0.8, 0.64, 0.512]),
            (0.9, [-0.8, 0.64, -0.512]),
            (1.0, [-1.0, 1.0, -1.0]),
            (1.1, [-1.2, 1.44, -1.728]),
        ):
            trajectory = optim.w2_trajectory(lr, steps=3)
            self.assertEqual([round(row["w"], 6) for row in trajectory], expected)
        self.assertEqual(round(optim.w2_trajectory(0.1, steps=1)[0]["loss"], 6), 0.64)

    def test_quadratic_steps(self) -> None:
        expected = [
            (0, [2.0, 1.0], 6.0),
            (1, [1.6, 0.6], 3.28),
            (2, [1.28, 0.36], 1.8976),
            (3, [1.024, 0.216], 1.141888),
        ]
        self.assertEqual(
            [(step, [round(v, 6) for v in w], round(loss, 6)) for step, w, loss in hand_check.quadratic_history()],
            expected,
        )


class TestLearningRate(unittest.TestCase):
    def test_w2_sweep(self) -> None:
        expected = {
            0.001: (0.904747, 1151),
            0.01: (0.36417, 114),
            0.1: (1.4e-05, 11),
            0.5: (0.0, 1),
            0.9: (1.4e-05, 11),
            1.0: (1.0, None),
            1.1: (9100.43815, None),
        }
        for lr, (loss, steps) in expected.items():
            trajectory = optim.w2_trajectory(lr)
            self.assertEqual(round(trajectory[-1]["loss"], 6), loss)
            self.assertEqual(optim.w2_steps_to_target(lr), steps)


class TestQuadratic(unittest.TestCase):
    def test_steps_and_losses(self) -> None:
        rows = {}
        for method, lr in (("gd", 0.005), ("gd", 0.009), ("gd", 0.01), ("momentum", 0.01), ("adam", 0.1)):
            rows[(method, lr)] = optim.run_quadratic(method, lr)
        self.assertIsNone(rows[("gd", 0.005)]["steps"])
        self.assertEqual(round(rows[("gd", 0.005)]["loss"], 6), 0.017951)
        self.assertEqual(rows[("gd", 0.009)]["steps"], 127)
        self.assertEqual(round(rows[("gd", 0.009)]["loss"], 6), 0.000699)
        self.assertIsNone(rows[("gd", 0.01)]["steps"])
        self.assertGreater(rows[("gd", 0.01)]["loss"], 99.0)
        self.assertEqual(rows[("momentum", 0.01)]["steps"], 45)
        self.assertEqual(rows[("adam", 0.1)]["steps"], 11)
        self.assertLess(rows[("momentum", 0.01)]["loss"], 1e-6)
        self.assertLess(rows[("adam", 0.1)]["loss"], 1e-6)


class TestLeastSquares(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.design, cls.y, cls.w_star, cls.optimal = optim.diabetes_data()

    def test_data_and_optimum(self) -> None:
        self.assertEqual(self.design.shape, (442, 11))
        self.assertEqual(round(self.optimal, 4), 53.4761)
        eigen = np.linalg.eigvalsh(self.design.T @ self.design / len(self.y))
        self.assertEqual(round(float(eigen[0]), 4), 0.0086)
        self.assertEqual(round(float(eigen[-1]), 4), 4.0242)

    def test_batch_curve(self) -> None:
        curve, updates = optim.batch_curve(self.design, self.y, 0.2)
        self.assertEqual(len(curve), 200)
        self.assertEqual(updates, 1)
        self.assertEqual(optim.first_below(curve), 7)
        self.assertEqual(round(curve[-1], 4), 53.5292)

    def test_batch_diverges_at_high_rate(self) -> None:
        with np.errstate(over="ignore", invalid="ignore"):
            curve, _ = optim.batch_curve(self.design, self.y, 0.3)
        self.assertGreater(curve[-1], 1000.0)

    def test_minibatch_curve(self) -> None:
        curve, updates = optim.minibatch_curve(self.design, self.y, 0.02)
        self.assertEqual(len(curve), 200)
        self.assertEqual(updates, 14)
        self.assertEqual(optim.first_below(curve), 6)
        self.assertEqual(round(curve[-1], 4), 53.5554)

    def test_sgd_curve(self) -> None:
        curve, updates = optim.sgd_curve(self.design, self.y, 0.0005)
        self.assertEqual(len(curve), 200)
        self.assertEqual(updates, 442)
        self.assertEqual(optim.first_below(curve), 8)
        self.assertEqual(round(curve[-1], 4), 53.548)


if __name__ == "__main__":
    unittest.main()
