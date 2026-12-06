"""Tests for the hand-written backward pass."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backprop
import experiment


class TestTinyGradients(unittest.TestCase):
    def test_loss_matches_the_forward_pass(self) -> None:
        loss, _ = backprop.loss_and_gradients(
            {name: value.copy() for name, value in backprop.TINY.items()},
            backprop.TINY_X,
            backprop.TINY_Y,
        )
        self.assertAlmostEqual(loss, 0.251929081345, places=11)

    def test_finite_differences_agree(self) -> None:
        params = {name: value.copy() for name, value in backprop.TINY.items()}
        errors = backprop.gradient_check(params, backprop.TINY_X, backprop.TINY_Y)
        for name, error in errors.items():
            self.assertLess(error, 1e-8, name)

    def test_autograd_agrees(self) -> None:
        params = {name: value.copy() for name, value in backprop.TINY.items()}
        _, manual = backprop.loss_and_gradients(params, backprop.TINY_X, backprop.TINY_Y)
        _, torch_grads, _ = experiment.torch_loss_and_gradients(
            params, backprop.TINY_X, backprop.TINY_Y
        )
        for name in manual:
            self.assertLess(float(np.max(np.abs(manual[name] - torch_grads[name]))), 1e-12, name)

    def test_dead_unit_has_zero_gradient(self) -> None:
        params = {name: value.copy() for name, value in backprop.TINY.items()}
        _, grads = backprop.loss_and_gradients(params, backprop.TINY_X, backprop.TINY_Y)
        self.assertEqual(float(grads["w1"][0, 1]), 0.0)
        self.assertEqual(float(grads["w1"][1, 1]), 0.0)

    def test_updating_moves_the_loss_down(self) -> None:
        params = {name: value.copy() for name, value in backprop.TINY.items()}
        before, grads = backprop.loss_and_gradients(params, backprop.TINY_X, backprop.TINY_Y)
        for name, value in params.items():
            params[name] = value - 0.1 * grads[name]
        after, _ = backprop.loss_and_gradients(params, backprop.TINY_X, backprop.TINY_Y)
        self.assertLess(after, before)


class TestDeepGradients(unittest.TestCase):
    def test_two_hidden_layers_agree_with_finite_differences(self) -> None:
        rng = np.random.default_rng(5)
        features = rng.normal(size=(6, 3))
        labels = (rng.random(6) < 0.5).astype(float)
        params = backprop.flatten(backprop.initialise([3, 4, 4, 2, 1], seed=2))
        errors = backprop.gradient_check(params, features, labels)
        for name, error in errors.items():
            self.assertLess(error, 1e-8, name)


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_x, cls.test_x, cls.train_y, cls.test_y = experiment.moons_data()
        cls.params = backprop.flatten(backprop.initialise([2, 16, 16, 1], seed=11))
        cls.history = backprop.train(cls.params, cls.train_x, cls.train_y, 0.1, 500)

    def test_loss_falls(self) -> None:
        self.assertGreater(self.history[0], self.history[-1])

    def test_accuracy_beats_chance(self) -> None:
        self.assertGreater(backprop.accuracy(self.params, self.test_x, self.test_y), 0.90)

    def test_manual_gradients_match_autograd_on_the_full_set(self) -> None:
        _, manual = backprop.loss_and_gradients(self.params, self.train_x, self.train_y)
        _, torch_grads, _ = experiment.torch_loss_and_gradients(
            self.params, self.train_x, self.train_y
        )
        for name in manual:
            self.assertLess(float(np.max(np.abs(manual[name] - torch_grads[name]))), 1e-12, name)

    def test_sign_flip_hurts(self) -> None:
        flipped = backprop.flatten(backprop.initialise([2, 16, 16, 1], seed=11))
        backprop.train(flipped, self.train_x, self.train_y, 0.1, 500, flip_first_layer=True)
        self.assertLess(
            backprop.accuracy(flipped, self.test_x, self.test_y),
            backprop.accuracy(self.params, self.test_x, self.test_y) - 0.10,
        )


class TestShapes(unittest.TestCase):
    def test_initialisation_shapes(self) -> None:
        layers = backprop.initialise([2, 5, 3, 1], seed=0)
        self.assertEqual(layers[0]["w"].shape, (2, 5))
        self.assertEqual(layers[1]["w"].shape, (5, 3))
        self.assertEqual(layers[2]["w"].shape, (3, 1))

    def test_reproducible_initialisation(self) -> None:
        first = backprop.initialise([2, 4, 1], seed=9)
        second = backprop.initialise([2, 4, 1], seed=9)
        self.assertTrue(np.array_equal(first[0]["w"], second[0]["w"]))


if __name__ == "__main__":
    unittest.main()
