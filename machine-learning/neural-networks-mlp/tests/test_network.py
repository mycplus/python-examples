"""Tests for the tiny network and the moons training run."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tiny
import train


class TestTinyForward(unittest.TestCase):
    def test_numpy_and_torch_agree(self) -> None:
        forward = tiny.forward_numpy(tiny.PARAMS, tiny.INPUT)
        tensors = tiny.torch_parameters(tiny.PARAMS)
        output = tiny.forward_torch(tensors, torch.tensor(tiny.INPUT, dtype=torch.float64))
        self.assertAlmostEqual(float(forward["output"][0]), float(output.item()), places=12)

    def test_relu_hand_computation(self) -> None:
        forward = tiny.forward_numpy(tiny.PARAMS, tiny.INPUT)
        np.testing.assert_allclose(forward["hidden"], [1.0, 0.0])

    def test_loss_matches(self) -> None:
        forward = tiny.forward_numpy(tiny.PARAMS, tiny.INPUT)
        self.assertAlmostEqual(tiny.loss_numpy(forward["output"]), 0.251929081345, places=11)


class TestGradientCheck(unittest.TestCase):
    def test_autograd_matches_central_differences(self) -> None:
        tensors = tiny.torch_parameters(tiny.PARAMS)
        x = torch.tensor(tiny.INPUT, dtype=torch.float64)
        y = torch.tensor([tiny.TARGET], dtype=torch.float64)
        output = tiny.forward_torch(tensors, x)
        loss = -(y * torch.log(output) + (1 - y) * torch.log(1 - output)).sum()
        loss.backward()
        analytic = {name: tensor.grad.numpy().copy() for name, tensor in tensors.items()}
        numeric = tiny.finite_difference(
            lambda: -(y * torch.log(tiny.forward_torch(tensors, x)) + (1 - y) * torch.log(1 - tiny.forward_torch(tensors, x))).sum(),
            tensors,
        )
        for name, value in analytic.items():
            self.assertLess(float(np.max(np.abs(value - numeric[name]))), 1e-8, name)

    def test_dead_relu_has_zero_gradient(self) -> None:
        tensors = tiny.torch_parameters(tiny.PARAMS)
        x = torch.tensor(tiny.INPUT, dtype=torch.float64)
        output = tiny.forward_torch(tensors, x)
        loss = -torch.log(output).sum()
        loss.backward()
        self.assertEqual(float(tensors["w1"].grad[0, 1]), 0.0)
        self.assertEqual(float(tensors["w1"].grad[1, 1]), 0.0)


class TestUpdate(unittest.TestCase):
    def test_update_is_learning_rate_times_gradient(self) -> None:
        tensors = tiny.torch_parameters(tiny.PARAMS)
        x = torch.tensor(tiny.INPUT, dtype=torch.float64)
        output = tiny.forward_torch(tensors, x)
        loss = -torch.log(output).sum()
        loss.backward()
        before = {name: tensor.detach().numpy().copy() for name, tensor in tensors.items()}
        with torch.no_grad():
            for tensor in tensors.values():
                tensor -= tiny.LEARNING_RATE * tensor.grad
        for name, tensor in tensors.items():
            expected = before[name] - tiny.LEARNING_RATE * tensor.grad.numpy()
            np.testing.assert_allclose(tensor.detach().numpy(), expected, atol=1e-15)


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_x, cls.test_x, cls.train_y, cls.test_y, _ = train.data()
        cls.model, cls.history = train.fit_mlp(cls.train_x, cls.train_y, 16, 2, 0, epochs=120)

    def test_shapes(self) -> None:
        self.assertEqual((len(self.train_x), len(self.test_x)), (700, 300))

    def test_loss_falls(self) -> None:
        self.assertGreater(self.history[0], self.history[-1])

    def test_mlp_beats_logistic(self) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score

        baseline = LogisticRegression(max_iter=1000).fit(self.train_x.numpy(), self.train_y.numpy())
        baseline_accuracy = accuracy_score(self.test_y.numpy(), baseline.predict(self.test_x.numpy()))
        self.assertGreater(train.accuracy(self.model, self.test_x, self.test_y), baseline_accuracy)

    def test_seed_reproduces(self) -> None:
        first, _ = train.fit_mlp(self.train_x, self.train_y, 8, 1, 3, epochs=30)
        second, _ = train.fit_mlp(self.train_x, self.train_y, 8, 1, 3, epochs=30)
        self.assertAlmostEqual(
            train.accuracy(first, self.test_x, self.test_y),
            train.accuracy(second, self.test_x, self.test_y),
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
