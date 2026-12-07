"""Tests for the recurrent cell, the gradient chain and delayed recall."""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments
import rnn


class TestTinyCell(unittest.TestCase):
    def test_loss(self) -> None:
        loss, _ = rnn.forward(rnn.TINY, rnn.TINY_INPUT, rnn.TINY_TARGET)
        self.assertAlmostEqual(loss, 0.119861126936, places=11)

    def test_autograd_agrees(self) -> None:
        _, manual = rnn.gradients(rnn.TINY, rnn.TINY_INPUT, rnn.TINY_TARGET)
        _, torch_grads = rnn.torch_gradients(rnn.TINY, rnn.TINY_INPUT, rnn.TINY_TARGET)
        for name in manual:
            self.assertLess(float(np.max(np.abs(manual[name] - torch_grads[name]))), 1e-12, name)

    def test_finite_differences_agree(self) -> None:
        _, manual = rnn.gradients(rnn.TINY, rnn.TINY_INPUT, rnn.TINY_TARGET)
        numeric = rnn.finite_difference(rnn.TINY, rnn.TINY_INPUT, rnn.TINY_TARGET)
        for name in manual:
            self.assertLess(float(np.max(np.abs(manual[name] - numeric[name]))), 1e-8, name)

    def test_hidden_state_shape(self) -> None:
        _, cache = rnn.forward(rnn.TINY, rnn.TINY_INPUT, rnn.TINY_TARGET)
        self.assertEqual(cache["hidden"].shape, (4, 2))


class TestChain(unittest.TestCase):
    def test_decay_below_one(self) -> None:
        self.assertLess(rnn.linear_chain(0.5, 40), 1e-12)

    def test_growth_above_one(self) -> None:
        self.assertGreater(rnn.linear_chain(1.5, 40), 1e6)

    def test_unit_weight_is_flat(self) -> None:
        self.assertAlmostEqual(rnn.linear_chain(1.0, 80), 1.0)

    def test_monotone_decay(self) -> None:
        values = [rnn.linear_chain(0.9, steps) for steps in range(1, 30)]
        self.assertTrue(all(first > second for first, second in itertools.pairwise(values)))


class TestDelayedRecall(unittest.TestCase):
    def test_data_shapes(self) -> None:
        sequences, targets = experiments.make_data(10, 32, 1)
        self.assertEqual(tuple(sequences.shape), (32, 10, 1))
        self.assertTrue(torch.equal(targets, sequences[:, 0, 0]))

    def test_rnn_solves_a_short_delay(self) -> None:
        train_x, train_y = experiments.make_data(5, 256, 1)
        test_x, test_y = experiments.make_data(5, 128, 2)
        torch.manual_seed(0)
        model = experiments.Recurrent()
        experiments.train_model(model, train_x, train_y, epochs=150)
        self.assertLess(experiments.evaluate(model, test_x, test_y), 0.01)

    def test_rnn_struggles_where_a_flat_dense_model_succeeds(self) -> None:
        train_x, train_y = experiments.make_data(20, 256, 1)
        test_x, test_y = experiments.make_data(20, 128, 2)
        torch.manual_seed(0)
        recurrent = experiments.Recurrent()
        experiments.train_model(recurrent, train_x, train_y, epochs=150)
        torch.manual_seed(0)
        flat = experiments.DenseFlat(20)
        experiments.train_model(flat, train_x, train_y, epochs=150)
        self.assertGreater(
            experiments.evaluate(recurrent, test_x, test_y),
            experiments.evaluate(flat, test_x, test_y),
        )

    def test_causal_model_cannot_see_the_first_value(self) -> None:
        train_x, train_y = experiments.make_data(10, 256, 1)
        test_x, test_y = experiments.make_data(10, 128, 2)
        torch.manual_seed(0)
        causal = experiments.DenseCausal()
        experiments.train_model(causal, train_x, train_y, epochs=150)
        self.assertGreater(experiments.evaluate(causal, test_x, test_y), 0.05)


if __name__ == "__main__":
    unittest.main()
