"""Tests for the LSTM cell, its gates and the delayed-recall model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments
import lstm


class TestHandCell(unittest.TestCase):
    def test_hand_values(self) -> None:
        result = lstm.step(lstm.TINY, lstm.INPUT, lstm.STATE, lstm.STATE)
        np.testing.assert_allclose(result["hidden"], [-0.05959411, 0.01717655], atol=1e-8)
        np.testing.assert_allclose(result["cell"], [-0.12285811, 0.02869821], atol=1e-8)

    def test_matches_torch(self) -> None:
        result = lstm.step(lstm.TINY, lstm.INPUT, lstm.STATE, lstm.STATE)
        hidden, cell = lstm.torch_step(lstm.TINY, lstm.INPUT, lstm.STATE, lstm.STATE)
        self.assertLess(float(np.max(np.abs(result["hidden"] - hidden))), 1e-12)
        self.assertLess(float(np.max(np.abs(result["cell"] - cell))), 1e-12)

    def test_gates_are_bounded(self) -> None:
        result = lstm.step(lstm.TINY, lstm.INPUT, lstm.STATE, lstm.STATE)
        for name in ("input", "forget", "output"):
            self.assertTrue(np.all(result[name] > 0) and np.all(result[name] < 1), name)
        self.assertTrue(np.all(np.abs(result["candidate"]) < 1))

    def test_cell_update_arithmetic(self) -> None:
        result = lstm.step(lstm.TINY, lstm.INPUT, lstm.STATE, lstm.STATE)
        expected = result["forget"] * lstm.STATE + result["input"] * result["candidate"]
        np.testing.assert_allclose(result["cell"], expected, atol=1e-15)


class TestModels(unittest.TestCase):
    def test_parameter_counts(self) -> None:
        torch.manual_seed(0)
        self.assertEqual(experiments.count_parameters(experiments.Recurrent()), 1153)
        torch.manual_seed(0)
        self.assertEqual(experiments.count_parameters(experiments.LongShortTerm()), 4513)

    def test_data_shapes(self) -> None:
        sequences, targets = experiments.make_data(12, 64, 1)
        self.assertEqual(tuple(sequences.shape), (64, 12, 1))
        self.assertTrue(torch.equal(targets, sequences[:, 0, 0]))

    def test_lstm_learns_a_short_delay(self) -> None:
        train_x, train_y = experiments.make_data(5, 256, 1)
        test_x, test_y = experiments.make_data(5, 128, 2)
        torch.manual_seed(0)
        model = experiments.LongShortTerm()
        experiments.train_model(model, train_x, train_y, epochs=150)
        self.assertLess(experiments.evaluate(model, test_x, test_y), 0.01)

    def test_gate_trace_shape(self) -> None:
        train_x, train_y = experiments.make_data(10, 128, 1)
        torch.manual_seed(0)
        model = experiments.LongShortTerm()
        experiments.train_model(model, train_x, train_y, epochs=20)
        trace = experiments.gate_trace(model, train_x, samples=4)
        self.assertEqual(len(trace["forget_mean"]), 10)
        self.assertEqual(len(trace["forget_max"]), 10)
        for mean, maximum in zip(trace["forget_mean"], trace["forget_max"]):
            self.assertGreaterEqual(maximum, mean)
            self.assertGreaterEqual(mean, 0.0)
            self.assertLessEqual(maximum, 1.0)


class TestReproducibility(unittest.TestCase):
    def test_same_seed_same_gate(self) -> None:
        torch.manual_seed(0)
        first = experiments.LongShortTerm()
        torch.manual_seed(0)
        second = experiments.LongShortTerm()
        self.assertTrue(torch.equal(first.rnn.weight_ih_l0, second.rnn.weight_ih_l0))


if __name__ == "__main__":
    unittest.main()
