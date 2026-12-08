"""Tests for the training-loop mechanics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import training
import transformer


class TestSchedule(unittest.TestCase):
    def test_constant(self) -> None:
        for step in (0, 10, 299):
            self.assertEqual(training.learning_rate(step, 0.05, "constant", 300, 50), 0.05)

    def test_warmup_start(self) -> None:
        self.assertAlmostEqual(
            training.learning_rate(0, 0.05, "warmup_cosine", 300, 50), 0.001
        )

    def test_peak_after_warmup(self) -> None:
        self.assertAlmostEqual(
            training.learning_rate(50, 0.05, "warmup_cosine", 300, 50), 0.05
        )

    def test_decays_to_near_zero(self) -> None:
        self.assertLess(training.learning_rate(299, 0.05, "warmup_cosine", 300, 50), 0.001)


class TestAccumulation(unittest.TestCase):
    def test_gradients_match(self) -> None:
        train_x, train_y = training.make_data(20, 64, 1)
        torch.manual_seed(0)
        model = transformer.TransformerRecall(hidden=16, heads=2, feed_forward=32)
        full = training.batch_gradients(model, train_x, train_y)
        accumulated = training.accumulated_gradients(model, train_x, train_y, 4)
        difference = max(
            float(torch.max(torch.abs(full[name] - accumulated[name]))) for name in full
        )
        self.assertLess(difference, 1e-5)

    def test_accumulated_training_matches_full_batch(self) -> None:
        train_x, train_y = training.make_data(10, 128, 1)
        torch.manual_seed(0)
        first = transformer.TransformerRecall(hidden=16, heads=2, feed_forward=32)
        full = training.train(first, train_x, train_y, steps=30, batch_size=64, learning_rate_value=0.01)
        torch.manual_seed(0)
        second = transformer.TransformerRecall(hidden=16, heads=2, feed_forward=32)
        accumulated = training.train(
            second,
            train_x,
            train_y,
            steps=30,
            batch_size=64,
            accumulation=4,
            learning_rate_value=0.01,
        )
        self.assertAlmostEqual(full["losses"][-1], accumulated["losses"][-1], places=6)


class TestTraining(unittest.TestCase):
    def test_loss_history_length(self) -> None:
        train_x, train_y = training.make_data(10, 64, 1)
        torch.manual_seed(0)
        model = transformer.TransformerRecall(hidden=16, heads=2, feed_forward=32)
        result = training.train(model, train_x, train_y, steps=20)
        self.assertEqual(len(result["losses"]), 20)

    def test_clipping_records_norms(self) -> None:
        train_x, train_y = training.make_data(10, 64, 1)
        torch.manual_seed(0)
        model = transformer.TransformerRecall(hidden=16, heads=2, feed_forward=32)
        result = training.train(model, train_x, train_y, steps=20, clip=1.0)
        self.assertEqual(len(result["norms"]), 20)
        self.assertTrue(all(value >= 0 for value in result["norms"]))

    def test_data_shapes(self) -> None:
        sequences, targets = training.make_data(12, 32, 1)
        self.assertEqual(tuple(sequences.shape), (32, 12, 1))
        self.assertTrue(torch.equal(targets, sequences[:, 0, 0]))


if __name__ == "__main__":
    unittest.main()
