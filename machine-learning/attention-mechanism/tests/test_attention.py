"""Tests for the attention computation and the recall model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import attention
import experiments


class TestHandAttention(unittest.TestCase):
    def test_scores(self) -> None:
        result = attention.attention(attention.QUERY, attention.KEY, attention.VALUE)
        expected = np.array([[0.70710678, 0.0, 0.70710678], [0.0, 0.70710678, 0.70710678]])
        np.testing.assert_allclose(result["scores"], expected, atol=1e-8)

    def test_weights_sum_to_one(self) -> None:
        result = attention.attention(attention.QUERY, attention.KEY, attention.VALUE)
        np.testing.assert_allclose(result["weights"].sum(axis=1), [1.0, 1.0], atol=1e-12)

    def test_output_values(self) -> None:
        result = attention.attention(attention.QUERY, attention.KEY, attention.VALUE)
        np.testing.assert_allclose(result["output"][0], [3.0, 4.0], atol=1e-8)

    def test_matches_torch(self) -> None:
        result = attention.attention(attention.QUERY, attention.KEY, attention.VALUE)
        weights, output = attention.torch_attention(
            attention.QUERY, attention.KEY, attention.VALUE
        )
        self.assertLess(float(np.max(np.abs(result["weights"] - weights))), 1e-12)
        self.assertLess(float(np.max(np.abs(result["output"] - output))), 1e-12)

    def test_scaling_prevents_saturation(self) -> None:
        dimension = 64
        query = np.ones((1, dimension))
        key = np.vstack([np.full(dimension, 0.3125), np.zeros(dimension)])
        value = np.array([[1.0], [0.0]])
        unscaled = attention.attention(query, key, value, scale=False)["weights"]
        scaled = attention.attention(query, key, value, scale=True)["weights"]
        self.assertGreater(float(unscaled[0, 0]), 0.9999)
        self.assertLess(float(scaled[0, 0]), 0.99)


class TestModel(unittest.TestCase):
    def test_parameter_count(self) -> None:
        torch.manual_seed(0)
        self.assertEqual(experiments.count_parameters(attention.AttentionRecall()), 7361)

    def test_weights_shape_and_sum(self) -> None:
        torch.manual_seed(0)
        model = attention.AttentionRecall(hidden=16)
        sequences, _ = experiments.make_data(12, 8, 1)
        with torch.no_grad():
            _, weights = model(sequences, return_weights=True)
        self.assertEqual(tuple(weights.shape), (8, 1, 12))
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(8, 1), atol=1e-6))

    def test_output_shape(self) -> None:
        torch.manual_seed(0)
        model = attention.AttentionRecall(hidden=16)
        sequences, _ = experiments.make_data(12, 8, 1)
        self.assertEqual(tuple(model(sequences).shape), (8,))

    def test_learns_a_short_delay(self) -> None:
        train_x, train_y = experiments.make_data(8, 128, 1)
        test_x, test_y = experiments.make_data(8, 64, 2)
        torch.manual_seed(0)
        model = attention.AttentionRecall(hidden=16)
        experiments.train_model(model, train_x, train_y, epochs=150)
        self.assertLess(experiments.evaluate(model, test_x, test_y), 1e-3)

    def test_attends_to_the_first_position(self) -> None:
        train_x, train_y = experiments.make_data(8, 128, 1)
        torch.manual_seed(0)
        model = attention.AttentionRecall(hidden=16)
        experiments.train_model(model, train_x, train_y, epochs=150)
        weights = experiments.attention_weights(model, train_x, samples=16)
        self.assertGreater(weights[0], 0.9)
        self.assertAlmostEqual(sum(weights), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
