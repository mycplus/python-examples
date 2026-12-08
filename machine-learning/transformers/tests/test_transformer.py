"""Tests for the transformer block, layer norm and the ablations."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments
import transformer


class TestLayerNorm(unittest.TestCase):
    def test_manual_values(self) -> None:
        values = transformer.layer_norm(
            transformer.LAYER_INPUT, np.ones(4), np.zeros(4)
        )
        np.testing.assert_allclose(
            values, [-1.34163542, -0.44721181, 0.44721181, 1.34163542], atol=1e-8
        )

    def test_matches_torch(self) -> None:
        manual = transformer.layer_norm(transformer.LAYER_INPUT, np.ones(4), np.zeros(4))
        torch_values = transformer.torch_layer_norm(transformer.LAYER_INPUT)
        self.assertLess(float(np.max(np.abs(manual - torch_values))), 1e-12)

    def test_normalised_mean_and_variance(self) -> None:
        values = transformer.layer_norm(transformer.LAYER_INPUT, np.ones(4), np.zeros(4))
        self.assertAlmostEqual(float(values.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(values.var()), 1.0, places=3)


class TestBlock(unittest.TestCase):
    def test_output_shape(self) -> None:
        torch.manual_seed(0)
        model = transformer.TransformerRecall(hidden=8, heads=2, feed_forward=16)
        sequences = torch.rand(3, 12, 1)
        self.assertEqual(tuple(model(sequences).shape), (3,))

    def test_attention_weight_shape(self) -> None:
        torch.manual_seed(0)
        model = transformer.TransformerRecall(hidden=8, heads=4, feed_forward=16)
        sequences = torch.rand(5, 10, 1)
        with torch.no_grad():
            weights = model.attention_weights(sequences)
        self.assertEqual(tuple(weights.shape), (5, 4, 1, 10))

    def test_attention_weights_sum_to_one(self) -> None:
        torch.manual_seed(0)
        model = transformer.TransformerRecall(hidden=8, heads=4, feed_forward=16)
        sequences = torch.rand(5, 10, 1)
        with torch.no_grad():
            weights = model.attention_weights(sequences)
        sums = weights.sum(dim=-1)
        self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-5))

    def test_parameter_counts(self) -> None:
        torch.manual_seed(0)
        full = transformer.TransformerRecall()
        torch.manual_seed(0)
        no_ffn = transformer.TransformerRecall(use_ffn=False)
        torch.manual_seed(0)
        no_attention = transformer.TransformerRecall(use_attention=False)
        self.assertGreater(experiments.count_parameters(full), experiments.count_parameters(no_ffn))
        self.assertGreater(
            experiments.count_parameters(full), experiments.count_parameters(no_attention)
        )

    def test_no_attention_is_permutation_invariant_in_the_source(self) -> None:
        torch.manual_seed(0)
        model = transformer.TransformerRecall(hidden=8, heads=1, use_attention=False, residual=False)
        sequences = torch.rand(2, 10, 1)
        reversed_sequences = torch.flip(sequences, dims=[1])
        with torch.no_grad():
            first = model(sequences)
            second = model(reversed_sequences)
        self.assertLess(float(torch.max(torch.abs(first - second))), 1e-6)


class TestReproducibility(unittest.TestCase):
    def test_same_seed_same_weights(self) -> None:
        torch.manual_seed(0)
        first = transformer.TransformerRecall(hidden=8, heads=2)
        torch.manual_seed(0)
        second = transformer.TransformerRecall(hidden=8, heads=2)
        self.assertTrue(
            torch.equal(first.attention.in_proj_weight, second.attention.in_proj_weight)
        )


if __name__ == "__main__":
    unittest.main()
