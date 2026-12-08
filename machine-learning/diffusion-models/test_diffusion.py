"""Tests for the forward process, the reverse step and the 2D denoiser."""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import diffusion


class TestSchedule(unittest.TestCase):
    def test_length(self) -> None:
        self.assertEqual(len(diffusion.BETAS), diffusion.STEPS)
        self.assertEqual(len(diffusion.ALPHA_BARS), diffusion.STEPS)

    def test_alpha_bars_decrease(self) -> None:
        values = diffusion.ALPHA_BARS.tolist()
        self.assertTrue(all(first > second for first, second in itertools.pairwise(values)))

    def test_alpha_bar_range(self) -> None:
        self.assertLess(diffusion.alpha_bar(0), 1.0)
        self.assertGreater(diffusion.alpha_bar(diffusion.STEPS - 1), 0.0)


class TestForwardAndReverse(unittest.TestCase):
    def test_forward_values(self) -> None:
        xt = diffusion.forward_sample(diffusion.TINY_X0, diffusion.TINY_T, diffusion.TINY_EPS)
        bar = diffusion.alpha_bar(diffusion.TINY_T)
        expected = np.sqrt(bar) * diffusion.TINY_X0 + np.sqrt(1 - bar) * diffusion.TINY_EPS
        np.testing.assert_allclose(xt, expected, atol=1e-12)

    def test_numpy_matches_torch(self) -> None:
        xt = diffusion.forward_sample(diffusion.TINY_X0, diffusion.TINY_T, diffusion.TINY_EPS)
        torch_xt = diffusion.torch_forward_sample(
            torch.tensor(diffusion.TINY_X0, dtype=torch.float64),
            diffusion.TINY_T,
            torch.tensor(diffusion.TINY_EPS, dtype=torch.float64),
        ).numpy()
        np.testing.assert_allclose(xt, torch_xt, atol=1e-12)

    def test_reverse_matches_posterior(self) -> None:
        xt = diffusion.forward_sample(diffusion.TINY_X0, diffusion.TINY_T, diffusion.TINY_EPS)
        mean = diffusion.reverse_mean(xt, diffusion.TINY_T, diffusion.TINY_EPS)
        posterior = diffusion.posterior_mean(diffusion.TINY_X0, xt, diffusion.TINY_T)
        np.testing.assert_allclose(mean, posterior, atol=1e-12)


class TestModel(unittest.TestCase):
    def test_output_shape(self) -> None:
        torch.manual_seed(0)
        model = diffusion.Denoiser(hidden=16)
        output = model(torch.randn(5, 2), torch.randint(0, diffusion.STEPS, (5,)))
        self.assertEqual(tuple(output.shape), (5, 2))

    def test_sample_shape_and_finite(self) -> None:
        torch.manual_seed(0)
        model = diffusion.Denoiser(hidden=16)
        samples = diffusion.sample(model, 7, steps=10, seed=0)
        self.assertEqual(tuple(samples.shape), (7, 2))
        self.assertTrue(torch.isfinite(samples).all())

    def test_training_reduces_loss(self) -> None:
        points = diffusion.make_data(256, 1)
        _model, losses = diffusion.train_denoiser(points, steps=80)
        self.assertLess(sum(losses[-10:]) / 10, sum(losses[:10]) / 10)

    def test_data_shape(self) -> None:
        points = diffusion.make_data(300, 1)
        self.assertEqual(tuple(points.shape), (300, 2))


if __name__ == "__main__":
    unittest.main()
