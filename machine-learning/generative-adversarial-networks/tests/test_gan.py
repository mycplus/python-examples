"""Tests for the GAN networks, data and coverage metric."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gan


class TestCoverage(unittest.TestCase):
    def test_all_modes(self) -> None:
        points = gan.CENTRES.repeat_interleave(50, dim=0)
        self.assertEqual(gan.coverage(points)["covered_modes"], 8)

    def test_single_mode(self) -> None:
        points = gan.CENTRES[0].repeat(100, 1)
        self.assertEqual(gan.coverage(points)["covered_modes"], 1)

    def test_share_sums_to_one(self) -> None:
        points = gan.CENTRES.repeat_interleave(10, dim=0)
        share = gan.coverage(points)["share"]
        self.assertAlmostEqual(sum(share), 1.0, places=5)

    def test_far_points_are_not_close(self) -> None:
        points = torch.full((50, 2), 20.0)
        self.assertEqual(gan.coverage(points)["close_share"], 0.0)


class TestNetworks(unittest.TestCase):
    def test_generator_shape(self) -> None:
        torch.manual_seed(0)
        generator = gan.Generator()
        output = generator(torch.randn(16, gan.NOISE))
        self.assertEqual(tuple(output.shape), (16, 2))

    def test_discriminator_shape(self) -> None:
        torch.manual_seed(0)
        discriminator = gan.Discriminator()
        output = discriminator(torch.randn(16, 2))
        self.assertEqual(tuple(output.shape), (16,))

    def test_data_shape(self) -> None:
        points = gan.make_data(500, 1)
        self.assertEqual(tuple(points.shape), (500, 2))
        distances = torch.cdist(points, gan.CENTRES).min(dim=1).values
        self.assertLess(float(distances.max()), 1.0)

    def test_training_history(self) -> None:
        generator, _discriminator, history = gan.train(0, steps=120)
        self.assertEqual(len(history), 2)
        self.assertIn("d_loss", history[-1])
        self.assertIn("covered", history[-1])
        self.assertEqual(tuple(generator(torch.randn(4, gan.NOISE)).shape), (4, 2))

    def test_noise_shape(self) -> None:
        noise = gan.make_noise(7, torch.Generator().manual_seed(0))
        self.assertEqual(tuple(noise.shape), (7, gan.NOISE))


if __name__ == "__main__":
    unittest.main()
