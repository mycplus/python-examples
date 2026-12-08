"""Tests for the autoencoder, PCA baseline and denoising helper."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import autoencoder


class TestData(unittest.TestCase):
    def test_split_sizes(self) -> None:
        train_x, test_x, train_y, _test_y, images, labels = autoencoder.load_split()
        self.assertEqual(tuple(train_x.shape), (1257, 64))
        self.assertEqual(tuple(test_x.shape), (540, 64))
        self.assertEqual(int(train_y.min()), int(labels.min()))
        self.assertEqual(len(images), 1797)

    def test_range(self) -> None:
        train_x, _, _, _, _, _ = autoencoder.load_split()
        self.assertGreaterEqual(float(train_x.min()), 0.0)
        self.assertLessEqual(float(train_x.max()), 1.0)


class TestModels(unittest.TestCase):
    def test_output_shapes(self) -> None:
        torch.manual_seed(0)
        nonlinear = autoencoder.Autoencoder(latent=8, linear=False)
        linear = autoencoder.Autoencoder(latent=8, linear=True)
        sample = torch.rand(5, 64)
        self.assertEqual(tuple(nonlinear(sample).shape), (5, 64))
        self.assertEqual(tuple(linear(sample).shape), (5, 64))
        self.assertEqual(tuple(nonlinear.encode(sample).shape), (5, 8))

    def test_training_reduces_loss(self) -> None:
        train_x, _, _, _, _, _ = autoencoder.load_split()
        torch.manual_seed(0)
        model = autoencoder.Autoencoder(latent=8, linear=False)
        history = autoencoder.train(model, train_x, epochs=40)
        self.assertLess(sum(history[-5:]) / 5, sum(history[:5]) / 5)

    def test_pca_error_is_finite(self) -> None:
        train_x, test_x, _, _, _, _ = autoencoder.load_split()
        error = autoencoder.pca_error(train_x, test_x, 8)
        self.assertGreater(error, 0.0)
        self.assertLess(error, 0.2)


class TestNoise(unittest.TestCase):
    def test_noise_range_and_shape(self) -> None:
        tensor = torch.full((10, 64), 0.5)
        noisy = autoencoder.add_noise(tensor, 0.3, 3)
        self.assertEqual(noisy.shape, tensor.shape)
        self.assertGreaterEqual(float(noisy.min()), 0.0)
        self.assertLessEqual(float(noisy.max()), 1.0)

    def test_noise_changes_values(self) -> None:
        tensor = torch.zeros(10, 64)
        noisy = autoencoder.add_noise(tensor, 0.3, 3)
        self.assertGreater(float(noisy.sum()), 0.0)

    def test_denoiser_shape(self) -> None:
        torch.manual_seed(0)
        model = autoencoder.Autoencoder(latent=8, linear=False)
        noisy = autoencoder.add_noise(torch.rand(4, 64), 0.3, 1)
        self.assertEqual(tuple(model(noisy).shape), (4, 64))


if __name__ == "__main__":
    unittest.main()
