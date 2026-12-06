"""Tests for the convolution and the digit classifiers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import conv
import train


class TestConvolution(unittest.TestCase):
    def test_hand_output(self) -> None:
        output = conv.conv2d_valid(conv.IMAGE, conv.KERNEL)
        expected = np.array([[-2, 0, 1], [-1, -3, 1], [0, -2, 0]], dtype=float)
        np.testing.assert_allclose(output, expected)

    def test_torch_agrees(self) -> None:
        output = conv.conv2d_valid(conv.IMAGE, conv.KERNEL)
        torch_output = conv.conv2d_torch(conv.IMAGE, conv.KERNEL)
        self.assertLess(float(np.max(np.abs(output - torch_output))), 1e-12)

    def test_output_shape(self) -> None:
        image = np.zeros((8, 8))
        kernel = np.ones((3, 3))
        self.assertEqual(conv.conv2d_valid(image, kernel).shape, (6, 6))

    def test_vertical_edge_is_detected(self) -> None:
        image = np.array([[0, 0, 5, 5, 5], [0, 0, 5, 5, 5], [0, 0, 5, 5, 5]])
        kernel = np.array([[1, 0, -1]] * 3, dtype=float)
        output = conv.conv2d_valid(image, kernel)
        self.assertEqual(output.shape, (1, 3))
        self.assertEqual(float(output[0, 0]), -15.0)
        self.assertGreater(float(np.max(np.abs(output))), 0.0)

    def test_kernel_larger_than_image_raises(self) -> None:
        with self.assertRaises(ValueError):
            conv.conv2d_valid(np.zeros((3, 3)), np.zeros((5, 5)))


class TestModels(unittest.TestCase):
    def test_parameter_counts(self) -> None:
        cnn = train.build(train.CNN)
        mlp = train.build(train.MLP)
        self.assertEqual(train.count_parameters(cnn), 1898)
        self.assertEqual(train.count_parameters(mlp), 4810)

    def test_first_layer_filters(self) -> None:
        cnn = train.build(train.CNN)
        self.assertEqual(tuple(cnn.conv1.weight.shape), (8, 1, 3, 3))

    def test_build_is_reproducible(self) -> None:
        first = train.build(train.CNN)
        second = train.build(train.CNN)
        self.assertTrue(torch.equal(first.conv1.weight, second.conv1.weight))

    def test_shift_moves_pixels_right(self) -> None:
        images = torch.zeros(1, 1, 4, 4)
        images[0, 0, 1, 1] = 1.0
        moved = train.shifted(images)
        self.assertEqual(float(moved[0, 0, 1, 2]), 1.0)
        self.assertEqual(float(moved[0, 0, 1, 1]), 0.0)


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_x, cls.test_x, cls.train_y, cls.test_y, _, _, _, _ = train.digits_data()

    def test_loss_falls(self) -> None:
        model = train.build(train.CNN)
        history = train.train_model(model, self.train_x, self.train_y, epochs=10)
        self.assertGreater(history[0], history[-1])

    def test_cnn_learns_digits(self) -> None:
        model = train.build(train.CNN)
        train.train_model(model, self.train_x, self.train_y, epochs=25)
        self.assertGreater(train.evaluate(model, self.test_x, self.test_y), 0.85)

    def test_relu_conv_output_is_non_negative(self) -> None:
        model = train.build(train.CNN)
        with torch.no_grad():
            maps = torch.relu(model.conv1(self.test_x[0:1]))
        self.assertGreaterEqual(float(maps.min()), 0.0)


if __name__ == "__main__":
    unittest.main()
