"""Tests for the NumPy distance matrix and the broadcasting demonstration."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from broadcasting_bug import (
    centre_by_column,
    centre_by_row_mistake,
    nearest,
)
from distance_matrix import (
    make_data,
    numpy_broadcast,
    numpy_matmul,
    python_loops,
    timed,
)


class TestDistance(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.a = rng.normal(size=(12, 5))
        self.b = rng.normal(size=(7, 5))

    def test_shapes(self) -> None:
        self.assertEqual(python_loops(self.a, self.b).shape, (12, 7))
        self.assertEqual(numpy_broadcast(self.a, self.b).shape, (12, 7))
        self.assertEqual(numpy_matmul(self.a, self.b).shape, (12, 7))

    def test_broadcast_matches_loops(self) -> None:
        np.testing.assert_allclose(
            numpy_broadcast(self.a, self.b), python_loops(self.a, self.b), atol=1e-12
        )

    def test_matmul_matches_loops(self) -> None:
        np.testing.assert_allclose(
            numpy_matmul(self.a, self.b), python_loops(self.a, self.b), atol=1e-10
        )

    def test_distance_to_self_is_zero(self) -> None:
        distances = numpy_broadcast(self.a, self.a)
        np.testing.assert_allclose(np.diag(distances), 0.0, atol=1e-12)

    def test_matmul_never_negative_under_sqrt(self) -> None:
        """The expansion can go slightly negative for near-identical points."""
        point = np.random.default_rng(1).normal(size=(1, 5))
        distances = numpy_matmul(point, point * (1 + 1e-12))
        self.assertTrue(np.isfinite(distances).all())
        self.assertGreaterEqual(float(distances.min()), 0.0)

    def test_default_rng_is_reproducible(self) -> None:
        first, second = make_data(), make_data()
        np.testing.assert_array_equal(first[0], second[0])
        first[0][0, 0] = 99.0
        self.assertNotEqual(first[0][0, 0], second[0][0, 0])


class TestTiming(unittest.TestCase):
    def test_timed_reports_median_within_range(self) -> None:
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(30, 4)), rng.normal(size=(20, 4))
        result = timed(numpy_broadcast, a, b)
        self.assertGreaterEqual(result["median_ms"], result["min_ms"])
        self.assertLessEqual(result["median_ms"], result["max_ms"])
        self.assertEqual(len(result["samples"]), 5)


class TestBroadcastingBug(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(2)
        self.reference = rng.normal(size=(40, 6)) + 3.0
        self.queries = rng.normal(size=(10, 6)) + 3.0

    def test_correct_centring_zeroes_columns(self) -> None:
        reference, _ = centre_by_column(self.reference, self.queries)
        np.testing.assert_allclose(reference.mean(axis=0), 0.0, atol=1e-12)

    def test_buggy_centring_zeroes_rows_instead(self) -> None:
        reference, _ = centre_by_row_mistake(self.reference, self.queries)
        np.testing.assert_allclose(reference.mean(axis=1), 0.0, atol=1e-12)
        self.assertGreater(np.abs(reference.mean(axis=0)).max(), 0.1)

    def test_bug_keeps_the_shape(self) -> None:
        correct_reference, correct_queries = centre_by_column(self.reference, self.queries)
        buggy_reference, buggy_queries = centre_by_row_mistake(self.reference, self.queries)
        self.assertEqual(correct_reference.shape, buggy_reference.shape)
        self.assertEqual(correct_queries.shape, buggy_queries.shape)

    def test_bug_changes_neighbours(self) -> None:
        correct = nearest(*centre_by_column(self.reference, self.queries))
        buggy = nearest(*centre_by_row_mistake(self.reference, self.queries))
        self.assertGreater(int((correct != buggy).sum()), 0)


if __name__ == "__main__":
    unittest.main()
