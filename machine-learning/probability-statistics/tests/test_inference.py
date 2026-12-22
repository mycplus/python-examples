"""Tests for the larger simulations and the formulas they are compared with."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inference
import stats_lab


class TestInference(unittest.TestCase):
    def test_t_covers_normal_data_at_every_size_but_not_skewed_data(self) -> None:
        rows = inference.coverage_study()
        for size in (10, 30, 100, 300):
            self.assertAlmostEqual(rows[f"normal {size}"]["t"], 0.95, delta=0.007)
        self.assertLess(rows["exponential 10"]["t"], 0.91)
        self.assertLess(rows["normal 10"]["z_with_sample_sd"], 0.93)

    def test_skewed_misses_fall_on_one_side(self) -> None:
        row = inference.coverage_study()["exponential 10"]
        self.assertGreater(row["t_interval_below_truth"], 10 * row["t_interval_above_truth"])

    def test_vectorised_p_value_matches_the_single_test(self) -> None:
        many = inference.two_proportion_p(np.array([100]), np.array([110]), 1000)[0]
        self.assertAlmostEqual(many, stats_lab.two_proportion_test(100, 110, 1000)["p_value"], places=12)

    def test_planned_size_reaches_its_power(self) -> None:
        self.assertEqual(inference.planned_size(0.10, 0.11), 14_749)
        self.assertAlmostEqual(inference.power_study()["planned"]["power"], 0.80, delta=0.01)

    def test_small_tests_exaggerate_the_lift(self) -> None:
        rows = inference.power_study()
        self.assertGreater(rows["1000"]["exaggeration"], 3)
        self.assertLess(rows["20000"]["exaggeration"], 1.1)

    def test_peeking_raises_the_false_positive_rate(self) -> None:
        rates = list(inference.peeking_study().values())
        self.assertAlmostEqual(rates[0], 0.05, delta=0.007)
        self.assertEqual(rates, sorted(rates))
        self.assertGreater(rates[-1], 0.2)

    def test_bonferroni_holds_the_family_rate(self) -> None:
        for row in inference.many_metrics_study().values():
            self.assertAlmostEqual(row["any_below_0.05"], row["formula"], delta=0.015)
            self.assertAlmostEqual(row["bonferroni"], 0.05, delta=0.007)

    def test_wilson_interval(self) -> None:
        self.assertEqual(inference.wilson(95, 100), (0.8882, 0.9785))

    def test_two_positive_tests(self) -> None:
        rows = inference.screening_updates()
        self.assertEqual(rows["0.01"], [0.1538, 0.766])


if __name__ == "__main__":
    unittest.main()
