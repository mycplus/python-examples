"""Tests for the many-dataset studies and the scikit-learn behaviour the article relies on."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metric_studies as studies


class TestStudies(unittest.TestCase):
    def test_adjusted_r2_stays_level_on_average(self) -> None:
        result = studies.adjusted_over_many_datasets()
        means = result["means"]
        self.assertAlmostEqual(means["0"]["adjusted_r2_train"], means["20"]["adjusted_r2_train"], delta=0.005)
        self.assertGreater(means["20"]["r2_train"], means["0"]["r2_train"] + 0.04)
        self.assertLess(means["20"]["r2_test"], means["0"]["r2_test"] - 0.05)
        self.assertEqual(result["training_r2_never_falls"], 1.0)
        self.assertLess(result["adjusted_falls_at_every_step"], 0.3)

    def test_r2_falls_with_the_range_while_rmse_does_not(self) -> None:
        rows = list(studies.same_model_different_range().values())
        self.assertLess(max(r["rmse"] for r in rows) - min(r["rmse"] for r in rows), 0.05)
        self.assertGreater(rows[0]["r2"], 0.9)
        self.assertLess(rows[2]["r2"], 0.2)

    def test_mean_and_median_models_each_win_their_metric(self) -> None:
        rows = studies.mean_or_median_model()
        self.assertLess(rows["median"]["mae"], rows["mean"]["mae"])
        self.assertLess(rows["mean"]["rmse"], rows["median"]["rmse"])
        self.assertLess(rows["median"]["total_against_actual"], 0.95)
        self.assertAlmostEqual(rows["ninetieth"]["arrive_later_than_predicted"], 0.1, delta=0.02)

    def test_best_constants(self) -> None:
        result = studies.best_constants()
        self.assertAlmostEqual(result["best_constant"]["mse"], result["mean"], delta=0.1)
        self.assertAlmostEqual(result["best_constant"]["mae"], result["median"], delta=0.1)
        # For lognormal data the MAPE winner is median * exp(-sigma^2)
        self.assertAlmostEqual(result["best_constant"]["mape"], np.exp(3) * np.exp(-0.64), delta=0.4)

    def test_scores_tighten_with_more_rows(self) -> None:
        rows = studies.how_sure_is_a_score(draws=1000)
        widths = [row["rmse_high"] - row["rmse_low"] for row in rows.values()]
        self.assertEqual(widths, sorted(widths, reverse=True))

    def test_library_traps(self) -> None:
        result = studies.library_traps()
        self.assertEqual(result["r2_right_order"], 0.584)
        self.assertLess(result["r2_arguments_swapped"], -2)
        self.assertEqual(result["squared_false"], "TypeError")
        self.assertEqual(result["mape_is_a_fraction"], 0.1)
        self.assertGreater(result["mape_with_one_zero"], 1e14)
        self.assertEqual(result["r2_constant_target"], 0.0)


if __name__ == "__main__":
    unittest.main()
