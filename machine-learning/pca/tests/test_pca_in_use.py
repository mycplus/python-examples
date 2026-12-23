"""Tests for the studies in pca_in_use.py, with small repeats so that CI stays quick."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pca_in_use as use


class TestInUse(unittest.TestCase):
    def test_tilted_example_by_hand(self) -> None:
        t = use.tilted_example()
        self.assertEqual(t["covariance"], [[2.5, 2.0], [2.0, 2.5]])
        self.assertEqual(t["eigenvalues"], [4.5, 0.5])
        self.assertEqual(t["first_direction"], [0.7071, 0.7071])
        self.assertEqual(t["rebuilt"][0], [4.5, 4.5])
        self.assertEqual(t["mse"], 0.25)

    def test_unscaled_wine_is_one_column(self) -> None:
        w = use.wine_scaling(repeats=10)
        self.assertGreater(w["raw_share"][0], 0.99)
        self.assertGreater(w["raw_proline_loading"], 0.999)
        self.assertGreater(w["accuracy"]["2"]["scaled"], w["accuracy"]["2"]["raw"] + 0.15)

    def test_few_components_cost_accuracy(self) -> None:
        rows = use.digits_accuracy(repeats=2, ks=(2, 29))
        for name in rows:
            self.assertLess(rows[name]["2"]["change"], -0.25)
            self.assertLess(abs(rows[name]["29"]["change"]), 0.02)

    def test_new_rows_are_harder_than_fitted_rows(self) -> None:
        rows = use.held_out_error(repeats=3, ks=(10, 40))
        self.assertGreater(rows["100"]["40"]["ratio"], 2)
        self.assertLess(rows["1257"]["10"]["ratio"], 1.1)
        self.assertLess(rows["100"]["40"]["new_rows_leaked"], rows["100"]["40"]["new_rows"])

    def test_denoising_has_a_best_size(self) -> None:
        d = use.denoising(repeats=2, noise=(2, 8))
        self.assertGreater(d["2"]["best_k"], d["8"]["best_k"])
        for row in d.values():
            self.assertLess(row["best_mse"], row["untouched_mse"])
            self.assertLess(row["best_mse"], row["mse_at_95_percent"])

    def test_first_component_is_not_ink(self) -> None:
        m = use.component_meaning()
        self.assertLess(m["correlation_with_ink"][0], 0.1)
        self.assertGreater(m["pc1_mean_by_digit"]["4"], 20)
        self.assertLess(m["pc1_mean_by_digit"]["3"], -15)

    def test_one_bad_pixel_takes_over(self) -> None:
        e = use.one_typing_error()
        self.assertGreater(e["digits_angle_pc1"], 70)
        self.assertLess(e["scaled_angle_pc1"], 10)

    def test_shuffled_columns(self) -> None:
        s = use.shuffled_columns(repeats=50)
        self.assertEqual(s["components_above"], 3)
        self.assertEqual(s["k_for_95_percent"], 10)


if __name__ == "__main__":
    unittest.main()
