"""Tests for the hand screening table, sampling, coverage, A/B rates and correlation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hand_check
import stats_lab


class TestHand(unittest.TestCase):
    def test_screening_counts(self) -> None:
        self.assertEqual(hand_check.POPULATION, 10_000)
        diseased = int(hand_check.POPULATION * hand_check.PREVALENCE)
        healthy = hand_check.POPULATION - diseased
        tp = round(diseased * hand_check.SENSITIVITY)
        tn = round(healthy * hand_check.SPECIFICITY)
        self.assertEqual((diseased, healthy, tp, diseased - tp, tn, healthy - tn), (100, 9900, 90, 10, 9405, 495))
        self.assertEqual(tp + (healthy - tn), 585)
        self.assertEqual(round(tp / 585, 4), 0.1538)
        self.assertEqual(round(tn / (tn + 10), 4), 0.9989)

    def test_ab_z_test(self) -> None:
        result = stats_lab.two_proportion_test(100, 110, 1000)
        self.assertAlmostEqual(result["p1"], 0.1, places=12)
        self.assertAlmostEqual(result["p2"], 0.11, places=12)
        self.assertAlmostEqual(result["pooled"], 0.105, places=12)
        self.assertEqual(round(result["se"], 4), 0.0137)
        self.assertEqual(round(result["z"], 4), 0.7294)
        self.assertEqual(round(result["p_value"], 4), 0.4657)

    def test_bernoulli_moments(self) -> None:
        p = 0.01
        self.assertEqual(round(p * (1 - p), 4), 0.0099)
        self.assertEqual(round(float(np.sqrt(p * (1 - p))), 4), 0.0995)


class TestScreening(unittest.TestCase):
    def test_screening_simulation(self) -> None:
        rng = np.random.default_rng(0)
        counts = stats_lab.screen(0.01, rng)
        self.assertEqual((counts["tp"], counts["fp"]), (1828, 9894))
        self.assertEqual(round(counts["tp"] / (counts["tp"] + counts["fp"]), 4), 0.1559)
        stats_lab.screen(0.05, rng)
        counts = stats_lab.screen(0.10, rng)
        self.assertEqual(round(counts["tp"] / (counts["tp"] + counts["fp"]), 4), 0.6705)
        counts = stats_lab.screen(0.01, rng, specificity=0.99)
        self.assertEqual(round(counts["tp"] / (counts["tp"] + counts["fp"]), 4), 0.4798)


class TestSampling(unittest.TestCase):
    def test_sampling_distribution(self) -> None:
        rng = np.random.default_rng(1)
        rows = {}
        for size in stats_lab.SAMPLING_SIZES:
            means = rng.exponential(1.0, size=(stats_lab.SAMPLING_REPS, size)).mean(axis=1)
            rows[size] = (round(float(means.mean()), 4), round(float(means.std(ddof=1)), 4))
        self.assertEqual(rows[10], (0.9975, 0.3172))
        self.assertEqual(rows[30], (0.9947, 0.1853))
        self.assertEqual(rows[100], (0.9952, 0.1006))
        self.assertEqual(rows[300], (0.9987, 0.0569))

    def test_interval_coverage(self) -> None:
        rows = {}
        for size in stats_lab.SAMPLING_SIZES:
            rng = np.random.default_rng(100 + size)
            samples = rng.exponential(1.0, size=(stats_lab.SAMPLING_REPS, size))
            means = samples.mean(axis=1)
            sds = samples.std(axis=1, ddof=1)
            z_low, z_high = means - 1.96 / size**0.5, means + 1.96 / size**0.5
            t_critical = float(stats.t.ppf(0.975, size - 1))
            t_low, t_high = means - t_critical * sds / size**0.5, means + t_critical * sds / size**0.5
            rows[size] = (
                round(float(((z_low <= 1) & (1 <= z_high)).mean()), 4),
                round(float(((t_low <= 1) & (1 <= t_high)).mean()), 4),
            )
        self.assertEqual(rows[10], (0.9505, 0.906))
        self.assertEqual(rows[30], (0.952, 0.93))
        self.assertEqual(rows[100], (0.954, 0.948))
        self.assertEqual(rows[300], (0.948, 0.9475))


class TestAB(unittest.TestCase):
    def test_false_positive_rate(self) -> None:
        self.assertEqual(round(stats_lab.ab_rate(1000, 0.10)["rate"], 4), 0.0555)
        self.assertEqual(round(stats_lab.ab_rate(5000, 0.10)["rate"], 4), 0.0545)
        self.assertEqual(round(stats_lab.ab_rate(20000, 0.10)["rate"], 4), 0.048)

    def test_power(self) -> None:
        self.assertEqual(round(stats_lab.ab_rate(1000, 0.11)["rate"], 4), 0.111)
        self.assertEqual(round(stats_lab.ab_rate(5000, 0.11)["rate"], 4), 0.3785)
        self.assertEqual(round(stats_lab.ab_rate(20000, 0.11)["rate"], 4), 0.8865)
        self.assertEqual(round(stats_lab.ab_rate(1000, 0.12)["rate"], 4), 0.2945)


class TestCorrelation(unittest.TestCase):
    def test_diabetes_correlations(self) -> None:
        rows = {row["feature"]: row for row in stats_lab.diabetes_correlations()}
        self.assertEqual(round(rows["bmi"]["pearson"], 4), 0.5865)
        self.assertEqual(round(rows["bmi"]["spearman"], 4), 0.5614)
        self.assertEqual(round(rows["s5"]["pearson"], 4), 0.5659)
        self.assertEqual(round(rows["s5"]["spearman"], 4), 0.5894)
        self.assertEqual(round(rows["sex"]["pearson"], 4), 0.0431)
        self.assertEqual(round(abs(rows["bmi"]["pearson"]), 4), round(max(abs(row["pearson"]) for row in rows.values()), 4))

    def test_one_outlier_moves_pearson(self) -> None:
        clean_x, clean_y, outlier_x, outlier_y = stats_lab.outlier_points()
        clean_pearson = float(stats.pearsonr(clean_x, clean_y)[0])
        clean_spearman = float(stats.spearmanr(clean_x, clean_y)[0])
        outlier_pearson = float(stats.pearsonr(outlier_x, outlier_y)[0])
        outlier_spearman = float(stats.spearmanr(outlier_x, outlier_y)[0])
        self.assertEqual(round(clean_pearson, 4), 0.0555)
        self.assertEqual(round(clean_spearman, 4), 0.0853)
        self.assertEqual(round(outlier_pearson, 4), 0.5449)
        self.assertEqual(round(outlier_spearman, 4), 0.1113)
        self.assertGreater(outlier_pearson - clean_pearson, 0.4)
        self.assertLess(abs(outlier_spearman - clean_spearman), 0.05)


if __name__ == "__main__":
    unittest.main()
