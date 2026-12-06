"""Tests for the four leakage experiments."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import leakage


class TestTargetLeak(unittest.TestCase):
    def test_leak_inflates_the_score(self) -> None:
        result = leakage.target_leak(0)
        self.assertGreater(result["leaky"], result["clean"])

    def test_scores_are_probabilities(self) -> None:
        result = leakage.target_leak(3)
        for value in result.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_reproducible(self) -> None:
        self.assertEqual(leakage.target_leak(5), leakage.target_leak(5))


class TestGroupLeak(unittest.TestCase):
    def test_row_split_leaks_and_group_split_does_not(self) -> None:
        result = leakage.group_leak(0)
        self.assertEqual(result["subject_overlap"], 0)
        self.assertGreater(result["leaky"], result["clean"])

    def test_overlap_is_zero_on_several_seeds(self) -> None:
        for seed in range(3):
            self.assertEqual(leakage.group_leak(seed)["subject_overlap"], 0)

    def test_scores_are_probabilities(self) -> None:
        result = leakage.group_leak(1)
        self.assertGreaterEqual(result["clean"], 0.0)
        self.assertLessEqual(result["leaky"], 1.0)


class TestTemporalLeak(unittest.TestCase):
    def test_random_split_beats_time_split(self) -> None:
        result = leakage.temporal_leak(0)
        self.assertGreater(result["leaky"], result["clean"])

    def test_values_are_finite(self) -> None:
        result = leakage.temporal_leak(2)
        self.assertTrue(np.isfinite(result["clean"]))
        self.assertTrue(np.isfinite(result["leaky"]))


class TestSelectionLeak(unittest.TestCase):
    def test_screening_before_cross_validation_inflates(self) -> None:
        result = leakage.selection_leak(0)
        self.assertGreater(result["leaky"], result["clean"])

    def test_honest_selection_is_near_chance(self) -> None:
        result = leakage.selection_leak(0)
        self.assertLess(abs(result["clean"] - 0.5), 0.15)

    def test_reproducible(self) -> None:
        self.assertEqual(leakage.selection_leak(4), leakage.selection_leak(4))


class TestHonestSplitIntegrity(unittest.TestCase):
    def test_group_split_has_no_subject_in_both_halves(self) -> None:
        subjects, per_subject = 20, 4
        groups = np.repeat(np.arange(subjects), per_subject)
        from sklearn.model_selection import GroupShuffleSplit

        train, test = next(GroupShuffleSplit(1, test_size=0.25, random_state=0).split(groups, groups=groups))
        self.assertEqual(len(set(groups[train]) & set(groups[test])), 0)


if __name__ == "__main__":
    unittest.main()
