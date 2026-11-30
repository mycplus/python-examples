"""Tests for the pandas cleaning module and the leakage measurement."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare import (
    NUMERIC,
    clean,
    correct_pipeline,
    leaky_site_encoding,
    read_raw,
    split,
)


class TestReading(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = read_raw()

    def test_row_count_and_duplicates(self) -> None:
        self.assertEqual(len(self.raw), 574)
        self.assertEqual(int(self.raw.duplicated().sum()), 5)

    def test_question_marks_become_missing(self) -> None:
        self.assertEqual(int(self.raw["mean texture"].isna().sum()), 24)

    def test_columns(self) -> None:
        expected = {"record_id", "site", "target", *NUMERIC}
        self.assertEqual(set(self.raw.columns), expected)


class TestCleaning(unittest.TestCase):
    def setUp(self) -> None:
        self.clean = clean(read_raw())

    def test_duplicates_removed(self) -> None:
        self.assertEqual(len(self.clean), 569)
        self.assertEqual(int(self.clean.duplicated().sum()), 0)

    def test_site_is_lowercase_and_categorical(self) -> None:
        sites = self.clean["site"]
        self.assertEqual(str(sites.dtype), "category")
        self.assertTrue(all(value == value.lower() for value in sites.astype(str)))
        self.assertEqual(sites.nunique(), 90)

    def test_numeric_columns_are_numeric(self) -> None:
        for column in NUMERIC:
            self.assertTrue(pd.api.types.is_float_dtype(self.clean[column]), column)

    def test_target_is_integer(self) -> None:
        self.assertTrue(pd.api.types.is_integer_dtype(self.clean["target"]))

    def test_cleaning_twice_changes_nothing(self) -> None:
        self.assertEqual(len(clean(self.clean)), len(self.clean))

    def test_missing_values_survive_cleaning(self) -> None:
        self.assertEqual(int(self.clean["mean texture"].isna().sum()), 24)


class TestSplit(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = clean(read_raw())

    def test_sizes(self) -> None:
        train, test = split(self.frame, 0)
        self.assertEqual((len(train), len(test)), (426, 143))

    def test_disjoint(self) -> None:
        train, test = split(self.frame, 0)
        self.assertFalse(set(train["record_id"]) & set(test["record_id"]))

    def test_stratified(self) -> None:
        train, test = split(self.frame, 0)
        self.assertAlmostEqual(train["target"].mean(), test["target"].mean(), delta=0.06)

    def test_seed_reproduces(self) -> None:
        first, _ = split(self.frame, 3)
        second, _ = split(self.frame, 3)
        self.assertTrue(first.equals(second))


class TestLeakage(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = clean(read_raw())
        self.train, self.test = split(self.frame, 0)

    def test_leaky_encoding_is_bounded(self) -> None:
        encoded = leaky_site_encoding(self.frame)["site_mean"]
        self.assertGreaterEqual(float(encoded.min()), 0.0)
        self.assertLessEqual(float(encoded.max()), 1.0)

    def test_leaky_encoding_uses_the_target(self) -> None:
        """Changing one label changes that site's encoding: the leak itself."""
        frame = self.frame.copy()
        site = frame["site"].iloc[0]
        before = leaky_site_encoding(frame).loc[0, "site_mean"]
        frame.loc[frame["site"] == site, "target"] = 1 - frame.loc[frame["site"] == site, "target"]
        after = leaky_site_encoding(frame).loc[0, "site_mean"]
        self.assertNotAlmostEqual(float(before), float(after), places=6)

    def test_leaky_rows_follow_record_id(self) -> None:
        """split() resets the index, so the leaky column must be joined by record_id."""
        encoded = leaky_site_encoding(self.frame).set_index("record_id")
        rows = encoded.loc[self.train["record_id"]]
        self.assertEqual(list(rows["site"].astype(str)), list(self.train["site"].astype(str)))
        self.assertEqual(list(rows["target"]), list(self.train["target"]))

    def test_correct_pipeline_fits_and_predicts(self) -> None:
        model = correct_pipeline(["site"]).fit(self.train[["site"]], self.train["target"])
        probabilities = model.predict_proba(self.test[["site"]])[:, 1]
        self.assertEqual(len(probabilities), len(self.test))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))

    def test_correct_pipeline_handles_unseen_category(self) -> None:
        model = correct_pipeline(["site"]).fit(self.train[["site"]], self.train["target"])
        unseen = self.test[["site"]].astype(str).copy()
        unseen.iloc[0, 0] = "site_unseen"
        predictions = model.predict(unseen)
        self.assertEqual(len(predictions), len(unseen))

    def test_correct_pipeline_with_numeric_features(self) -> None:
        features = NUMERIC + ["site"]
        model = correct_pipeline(features).fit(self.train[features], self.train["target"])
        self.assertEqual(len(model.predict(self.test[features])), len(self.test))


if __name__ == "__main__":
    unittest.main()
