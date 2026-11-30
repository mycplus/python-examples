"""Tests for the plotting style and the five diagnostic figures."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import diagnostics
import style


class TestStyle(unittest.TestCase):
    def test_apply_sets_house_colours(self) -> None:
        style.apply()
        self.assertEqual(matplotlib.rcParams["figure.facecolor"], style.BACKGROUND)
        self.assertEqual(matplotlib.rcParams["axes.facecolor"], style.PANEL)
        self.assertFalse(matplotlib.rcParams["axes.spines.top"])

    def test_palette_is_hex(self) -> None:
        for colour in (style.BLUE, style.GREEN, style.AMBER, style.RED, style.INK):
            self.assertRegex(colour, r"^#[0-9A-F]{6}$")


class TestDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        style.apply()
        cls.bunch, cls.model, cls.train_x, cls.test_x, cls.train_y, cls.test_y = (
            diagnostics.classifier_split()
        )

    def test_split_is_stratified(self) -> None:
        self.assertEqual(len(self.train_x) + len(self.test_x), 569)
        self.assertAlmostEqual(
            self.train_y.mean(), self.test_y.mean(), delta=0.05
        )

    def test_confusion_matrix_sums_to_test_rows(self) -> None:
        matrix = diagnostics.confusion_matrix(self.test_y, self.model.predict(self.test_x))
        self.assertEqual(matrix.shape, (2, 2))
        self.assertEqual(int(matrix.sum()), len(self.test_y))

    def test_ranking_scores_are_high(self) -> None:
        from sklearn.metrics import average_precision_score, roc_auc_score

        probabilities = self.model.predict_proba(self.test_x)[:, 1]
        self.assertGreater(roc_auc_score(self.test_y, probabilities), 0.98)
        self.assertGreater(average_precision_score(self.test_y, probabilities), 0.98)

    def test_learning_curve_is_monotone_in_size(self) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, learning_curve
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        sizes, _train_scores, validation_scores = learning_curve(
            model,
            self.bunch.data,
            self.bunch.target,
            train_sizes=np.linspace(0.2, 1.0, 4),
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=0),
            scoring="accuracy",
            random_state=0,
        )
        self.assertTrue(np.all(np.diff(sizes) > 0))
        self.assertGreater(validation_scores.mean(), 0.9)
        self.assertEqual(len(sizes), 4)

    def test_calibration_values_are_probabilities(self) -> None:
        probabilities = self.model.predict_proba(self.test_x)[:, 1]
        from sklearn.calibration import calibration_curve

        observed, predicted = calibration_curve(
            self.test_y, probabilities, n_bins=5, strategy="quantile"
        )
        for value in np.concatenate([observed, predicted]):
            self.assertGreaterEqual(float(value), 0.0)
            self.assertLessEqual(float(value), 1.0)

    def test_residuals_have_no_large_bias(self) -> None:
        from sklearn.datasets import load_diabetes
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import train_test_split

        bunch = load_diabetes()
        train_x, test_x, train_y, test_y = train_test_split(
            bunch.data, bunch.target, test_size=0.25, random_state=0
        )
        model = LinearRegression().fit(train_x, train_y)
        residuals = test_y - model.predict(test_x)
        self.assertLess(abs(float(residuals.mean())), 20.0)


class TestSaving(unittest.TestCase):
    def test_svg_and_png_are_written(self) -> None:
        style.apply()
        figure, axes = plt.subplots()
        axes.plot([0, 1], [0, 1])
        style.FIGURES.mkdir(parents=True, exist_ok=True)
        diagnostics.save(figure, "_test-figure")
        svg = style.FIGURES / "_test-figure.svg"
        png = style.FIGURES / "_test-figure.png"
        self.assertTrue(svg.exists() and svg.stat().st_size > 1000)
        self.assertTrue(png.exists() and png.stat().st_size > 1000)
        self.assertIn("<svg", svg.read_text(encoding="utf-8")[:500])
        svg.unlink()
        png.unlink()


if __name__ == "__main__":
    unittest.main()
