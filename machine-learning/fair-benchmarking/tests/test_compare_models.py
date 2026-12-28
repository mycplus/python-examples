"""Tests for the model comparison study and the quick start."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ttest_rel

import compare_models as study


def test_simple_p_value_is_the_usual_paired_t_test() -> None:
    a, b = np.random.default_rng(0).normal(size=(2, 20))
    assert study.simple_p_value(a - b) == pytest.approx(ttest_rel(a, b).pvalue)


def test_corrected_p_value_by_hand() -> None:
    d = np.array([0.0, 0.1, 0.2, 0.1])
    # mean 0.1, variance 0.02 / 3, error sqrt((1/4 + 20/80) * 0.02 / 3) = 0.057735, t = 1.732 with 3 degrees of freedom
    assert study.corrected_p_value(d, 80, 20) == pytest.approx(0.1817, abs=0.0001)
    assert study.corrected_p_value(np.zeros(5), 80, 20) == 1.0


def test_the_wine_benchmark_does_not_name_a_safe_winner() -> None:
    wine = study.wine_again()["logistic - knn"]
    assert (wine["wins"], wine["losses"]) == (14, 2)
    assert wine["simple p"] < 0.01
    assert wine["corrected p"] > 0.2


def test_the_correction_stops_most_false_winners() -> None:
    result = study.false_winners(40)
    assert result["simple t-test"] >= 0.2
    assert result["corrected t-test"] <= 0.15
    assert result["true accuracy A"] == pytest.approx(result["true accuracy B"], abs=0.002)


def test_true_accuracy_formula_matches_a_large_sample() -> None:
    a, _, y = study.two_views(160, np.random.default_rng(1))
    new, _, y_new = study.two_views(200_000, np.random.default_rng(2))
    model = study.LogisticRegression().fit(a, y)
    assert study.true_accuracy(model, 0.35) == pytest.approx(model.score(new, y_new), abs=0.004)


def test_quick_start_runs(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(Path(study.__file__).with_name("quick_start.py")))
    assert "p value 0.0" in capsys.readouterr().out
