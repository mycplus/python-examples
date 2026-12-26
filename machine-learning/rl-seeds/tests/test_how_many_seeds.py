"""Tests for the comparison program and the study of small seed counts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import how_many_seeds as study
import quick_start as qs

ROOT = Path(__file__).resolve().parents[1]

RESULT = json.loads((ROOT / "results" / "how-many-seeds-ubuntu.json").read_text(encoding="utf-8"))
SCORES = json.loads((ROOT / "results" / "pole-scores.json").read_text(encoding="utf-8"))["scores"]


def test_wilson_interval() -> None:
    assert study.wilson(50, 50) == (0.929, 1.0)
    assert study.wilson(46, 50) == (0.812, 0.968)
    low, high = qs.success_interval([500] * 46 + [100] * 4)
    assert (round(low, 3), round(high, 3)) == (0.812, 0.968)


def test_permutation_test_extremes() -> None:
    assert qs.permutation_test([1, 2, 3], [1, 2, 3], shuffles=500) == 1.0
    assert qs.permutation_test([500] * 8, [10] * 8, shuffles=5000) < 0.01


def test_both_permutation_tests_agree() -> None:
    rng = np.random.default_rng(1)
    a, b = np.array(qs.A, dtype=float), np.array(qs.C, dtype=float)
    many = study.permutation_p(np.tile(a, (20, 1)), np.tile(b, (20, 1)), rng).mean()
    assert abs(many - qs.permutation_test(qs.A, qs.C)) < 0.01


def test_quick_start_uses_the_first_ten_runs() -> None:
    assert [round(v) for v in SCORES["lambda 0.95"][:10]] == qs.A
    assert [round(v) for v in SCORES["lambda 0"][:10]] == qs.C


def test_three_runs_can_never_be_significant() -> None:
    """There are 20 ways to split six scores into two groups, so p cannot fall below 0.1."""
    x, y = np.array([[500.0, 499.0, 498.0]]), np.array([[1.0, 2.0, 3.0]])
    assert study.permutation_p(x, y, np.random.default_rng(0))[0] > 0.05


def test_outcomes_add_up() -> None:
    a, b = (np.array(SCORES[name]) for name in ("lambda 0.95", "lambda 0.5"))
    row = study.wrong_winner(a, b, 5, np.random.default_rng(3))
    assert abs(sum(row.values()) - 1) < 1e-3
    assert abs(row["wrong"] - RESULT["wrong_winner"]["lambda 0.95 against lambda 0.5"]["5"]["wrong"]) < 0.01


def test_a_batch_of_agents_varies_like_separate_seeds() -> None:
    batches = RESULT["cliff"]["40 batches of 50"]
    assert abs(batches["sd"] - batches["sd_if_independent"]) < 0.01


def test_stored_results() -> None:
    assert RESULT["runs_per_method"] == len(SCORES["lambda 0.5"]) == 400
    assert RESULT["false_alarm"]["5"]["bars"] > 0.25
    assert RESULT["false_alarm"]["5"]["permutation"] < 0.05
    assert RESULT["coverage"]["5"] < 0.6
    assert RESULT["coverage"]["50"] > 0.9
    middle = {name: row["middle_half_mean"] for name, row in RESULT["pool"].items()}
    assert middle["lambda 0.95"] == middle["lambda 0.5"] == 500.0


def test_success_table_of_the_article() -> None:
    low = {n: round(100 * study.wilson(n, n)[0]) for n in (5, 10, 20, 50, 100)}
    assert low == {5: 57, 10: 72, 20: 84, 50: 93, 100: 96}
