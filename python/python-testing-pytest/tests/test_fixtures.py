"""Tests that request function-, module- and session-scoped fixtures."""

from __future__ import annotations

from statistics import mean

import pytest

from gradebook import drop_lowest, letter_grade, weighted_mean


def test_fresh_scores_values(fresh_scores: list[float]) -> None:
    assert fresh_scores == [72.0, 84.0, 96.0]


def test_fresh_scores_mean(fresh_scores: list[float]) -> None:
    assert mean(fresh_scores) == 84.0


def test_fresh_scores_weighted(fresh_scores: list[float]) -> None:
    assert weighted_mean(fresh_scores, [1, 2, 1]) == pytest.approx(84.0)


def test_fresh_scores_drop(fresh_scores: list[float]) -> None:
    assert drop_lowest(fresh_scores) == [84.0, 96.0]


def test_module_rows_values(module_rows: list[float]) -> None:
    assert module_rows == [60.0, 70.0, 80.0]


def test_module_rows_mean(module_rows: list[float]) -> None:
    assert mean(module_rows) == 70.0


def test_module_rows_grade(module_rows: list[float]) -> None:
    assert letter_grade(mean(module_rows)) == "C"


def test_session_settings_here(session_settings: dict[str, float]) -> None:
    assert session_settings["pass_mark"] == 60.0
