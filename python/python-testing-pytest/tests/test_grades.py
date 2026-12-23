"""Parametrized tests for grade boundaries, weights and dropping low scores."""

from __future__ import annotations

import math

import pytest

from gradebook import drop_lowest, letter_grade, weighted_mean


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (100, "A"),
        (90, "A"),
        (89.9, "B"),
        (80, "B"),
        (79.9, "C"),
        (70, "C"),
        (69.9, "D"),
        (60, "D"),
        (59.9, "F"),
        (0, "F"),
    ],
)
def test_letter_grade_boundaries(score: float, expected: str) -> None:
    assert letter_grade(score) == expected


@pytest.mark.parametrize("score", [-0.1, 100.1, math.nan, math.inf])
def test_invalid_scores(score: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        letter_grade(score)


@pytest.mark.parametrize("value", ["90", None, True])
def test_non_numeric_scores(value: object) -> None:
    with pytest.raises(TypeError, match="must be a number"):
        letter_grade(value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("scores", "weights", "expected"),
    [
        ([80, 90], [1, 1], 85.0),
        ([80, 90], [1, 3], 87.5),
        ([70, 80, 90], [1, 2, 1], 80.0),
    ],
)
def test_weighted_mean(scores: list[float], weights: list[float], expected: float) -> None:
    assert weighted_mean(scores, weights) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("scores", "weights", "message"),
    [
        ([], [], "non-empty"),
        ([80], [1, 2], "same length"),
        ([80, 90], [0, 1], "weights must be positive"),
        ([80, 90], [1, -1], "weights must be positive"),
    ],
)
def test_weighted_mean_rejects_bad_input(scores: list[float], weights: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        weighted_mean(scores, weights)


@pytest.mark.parametrize(
    ("scores", "count", "expected"),
    [
        ([88, 72, 95, 60], 1, [72, 88, 95]),
        ([88, 72, 95, 60], 2, [88, 95]),
        ([60, 60, 80], 1, [60, 80]),
        ([88, 72, 95, 60], 0, [60, 72, 88, 95]),
    ],
)
def test_drop_lowest(scores: list[float], count: int, expected: list[float]) -> None:
    assert drop_lowest(scores, count) == expected


@pytest.mark.parametrize(
    ("scores", "count"),
    [
        ([80], 1),
        ([80, 90], 2),
        ([80, 90], -1),
    ],
)
def test_drop_lowest_rejects_bad_count(scores: list[float], count: int) -> None:
    with pytest.raises(ValueError, match="leave at least one score"):
        drop_lowest(scores, count)


@pytest.mark.parametrize("scores", [[-5, 70], [70, 120], [70, math.nan]])
def test_drop_lowest_validates_scores(scores: list[float]) -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        drop_lowest(scores)
