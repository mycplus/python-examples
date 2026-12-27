"""Gradebook helpers used in the pytest article: grades, weights, CSV and summaries."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean

LETTER_CUTOFFS = (("A", 90.0), ("B", 80.0), ("C", 70.0), ("D", 60.0))
PASS_MARK = 60.0


def validate_score(score: float) -> float:
    """Return a score as a float, or raise for a non-number or out-of-range value."""
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError("score must be a number")
    if not 0.0 <= score <= 100.0:
        raise ValueError("score must be between 0 and 100")
    return float(score)


def letter_grade(score: float) -> str:
    """Return A, B, C, D or F for a score from 0 to 100."""
    value = validate_score(score)
    for letter, cutoff in LETTER_CUTOFFS:
        if value >= cutoff:
            return letter
    return "F"


def weighted_mean(scores: list[float], weights: list[float]) -> float:
    """Return the weighted mean; weights are normalised by their sum."""
    if not scores or len(scores) != len(weights):
        raise ValueError("scores and weights must be non-empty and the same length")
    values = [validate_score(score) for score in scores]
    if any(weight <= 0 for weight in weights):
        raise ValueError("weights must be positive")
    return sum(value * weight for value, weight in zip(values, weights)) / sum(weights)


def drop_lowest(scores: list[float], count: int = 1) -> list[float]:
    """Return the scores in ascending order after dropping the lowest ``count``."""
    if count < 0 or count >= len(scores):
        raise ValueError("count must leave at least one score")
    values = [validate_score(score) for score in scores]
    return sorted(values)[count:]


def load_scores(path: str | Path) -> list[dict[str, object]]:
    """Read student,score rows from a CSV file, skipping blank lines."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["student", "score"]:
            raise ValueError("CSV header must be student,score")
        rows: list[dict[str, object]] = []
        for line_number, row in enumerate(reader, start=2):
            student = (row.get("student") or "").strip()
            raw = (row.get("score") or "").strip()
            if not student:
                raise ValueError(f"line {line_number}: student is missing")
            try:
                score = float(raw)
            except ValueError as exc:
                raise ValueError(f"line {line_number}: score must be a number") from exc
            try:
                rows.append({"student": student, "score": validate_score(score)})
            except ValueError as exc:
                raise ValueError(f"line {line_number}: {exc}") from exc
    if not rows:
        raise ValueError("no scores found")
    return rows


def summarize(path: str | Path) -> dict[str, dict[str, object]]:
    """Return n, mean, letter grade and pass flag for each student in a CSV."""
    rows = load_scores(path)
    names = sorted({str(row["student"]) for row in rows})
    result: dict[str, dict[str, object]] = {}
    for name in names:
        values = [float(row["score"]) for row in rows if row["student"] == name]
        average = round(mean(values), 2)
        result[name] = {
            "n": len(values),
            "mean": average,
            "letter": letter_grade(average),
            "pass": average >= PASS_MARK,
        }
    return result
