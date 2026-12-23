"""CSV loading and summary tests using pytest's tmp_path fixture."""

from __future__ import annotations

from pathlib import Path

import pytest

from gradebook import load_scores, summarize


def write_csv(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "scores.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_scores_reads_rows(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "student,score\nAda,90\nBen,55\n")
    assert load_scores(path) == [
        {"student": "Ada", "score": 90.0},
        {"student": "Ben", "score": 55.0},
    ]


def test_load_scores_skips_blank_lines(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "student,score\nAda,90\n\nBen,55\n")
    assert [row["student"] for row in load_scores(path)] == ["Ada", "Ben"]


def test_summarize_groups_and_grades(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "student,score\nAda,90\nAda,70\nBen,50\nBen,40\nCy,60\n",
    )
    assert summarize(path) == {
        "Ada": {"n": 2, "mean": 80.0, "letter": "B", "pass": True},
        "Ben": {"n": 2, "mean": 45.0, "letter": "F", "pass": False},
        "Cy": {"n": 1, "mean": 60.0, "letter": "D", "pass": True},
    }


def test_summarize_rounds_to_two_decimals(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "student,score\nAda,80\nAda,81\nAda,83\n")
    assert summarize(path)["Ada"] == {"n": 3, "mean": 81.33, "letter": "B", "pass": True}


def test_bad_header_raises(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "name,score\nAda,90\n")
    with pytest.raises(ValueError, match="header must be student,score"):
        load_scores(path)


@pytest.mark.edge
def test_empty_csv_raises(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "student,score\n")
    with pytest.raises(ValueError, match="no scores found"):
        load_scores(path)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("Bob,abc", "score must be a number"),
        ("Bob", "score must be a number"),
        (",50", "student is missing"),
        ("Bob,120", "between 0 and 100"),
        ("Bob,-1", "between 0 and 100"),
    ],
)
def test_bad_rows_raise(tmp_path: Path, row: str, message: str) -> None:
    path = write_csv(tmp_path, f"student,score\n{row}\n")
    with pytest.raises(ValueError, match=message) as error:
        load_scores(path)
    assert "line 2" in str(error.value)
