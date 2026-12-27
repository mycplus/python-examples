"""Tests for two bugs that 54 passing tests and 100 percent coverage had missed."""

import pytest

from gradebook import summarize


@pytest.fixture
def score_file(tmp_path):
    """Give the test a function that writes a small file and returns its path."""

    def write(text, encoding="utf-8"):
        path = tmp_path / "scores.csv"
        path.write_text(text, encoding=encoding)
        return path

    return write


@pytest.mark.parametrize(
    ("scores", "mean", "letter", "passed"),
    [
        ((60, 59.99), 60.0, "D", True),
        ((90, 89.99), 90.0, "A", True),
        ((60, 59.9), 59.95, "F", False),
    ],
)
def test_the_letter_matches_the_printed_average(score_file, scores, mean, letter, passed):
    rows = "".join(f"Ada,{score}\n" for score in scores)
    result = summarize(score_file("student,score\n" + rows))["Ada"]
    assert (result["mean"], result["letter"], result["pass"]) == (mean, letter, passed)


def test_reads_a_file_saved_by_excel(score_file):
    path = score_file("student,score\nAda,90\n", encoding="utf-8-sig")
    assert summarize(path)["Ada"]["mean"] == 90.0
