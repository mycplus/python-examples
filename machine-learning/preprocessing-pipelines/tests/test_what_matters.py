"""Tests for the customer study and the quick start."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import preprocess_lab as lab
import what_matters as study


def test_people_who_hide_their_income_cancel_more_often() -> None:
    table, cancelled = study.customers(20_000, 0)
    hidden = table["income"].isna().to_numpy()
    assert 0.23 < hidden.mean() < 0.27
    assert cancelled[hidden].mean() > cancelled[~hidden].mean() + 0.15


def test_without_scaling_income_alone_picks_the_neighbours() -> None:
    share = study.neighbours_by_income()
    assert share["not scaled"] > 0.99
    assert share["scaled"] < 0.25


def test_trees_do_not_care_about_scaling() -> None:
    (x, y), (new, y_new) = study.customers(500, 1), study.customers(1000, 2)
    scores = [study.score(study.pipeline("gradient boosting", scale=scale).fit(x, y), new, y_new) for scale in (True, False)]
    assert scores[0] == pytest.approx(scores[1], abs=0.005)


def test_a_flag_that_is_scaled_becomes_a_large_number() -> None:
    features, target, _ = lab.load_table()
    x, _, _, y, _, _ = lab.split_data(features, target)
    flag = lab.build_pipeline("full").fit(x, y).named_steps["prep"].transform(x)[:, 30]
    assert flag.max() > 3 and flag.min() < 0


def test_one_customer_scaled_alone_loses_everything() -> None:
    assert study.numbers(flag=False).fit_transform(pd.DataFrame({"age": [70.0], "visits": [9.0]})).tolist() == [[0.0, 0.0]]


def test_a_gap_in_a_column_that_was_complete_gets_no_flag() -> None:
    x, _ = study.customers(500, 0)
    prepare = study.numbers().fit(x[study.NUMBERS])
    new = pd.DataFrame({"age": [np.nan], "income": [30_000.0], "visits": [4.0]})
    assert prepare.transform(new).shape == (1, 4)  # three numbers and the flag for income only


def test_quick_start_runs(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(Path(study.__file__).with_name("quick_start.py")))
    text = capsys.readouterr().out
    assert "columns before and after: 4 34" in text
    assert "chance of cancelling: 0.7" in text
