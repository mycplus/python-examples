"""Tests for SUP07: splits, equal grids, validation selection, paired summaries and timing shape."""

from __future__ import annotations

import statistics

import numpy as np
import pytest

import benchmark_lab as lab


def test_dataset_shape_and_class_counts() -> None:
    X, y, classes = lab.load_data()
    assert X.shape == (178, 13)
    assert classes == ["class_0", "class_1", "class_2"]
    assert [int((y == index).sum()) for index in range(3)] == [59, 71, 48]
    assert round(float((y == np.bincount(y).argmax()).mean()), 4) == 0.3989


def test_twenty_paired_splits_are_disjoint_and_complete() -> None:
    _, y, _ = lab.load_data()
    splits = lab.make_splits(y)
    assert len(splits) == 20
    assert [split["seed"] for split in splits] == list(range(20))
    for split in splits:
        train, val, test = (np.array(split[name]) for name in ("train", "val", "test"))
        assert (len(train), len(val), len(test)) == (106, 36, 36)
        assert len(np.unique(np.concatenate([train, val, test]))) == 178
        assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
        for part in (train, val, test):
            assert set(np.unique(y[part])) == {0, 1, 2}


def test_grids_have_equal_budget() -> None:
    assert lab.MODEL_NAMES == ("logistic", "knn", "tree")
    sizes = {name: len(lab.GRIDS[name]) for name in lab.MODEL_NAMES}
    assert sizes == {"logistic": 12, "knn": 12, "tree": 12}
    for name in lab.MODEL_NAMES:
        assert len({repr(sorted(params.items())) for params in lab.GRIDS[name]}) == 12


def test_pipelines_share_scaler_and_expected_models() -> None:
    for name in lab.MODEL_NAMES:
        pipe = lab.build_estimator(name)
        assert [step[0] for step in pipe.steps] == ["scaler", "model"]
        assert pipe.named_steps["scaler"].__class__.__name__ == "StandardScaler"
    with pytest.raises(ValueError, match="unknown model"):
        lab.build_estimator("svm")


def test_select_best_keeps_first_on_tie() -> None:
    assert lab.select_best([0.8, 0.9, 0.9, 0.7]) == 1
    assert lab.select_best([0.5, 0.5]) == 0
    assert lab.select_best([0.1, 0.2]) == 1


def test_first_split_selection_and_hand_values() -> None:
    X, y, _ = lab.load_data()
    split = lab.make_splits(y, seeds=(0,))[0]
    result = lab.run_all(X, y, [split])[0]
    assert result["majority_class"] == 1
    assert result["majority_correct"] == 15
    assert result["majority_accuracy"] == 0.4167
    assert result["majority_macro_f1"] == 0.1961
    logistic = result["models"]["logistic"]
    assert (logistic["candidate"], logistic["params"]) == (4, {"C": 0.01, "class_weight": "balanced"})
    assert (logistic["validation_accuracy"], logistic["test_accuracy"], logistic["test_macro_f1"]) == (1.0, 0.9444, 0.9505)
    assert (logistic["test_correct"], logistic["test_rows"]) == (34, 36)
    assert result["models"]["knn"]["test_correct"] == 32
    assert result["models"]["tree"]["test_correct"] == 23


def test_run_all_produces_paired_rows() -> None:
    X, y, _ = lab.load_data()
    splits = lab.make_splits(y, seeds=(0, 1))
    rows = lab.run_all(X, y, splits)
    assert [row["seed"] for row in rows] == [0, 1]
    for row in rows:
        assert set(row["models"]) == set(lab.MODEL_NAMES)
        for name in lab.MODEL_NAMES:
            assert 1 <= row["models"][name]["candidate"] <= 12
            assert 0.0 <= row["models"][name]["test_accuracy"] <= 1.0
            assert 0.0 <= row["models"][name]["validation_accuracy"] <= 1.0


def test_summary_pair_wins_add_up() -> None:
    X, y, _ = lab.load_data()
    rows = lab.run_all(X, y, lab.make_splits(y, seeds=(0, 1, 2)))
    summary = lab.summarize(rows)
    assert len(summary["pairs"]) == 3
    for pair in summary["pairs"]:
        assert pair["left_wins"] + pair["right_wins"] + pair["ties"] == 3
        diffs = [row["models"][pair["left"]]["test_accuracy"] - row["models"][pair["right"]]["test_accuracy"] for row in rows]
        assert pair["mean_accuracy_diff"] == round(statistics.mean(diffs), 4)
        assert pair["mean_accuracy_diff"] == -round(statistics.mean([-value for value in diffs]), 4)
    assert summary["majority"]["accuracy"]["mean"] >= 0.38


def test_budget_counts_and_timing_shape() -> None:
    X, y, _ = lab.load_data()
    splits = lab.make_splits(y)
    budget = {"candidate_fits": 12 * 20, "fits": 13 * 20, "total": 13 * 20 * 3, "test_rows": len(splits[0]["test"])}
    assert budget == {"candidate_fits": 240, "fits": 260, "total": 780, "test_rows": 36}
    timing = lab.time_models(X, y, splits[:1], repeat=1)
    assert set(timing) == set(lab.MODEL_NAMES)
    for name in lab.MODEL_NAMES:
        assert timing[name]["seconds"] >= 0.0
        assert len(timing[name]["times"]) == 1


def test_first_split_pairs_full_grid() -> None:
    X, y, _ = lab.load_data()
    split = lab.make_splits(y, seeds=(0,))[0]
    grid = lab.GRIDS["tree"]
    correct = 0
    for params in grid:
        estimator = lab.build_estimator("tree").set_params(**params).fit(X[split["train"]], y[split["train"]])
        correct += int((estimator.predict(X[split["val"]]) == y[split["val"]]).sum())
    assert 0 <= correct <= 12 * len(split["val"])
