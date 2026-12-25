"""Tests for RL05: softmax policy, REINFORCE baselines, bandit estimator and captures."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import hand_check
import pg_lab as lab

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA = json.loads((RESULTS / "pg-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((RESULTS / "hand-windows.json").read_text(encoding="utf-8"))
DERIVED = json.loads((RESULTS / "derived-windows.json").read_text(encoding="utf-8"))


def test_softmax_and_evaluation() -> None:
    probs = lab.softmax(np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[0], 0.5) and probs[1, 0] > probs[1, 1]
    env = lab.core.floor_spec()["env"]
    summary = lab.evaluate_policy(env, np.zeros((25, 4)))
    assert abs(summary["entropy"] - math.log(4)) < 0.001
    assert abs(summary["max_prob"] - 0.25) < 1e-6
    assert -1.0 < summary["value"] < 0.102 and 0.0 <= summary["goal"] < 0.9767


def test_hand_values() -> None:
    assert HAND["expected_reward"] == 0.48 and HAND["exact_gradient"] == 0.192
    assert HAND["action_terminal_scores"] == {"A": 0.4, "B": -0.6}
    none, constant = HAND["estimates"]
    assert (none["mean"], none["second_moment"], none["variance"]) == (0.192, 0.0768, 0.039936)
    assert (constant["mean"], constant["second_moment"], constant["variance"]) == (0.192, 0.058368, 0.021504)
    assert constant["estimates_A1_A0_B0"] == [0.208, -0.192, 0.288]
    assert (HAND["variance_ratio"], HAND["variance_reduction_percent"]) == (1.8571, 46.15)


def test_bandit_exact_and_measured_noise() -> None:
    exact = lab.bandit_exact()
    assert exact["average_value"] == 0.64 and exact["context_values"] == [0.66, 0.62]
    assert exact["gradient"] == [0.084, -0.063] and exact["mean_gradient"] == 0.0105
    bandit = DATA["bandit"]
    assert bandit["samples"] == 20000 and len(bandit["rows"]) == 3
    rows = {row["baseline"]: row for row in bandit["rows"]}
    assert rows["none"]["mse"] == 0.038335 and rows["constant"]["mse"] == 0.027532 and rows["state"]["mse"] == 0.027776
    assert (rows["none"]["mse_vs_none"], rows["constant"]["mse_vs_none"], rows["state"]["mse_vs_none"]) == (1.0, 1.3924, 1.3801)
    for row in rows.values():
        assert row["bias_norm"] < 0.001
        assert abs(row["mean"][0] - 0.084) < 0.002 and abs(row["mean"][1] + 0.063) < 0.002


def test_small_reinforce_is_deterministic() -> None:
    first = lab.train_reinforce(0, baseline="none", episodes=15, checkpoints=())
    second = lab.train_reinforce(0, baseline="none", episodes=15, checkpoints=())
    assert first == second
    assert first["progress"] == {} and first["baseline"] == "none"
    assert 0.0 <= first["goal"] <= 1.0 and 0.0 <= first["entropy"] <= math.log(4) + 1e-9
    assert first["max_prob"] >= 0.25


def test_small_baselines_and_invalid_name() -> None:
    for baseline in ("constant", "state"):
        run = lab.train_reinforce(0, baseline=baseline, episodes=15, checkpoints=())
        assert run["baseline"] == baseline and np.isfinite(run["value"])
        assert 0.0 <= run["goal"] <= 1.0
    try:
        lab.train_reinforce(0, baseline="oracle", episodes=1)
    except ValueError as error:
        assert "unknown baseline" in str(error)
    else:
        raise AssertionError("unknown baseline was accepted")


def test_capture_floor_summaries() -> None:
    s = DATA["summary"]
    none, constant, state, q = s["none"], s["constant"], s["state"], s["q_reference"]
    assert (none["value"]["mean"], none["value"]["sd"], none["value"]["min"], none["value"]["max"]) == (0.0984, 0.0009, 0.0968, 0.0992)
    assert (constant["value"]["mean"], constant["value"]["sd"]) == (0.0982, 0.0019)
    assert (state["value"]["mean"], state["value"]["sd"], state["value"]["min"]) == (0.0979, 0.0027, 0.0903)
    assert (none["goal"]["mean"], constant["goal"]["mean"], state["goal"]["mean"]) == (0.9899, 0.9872, 0.988)
    assert (none["match"]["mean"], constant["match"]["mean"], state["match"]["mean"]) == (0.7909, 0.8136, 0.8045)
    assert (none["entropy"]["mean"], constant["entropy"]["mean"], state["entropy"]["mean"]) == (0.8003, 0.8098, 0.8157)
    assert (none["train_return_last100"]["mean"], constant["train_return_last100"]["mean"], state["train_return_last100"]["mean"]) == (0.0205, 0.0198, 0.0166)
    assert (q["value"]["mean"], q["value"]["sd"], q["goal"]["mean"], q["match"]["mean"]) == (0.0975, 0.0007, 0.9995, 0.8318)
    assert "entropy" not in q


def test_checkpoint_means_and_paired_deltas() -> None:
    prog = DERIVED["checkpoint_mean"]
    assert (prog["none"]["500"]["value"], prog["none"]["1000"]["value"], prog["none"]["2000"]["value"]) == (-0.0295, 0.0984, 0.0984)
    assert (prog["constant"]["500"]["value"], prog["constant"]["1000"]["value"]) == (-0.016, 0.0982)
    assert (prog["state"]["500"]["value"], prog["state"]["1000"]["value"]) == (-0.1007, 0.0968)
    assert (prog["q_reference"]["500"]["value"], prog["q_reference"]["2000"]["value"]) == (0.0977, 0.0975)
    assert DERIVED["paired"]["constant_minus_none"]["value"]["mean_diff"] == -0.0002
    assert DERIVED["paired"]["state_minus_none"]["value"]["mean_diff"] == -0.0006
    assert DERIVED["paired"]["constant_minus_none"]["match"]["left_wins"] >= 4


def test_capture_structure() -> None:
    assert DATA["settings"]["seeds"] == list(range(10))
    assert DATA["settings"]["episodes"] == 2000 and DATA["settings"]["alpha"] == 0.05
    assert DATA["settings"]["baselines"] == ["none", "constant", "state"]
    for name in ("none", "constant", "state"):
        assert len(DATA["runs"][name]) == 10
        for row in DATA["runs"][name]:
            assert list(row["progress"]) == ["500", "1000", "1500", "2000"]
            assert 0.0 <= row["goal"] <= 1.0 and 0.0 <= row["match"] <= 1.0
    assert len(DATA["q_reference"]) == 10
    assert DATA["bandit"]["exact"]["gradient"] == [0.084, -0.063]


def test_hand_check_enumeration_matches_capture() -> None:
    assert callable(hand_check.main)
    assert HAND["p_a"] == 0.6 and HAND["q_a"] == 0.8 and HAND["p_b"] == 0.4 and HAND["q_b"] == 0.0
    assert HAND["variance_ratio"] == 1.8571


def test_bandit_capture_settings() -> None:
    bandit = DATA["bandit"]
    exact = bandit["exact"]
    assert exact["p_a"] == [0.7, 0.3] and exact["rewards"] == [[0.9, 0.1], [0.2, 0.8]]
    assert [row["baseline"] for row in bandit["rows"]] == ["none", "constant", "state"]
    assert [row["mse"] for row in bandit["rows"]] == [0.038335, 0.027532, 0.027776]
    assert all(row["bias_norm"] < 0.001 for row in bandit["rows"])
    assert DATA["settings"]["bandit_samples"] == 20000 and DATA["settings"]["bandit_seed"] == 20261225
