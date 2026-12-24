"""Tests for RL03: floor and cliff specs, SARSA updates, 500-agent trainer shape and greedy paths."""

from __future__ import annotations

import numpy as np
import pytest

import sarsa_lab as lab


def test_floor_spec_and_exact_reference() -> None:
    spec = lab.floor_spec()
    assert spec["n"] == 25 and spec["start"] == 0 and spec["goal"] == 24
    assert sorted(spec["trap_ids"]) == [7, 12]
    assert spec["probs"].tolist() == [0.8, 0.1, 0.1]
    assert abs(spec["probs"].sum() - 1.0) < 1e-12
    V, Q = spec["env"].optimal()
    assert round(float(V[0]), 3) == 0.102
    summary = lab.summarize_floor(spec, Q[None])
    assert summary["value"] == 0.102 and summary["reaches_goal"] == 0.9767 and summary["best_actions"] == 1.0


def test_cliff_spec_and_penalty_transition() -> None:
    spec = lab.cliff_spec()
    assert spec["n"] == 48 and spec["start"] == 36 and spec["goal"] == 47
    assert len(spec["cliff_cells"]) == 10
    # From (3,0) moving right enters the cliff and returns to start; from (2,0) moving down is safe.
    assert spec["next"][36, 1, 0] == 36 and bool(spec["cliff_next"][36, 1]) is True
    assert spec["next"][24, 2, 0] == 36 and bool(spec["cliff_next"][24, 2]) is False
    assert spec["reward_next"][36] == -1.0 and bool(spec["terminal"][47]) is True and bool(spec["terminal"][36]) is False


def test_sarsa_uses_actual_next_action_and_q_learning_uses_max() -> None:
    alpha, gamma = 0.5, 0.9
    assert round(lab.sarsa_update(0.0, -1.0, 1.0, alpha, gamma), 4) == -0.05
    assert round(lab.sarsa_update(0.0, -1.0, 2.0, alpha, gamma), 4) == 0.4
    assert round(lab.q_learning_update(0.0, -1.0, 2.0, alpha, gamma), 4) == 0.4
    assert round(lab.sarsa_update(0.0, 1.0, 0.0, alpha, 0.0), 4) == 0.5
    assert round(lab.sarsa_update(0.0, -0.04, 0.0, 0.1, 0.9), 4) == -0.004


def test_sarsa_and_q_learning_differ_when_next_action_is_not_max() -> None:
    alpha, gamma = 0.5, 0.9
    sarsa = lab.sarsa_update(0.0, -1.0, 1.0, alpha, gamma)
    greedy = lab.q_learning_update(0.0, -1.0, 2.0, alpha, gamma)
    assert sarsa < greedy and round(greedy - sarsa, 4) == 0.45


def test_floor_training_small_is_deterministic_and_bounded() -> None:
    spec = lab.floor_spec()
    first = lab.train(spec, "sarsa", agents=8, episodes=5, epsilon=(1.0, 0.05, 5), seed=7, checkpoints=(5,), max_steps=10)
    second = lab.train(spec, "sarsa", agents=8, episodes=5, epsilon=(1.0, 0.05, 5), seed=7, checkpoints=(5,), max_steps=10)
    assert first["q"].shape == (8, 25, 4)
    assert np.array_equal(first["q"], second["q"])
    assert first["snapshots"][5].shape == (8, 25, 4)
    training = first["training"]
    assert 0.0 <= training["goal_rate_last_200"] <= 1.0
    assert training["trap_rate_last_200"] >= 0.0
    assert training["mean_steps_last_200"] >= 0.0


def test_cliff_training_small_reports_cliff_metrics() -> None:
    spec = lab.cliff_spec()
    run = lab.train(spec, "q_learning", agents=8, episodes=5, alpha=0.5, gamma=1.0, epsilon=(0.1, 0.1, 0), seed=3, max_steps=20)
    assert run["q"].shape == (8, 48, 4)
    training = run["training"]
    assert 0.0 <= training["goal_rate_last_200"] <= 1.0
    assert training["cliff_falls_per_episode_last_200"] >= 0.0
    assert training["mean_steps_last_200"] <= 20.0


def test_greedy_cliff_handcrafted_q_gives_thirteen_move_path() -> None:
    spec = lab.cliff_spec()
    q = np.zeros((1, 48, 4))
    q[0, 36, 0] = 1.0  # (3,0) -> up
    for col in range(11):
        q[0, 24 + col, 1] = 1.0  # (2,0)..(2,10) -> right
    q[0, 35, 2] = 1.0  # (2,11) -> down
    result = lab.greedy_cliff(spec, q, max_steps=100)
    assert bool(result["goals"][0]) is True
    assert int(result["moves"][0]) == 13 and int(result["falls"][0]) == 0
    assert result["returns"][0] == -13.0
    assert len(result["paths"][0]) == 14


def test_greedy_cliff_counts_loop_timeouts_and_cliff_falls() -> None:
    spec = lab.cliff_spec()
    loop = np.zeros((1, 48, 4))
    loop[0, 36, 3] = 1.0  # down at (3,0) hits the wall and stays
    summary = lab.summarize_cliff(spec, loop)
    assert (summary["greedy_goal_rate"], summary["greedy_failures"], summary["greedy_timeout_agents"]) == (0.0, 1, 1)
    assert summary["mean_cliff_falls"] == 0.0

    falls = np.zeros((1, 48, 4))
    falls[0, 36, 1] = 1.0  # right from the start enters the cliff and resets
    loop_check = lab.greedy_cliff(spec, falls, max_steps=5)
    assert int(loop_check["falls"][0]) == 5 and int(loop_check["moves"][0]) == 5
    assert loop_check["returns"][0] == -500.0 and bool(loop_check["goals"][0]) is False


def test_unknown_algorithm_rejected() -> None:
    with pytest.raises(ValueError, match="unknown algorithm"):
        lab.train(lab.floor_spec(), "expected_sarsa", agents=1, episodes=1)


def test_summary_floor_exact_path_values() -> None:
    spec = lab.floor_spec()
    _V, Q = spec["env"].optimal()
    policy = Q.argmax(axis=1)
    path = spec["env"].path(policy)
    assert path[0] == (0, 0) and path[-1] == (4, 4)
    assert len(path) - 1 == 8
    exact = Q[None]
    summary = lab.summarize_floor(spec, exact)
    assert summary["worst_agent_reaches_goal"] == 0.9767 and summary["agents_above_95_percent"] == 1.0
