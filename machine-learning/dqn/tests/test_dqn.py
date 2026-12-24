"""Tests for RL04: DQN targets, replay, ablation behaviour and captured results."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
import torch

import dqn_lab as lab
import hand_check
import rl_core as core

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA = json.loads((RESULTS / "dqn-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((RESULTS / "hand-windows.json").read_text(encoding="utf-8"))
DERIVED = json.loads((RESULTS / "derived-windows.json").read_text(encoding="utf-8"))


def test_floor_exact_reference() -> None:
    floor = core.floor_spec()
    assert floor["n"] == 25 and floor["start"] == 0 and floor["goal"] == 24 and sorted(floor["trap_ids"]) == [7, 12]
    _, q = floor["env"].optimal()
    exact = core.summarize_floor(floor, q[None])
    assert (exact["value"], exact["reaches_goal"], exact["median_moves"], exact["best_actions"]) == (0.102, 0.9767, 10.12, 1.0)


def test_qnet_shapes_and_parameter_count() -> None:
    torch.manual_seed(0)
    net = lab.QNet()
    out = net(torch.eye(25))
    assert out.shape == (25, 4)
    assert lab.q_matrix(net).shape == (1, 25, 4)
    assert sum(parameter.numel() for parameter in net.parameters()) == 6084
    assert HAND["dqn_parameters"] == 6084 and HAND["table_entries"] == 100


def test_transition_sampling_matches_floor_model() -> None:
    env = core.floor_spec()["env"]
    outcomes = env.outcomes(0, 1)
    rng = np.random.default_rng(7)
    counts: dict[int, int] = {}
    for _ in range(4000):
        nxt, reward = lab.step_env(env, 0, 1, rng)
        counts[nxt] = counts.get(nxt, 0) + 1
        assert reward == env.transition_reward(nxt)
    assert set(counts) == set(outcomes)
    for nxt, probability in outcomes.items():
        assert abs(counts[nxt] / 4000 - probability) < 0.03


def test_hand_targets_and_huber_gradient() -> None:
    reward, gamma = -0.04, 0.9
    assert round(reward + gamma * 0.5, 4) == 0.41
    assert round(reward + gamma * 0.8, 4) == 0.68
    assert round(0.68 - 0.41, 4) == 0.27
    assert round(0.41 - 0.30, 4) == 0.11
    assert hand_check.huber(0.30, 0.41) == (0.00605, -0.11)
    assert hand_check.huber(0.30, 1.0) == (0.245, -0.7)
    assert (HAND["target_from_target_network"], HAND["target_from_online_network"], HAND["huber_loss"]) == (0.41, 0.68, 0.00605)
    assert (HAND["terminal_target"], HAND["terminal_huber_loss"], HAND["terminal_huber_grad_current_q"]) == (1.0, 0.245, -0.7)


def test_small_dqn_is_deterministic_and_trains(monkeypatch) -> None:
    monkeypatch.setattr(lab, "EPISODES", 24)
    torch.set_num_threads(1)
    first = lab.train_dqn(0, replay=True, use_target=True, track_progress=False)
    second = lab.train_dqn(0, replay=True, use_target=True, track_progress=False)
    assert first == second
    assert first["grad_steps"] > 0 and first["env_steps"] > lab.WARMUP
    assert 0.0 <= first["reaches_goal"] <= 1.0 and first["value"] <= 0.15
    assert first["progress"] == {}


def test_small_no_replay_and_no_target_train(monkeypatch) -> None:
    monkeypatch.setattr(lab, "EPISODES", 30)
    torch.set_num_threads(1)
    no_replay = lab.train_dqn(0, replay=False, use_target=True, track_progress=False)
    no_target = lab.train_dqn(0, replay=True, use_target=False, track_progress=False)
    assert no_replay["grad_steps"] > 0
    assert no_replay["env_steps"] > lab.WARMUP
    assert no_replay["env_steps"] >= no_replay["grad_steps"]
    assert no_target["grad_steps"] > 0
    assert 0.0 <= no_target["reaches_goal"] <= 1.0


def test_captured_full_dqn_summary() -> None:
    assert DATA["settings"]["episodes"] == 800 and DATA["settings"]["hidden"] == 64
    assert DATA["settings"]["full_seeds"] == list(range(10))
    assert len(DATA["full"]) == 10
    s = DATA["summary"]["dqn_full"]
    assert (s["value"]["mean"], s["value"]["sd"], s["value"]["min"], s["value"]["max"]) == (0.082, 0.025, 0.0278, 0.102)
    assert (s["value"]["median"], s["reaches_goal"]["mean"], s["reaches_goal"]["sd"]) == (0.0903, 0.9556, 0.0442)
    assert (s["best_actions"]["mean"], s["median_moves"]["mean"]) == (0.8454, 10.222)
    assert (s["late_goal"]["mean"], s["late_return"]["mean"]) == (0.9505, 0.4735)
    assert (s["above_95"], s["all_seeds"]) == (7, 10)
    assert DATA["full"][7]["value"] == 0.102 and DATA["full"][2]["value"] == 0.0278


def test_captured_ablations_and_paired() -> None:
    s = DATA["summary"]
    assert (s["dqn_no_replay"]["value"]["mean"], s["dqn_no_replay"]["reaches_goal"]["mean"], s["dqn_no_replay"]["best_actions"]["mean"]) == (0.0931, 0.9807, 0.8091)
    assert (s["dqn_no_target"]["value"]["mean"], s["dqn_no_target"]["reaches_goal"]["mean"], s["dqn_no_target"]["best_actions"]["mean"]) == (0.078, 0.9738, 0.7879)
    assert (s["dqn_no_target"]["above_95"], s["dqn_no_target"]["all_seeds"]) == (2, 3)
    assert (s["tabular"]["value"]["mean"], s["tabular"]["reaches_goal"]["mean"], s["tabular"]["value"]["sd"]) == (0.0974, 0.9981, 0.0008)
    assert (s["tabular"]["above_95"], s["tabular"]["all_seeds"]) == (10, 10)
    paired = DATA["paired"]["dqn_full_minus_tabular"]
    assert (paired["value"]["left_wins"], paired["value"]["right_wins"], paired["value"]["mean_diff"]) == (4, 6, -0.0154)
    assert (paired["reaches_goal"]["left_wins"], paired["reaches_goal"]["right_wins"], paired["reaches_goal"]["ties"]) == (0, 9, 1)
    assert (paired["best_actions"]["left_wins"], paired["best_actions"]["right_wins"], paired["best_actions"]["ties"]) == (7, 3, 0)
    assert (paired["late_return"]["left_wins"], paired["late_return"]["right_wins"]) == (1, 9)
    assert DATA["paired"]["dqn_full_minus_no_target"]["late_return"]["left_wins"] == 2


def test_tabular_and_derived_aggregates() -> None:
    rows = DATA["tabular"]
    assert len(rows) == 10 and rows[0]["value"] == 0.0969
    assert round(statistics.mean(row["value"] for row in rows), 4) == 0.0974
    assert DERIVED["progress_mean"]["full"]["200"]["value"] == 0.057
    assert DERIVED["progress_mean"]["full"]["400"]["value"] == 0.0823
    assert DERIVED["progress_mean"]["tabular"]["200"]["value"] == 0.0911
    assert DERIVED["progress_mean"]["tabular"]["800"]["value"] == 0.0974
    assert (DERIVED["matched_full"]["3"]["value"], DERIVED["matched_full"]["3"]["reaches_goal"]) == (0.0676, 0.9349)
    assert (DERIVED["matched_full"]["5"]["value"], DERIVED["matched_full"]["5"]["best_actions"]) == (0.0773, 0.8091)


def test_capture_structure_and_progress_keys() -> None:
    assert set(DATA) >= {"settings", "exact", "full", "no_replay", "no_target", "tabular", "summary", "paired"}
    assert (len(DATA["full"]), len(DATA["no_replay"]), len(DATA["no_target"]), len(DATA["tabular"])) == (10, 5, 3, 10)
    assert [row["seed"] for row in DATA["full"]] == list(range(10))
    assert [row["seed"] for row in DATA["no_replay"]] == list(range(5))
    assert [row["seed"] for row in DATA["no_target"]] == list(range(3))
    for group in ("full", "no_replay", "no_target", "tabular"):
        assert [row["seed"] for row in DATA[group]] == list(range(len(DATA[group])))
        for row in DATA[group]:
            assert list(row["progress"]) == ["200", "400", "600", "800"]
            assert 0.0 <= row["reaches_goal"] <= 1.0 and 0.0 <= row["best_actions"] <= 1.0
    assert DATA["paired"]["dqn_full_minus_tabular"]["value"]["left_wins"] + DATA["paired"]["dqn_full_minus_tabular"]["value"]["right_wins"] + DATA["paired"]["dqn_full_minus_tabular"]["value"]["ties"] == 10
    assert DATA["paired"]["dqn_full_minus_no_replay"]["value"]["left_wins"] + DATA["paired"]["dqn_full_minus_no_replay"]["value"]["right_wins"] + DATA["paired"]["dqn_full_minus_no_replay"]["value"]["ties"] == 5
    assert DATA["paired"]["dqn_full_minus_no_target"]["value"]["left_wins"] + DATA["paired"]["dqn_full_minus_no_target"]["value"]["right_wins"] + DATA["paired"]["dqn_full_minus_no_target"]["value"]["ties"] == 3
