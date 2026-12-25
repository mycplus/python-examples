"""Tests for RL06: hand updates, actor-critic horizons, critic error and captures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import ac_lab as lab
import hand_check

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA = json.loads((RESULTS / "ac-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((RESULTS / "hand-windows.json").read_text(encoding="utf-8"))
DERIVED = json.loads((RESULTS / "derived-windows.json").read_text(encoding="utf-8"))


def test_hand_updates() -> None:
    nonterminal, terminal = HAND["nonterminal"], HAND["terminal"]
    assert (nonterminal["target"], nonterminal["delta"], nonterminal["new_value_s"]) == (0.14, 0.04, 0.104)
    assert (nonterminal["update_chosen_logit"], nonterminal["update_other_logit"]) == (0.0008, -0.0008)
    assert (terminal["target"], terminal["delta"], terminal["new_value_s"]) == (-0.04, -0.14, 0.086)
    assert (terminal["update_chosen_logit"], terminal["update_other_logit"]) == (-0.0028, 0.0028)
    assert HAND["actor_scores"] == {"theta_A_if_A": 0.4, "theta_A_if_B": -0.6, "theta_B_if_A": -0.4, "theta_B_if_B": 0.6}
    assert hand_check.one_step(-0.04, 0.10, 0.20, chosen="B")["update_chosen_logit"] == 0.0012


def test_greedy_evaluation_and_critic_error() -> None:
    env = lab.core.floor_spec()["env"]
    theta = np.zeros((25, 4))
    summary = lab.greedy_summary(env, theta)
    assert abs(summary["entropy"] - np.log(4)) < 1e-3 and abs(summary["max_prob"] - 0.25) < 1e-6
    assert -1.0 < summary["value"] < 0.102
    start, exact_start, mae = lab.critic_error(env, np.zeros(25), theta)
    assert start == 0.0 and abs(exact_start) < 1.0 and mae > 0


def test_small_one_step_is_deterministic() -> None:
    first = lab.train_actor_critic(0, horizon=1, episodes=15, checkpoints=())
    second = lab.train_actor_critic(0, horizon=1, episodes=15, checkpoints=())
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["progress"] == {} and -1.0 < first["value"] < 1.0
    assert 0.0 <= first["goal"] <= 1.0 and 0.0 <= first["critic_mae"] < 1.0


def test_small_horizons_train() -> None:
    for horizon in (4, None):
        run = lab.train_actor_critic(0, horizon=horizon, episodes=15, checkpoints=())
        assert run["seed"] == 0 and -1.0 < run["value"] < 1.0
        assert run["critic_start"] == run["critic_start"] and np.isfinite(run["critic_mae"])


def test_capture_actor_critic_summaries() -> None:
    s = DATA["summary"]
    one, four, mc = s["one_step"], s["four_step"], s["monte_carlo"]
    assert (one["value"]["mean"], one["value"]["sd"], one["value"]["min"], one["value"]["max"]) == (0.0991, 0.0002, 0.0986, 0.0992)
    assert (one["goal"]["mean"], one["match"]["mean"], one["match"]["sd"]) == (0.9874, 0.9, 0.0192)
    assert (four["value"]["mean"], four["goal"]["mean"], four["match"]["mean"]) == (0.0992, 0.9875, 0.8545)
    assert (mc["value"]["mean"], mc["goal"]["mean"], mc["match"]["mean"], mc["goal"]["max"]) == (0.0987, 0.9911, 0.8091, 1.0)
    assert (one["entropy"]["mean"], four["entropy"]["mean"], mc["entropy"]["mean"]) == (0.8042, 0.8146, 0.8195)
    assert (one["train_return_last100"]["mean"], four["train_return_last100"]["mean"], mc["train_return_last100"]["mean"]) == (0.0254, 0.0272, 0.0216)
    assert (one["seeds_above_95"], four["seeds_above_95"], mc["seeds_above_95"]) == (10, 10, 10)


def test_capture_critic_values() -> None:
    s = DATA["summary"]
    assert (s["one_step"]["critic_mae"]["mean"], s["four_step"]["critic_mae"]["mean"], s["monte_carlo"]["critic_mae"]["mean"]) == (0.0712, 0.069, 0.0954)
    assert (s["one_step"]["critic_start"]["mean"], s["four_step"]["critic_start"]["mean"], s["monte_carlo"]["critic_start"]["mean"]) == (0.0315, 0.0384, 0.0466)
    assert (s["one_step"]["exact_policy_start"]["mean"], s["four_step"]["exact_policy_start"]["mean"], s["monte_carlo"]["exact_policy_start"]["mean"]) == (0.0268, 0.0246, 0.0206)
    assert s["monte_carlo"]["critic_mae"]["min"] == 0.0789 and s["monte_carlo"]["critic_mae"]["max"] == 0.1329
    assert s["one_step"]["critic_mae"]["min"] == 0.0526 and s["one_step"]["critic_mae"]["max"] == 0.0901


def test_capture_q_reference() -> None:
    q = DATA["summary"]["q_reference"]
    assert (q["value"]["mean"], q["value"]["sd"], q["goal"]["mean"], q["match"]["mean"]) == (0.0975, 0.0007, 0.9995, 0.8318)
    assert q["seeds_above_95"] == 10
    assert "entropy" not in q and "critic_mae" not in q


def test_paired_capture() -> None:
    p = DATA["paired"]
    a = p["one_step_minus_monte_carlo"]
    assert (a["match"]["mean_diff"], a["match"]["left_wins"], a["match"]["ties"]) == (0.0909, 8, 2)
    assert (a["critic_mae"]["mean_diff"], a["critic_mae"]["left_wins"], a["critic_mae"]["right_wins"]) == (-0.0241, 0, 10)
    assert (a["goal"]["left_wins"], a["goal"]["right_wins"], a["goal"]["ties"]) == (1, 4, 5)
    b = p["one_step_minus_four_step"]
    assert (b["match"]["left_wins"], b["match"]["right_wins"], b["match"]["ties"]) == (7, 1, 2)
    assert (b["value"]["right_wins"], b["value"]["ties"]) == (1, 9)
    c = p["four_step_minus_monte_carlo"]
    assert (c["critic_mae"]["left_wins"], c["critic_mae"]["right_wins"]) == (1, 9)
    assert (c["match"]["left_wins"], c["match"]["right_wins"]) == (6, 1)


def test_checkpoint_means_and_spans() -> None:
    prog = DERIVED["checkpoint_mean"]
    assert (prog["one_step"]["500"]["value"], prog["one_step"]["2000"]["value"]) == (0.0988, 0.0991)
    assert (prog["four_step"]["500"]["value"], prog["four_step"]["1500"]["value"], prog["four_step"]["2000"]["value"]) == (0.0745, 0.099, 0.0992)
    assert (prog["monte_carlo"]["500"]["value"], prog["monte_carlo"]["1000"]["value"]) == (-0.0649, 0.0986)
    assert (prog["q_reference"]["1000"]["value"], prog["q_reference"]["2000"]["value"]) == (0.097, 0.0975)
    assert (prog["one_step"]["500"]["critic_mae"], prog["four_step"]["500"]["critic_mae"], prog["monte_carlo"]["500"]["critic_mae"]) == (0.0876, 0.0771, 0.1143)
    spans = DERIVED["spans"]
    assert (spans["actor_critic_value_span"], spans["actor_critic_success_span"]) == (0.0005, 0.0037)
    assert (spans["q_value_gap_min"], spans["q_value_gap_max"], spans["q_success_gap_min"], spans["q_success_gap_max"]) == (0.0012, 0.0017, 0.0084, 0.0121)


def test_capture_structure() -> None:
    assert DATA["settings"]["seeds"] == list(range(10))
    assert DATA["settings"]["episodes"] == 2000 and DATA["settings"]["alpha"] == 0.05 and DATA["settings"]["beta"] == 0.1
    assert DATA["settings"]["horizons"]["one_step"] == 1 and DATA["settings"]["horizons"]["four_step"] == 4
    for name in ("one_step", "four_step", "monte_carlo"):
        assert len(DATA["runs"][name]) == 10
        for row in DATA["runs"][name]:
            assert list(row["progress"]) == ["500", "1000", "1500", "2000"]
            assert 0.0 <= row["goal"] <= 1.0 and 0.0 <= row["match"] <= 1.0
    assert len(DATA["q_reference"]) == 10
    assert DATA["settings"]["exact_value"] == 0.102 and DATA["settings"]["exact_goal"] == 0.9767
