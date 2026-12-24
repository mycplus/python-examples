"""Tests for SUP06: seed distributions, bootstrap, subset error, pairing and single-seed runs."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import rl_core as core
import seeds_lab as seeds

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA = json.loads((RESULTS / "seeds-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((RESULTS / "hand-windows.json").read_text(encoding="utf-8"))


def test_seed_design_has_50_seeds_and_one_agent() -> None:
    assert seeds.SEEDS == tuple(range(50))
    assert len(seeds.SEEDS) == 50
    assert DATA["settings"]["agents_per_seed"] == 1
    assert DATA["settings"]["seeds"] == 50 and DATA["settings"]["seed_first"] == 0 and DATA["settings"]["seed_last"] == 49
    assert DATA["settings"]["cliff_episodes"] == 500 and DATA["settings"]["floor_episodes"] == 2000


def test_describe_values() -> None:
    result = seeds.describe([1.0, 2.0, 3.0, 4.0])
    assert result["mean"] == 2.5 and result["median"] == 2.5
    assert result["min"] == 1.0 and result["max"] == 4.0
    assert result["sd"] == round(float(statistics.stdev([1.0, 2.0, 3.0, 4.0])), 4)


def test_bootstrap_interval_structure_and_constant_case() -> None:
    ci = seeds.bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ci["low"] < 3.0 < ci["high"] and ci["draws"] == 5000
    constant = seeds.bootstrap_ci([-13.0] * 50)
    assert (constant["low"], constant["high"]) == (-13.0, -13.0)


def test_subset_error_structure() -> None:
    values = [float(value) for value in range(1, 51)]
    errors = seeds.subset_error(values, counts=(3, 10, 50), draws=200)
    by_n = {row["n"]: row for row in errors}
    assert by_n[50]["mean_abs_error"] == 0.0 and by_n[50]["draws"] == 1
    assert by_n[3]["draws"] == 200
    assert by_n[3]["mean_abs_error"] > by_n[10]["mean_abs_error"] > 0.0
    assert by_n[3]["p90_abs_error"] >= by_n[3]["mean_abs_error"]


def test_paired_rows_counts() -> None:
    left = [{"greedy_return": -17.0, "greedy_goal": 1, "greedy_moves": 17, "training_return": -26.0, "training_cliff_episode_rate": 0.05, "training_cliff_falls_per_episode": 0.06}] * 2
    right = [{"greedy_return": -13.0, "greedy_goal": 1, "greedy_moves": 13, "training_return": -49.0, "training_cliff_episode_rate": 0.25, "training_cliff_falls_per_episode": 0.33}] * 2
    paired = seeds.paired_rows(left, right)
    assert paired["training_return"]["left_wins"] == 2 and paired["training_return"]["right_wins"] == 0
    assert paired["greedy_return"]["left_wins"] == 0 and paired["greedy_return"]["right_wins"] == 2
    assert paired["greedy_moves"]["mean_diff"] == 4.0 and paired["greedy_goal"]["ties"] == 2


def test_one_cliff_seed_matches_capture() -> None:
    rows = DATA["cliff"]["sarsa"]
    for seed in (0, 1):
        run = core.train(core.cliff_spec(), "sarsa", agents=1, episodes=500, alpha=0.5, gamma=1.0, epsilon=(0.1, 0.1, 0), seed=seed, max_steps=100)
        greedy = core.greedy_cliff(core.cliff_spec(), run["q"], max_steps=100)
        row = rows[seed]
        assert int(greedy["goals"][0]) == row["greedy_goal"]
        assert int(greedy["moves"][0]) == row["greedy_moves"]
        assert round(run["training"]["mean_return_last_200"], 4) == row["training_return"]
    q = core.train(core.cliff_spec(), "q_learning", agents=1, episodes=500, alpha=0.5, gamma=1.0, epsilon=(0.1, 0.1, 0), seed=0, max_steps=100)
    assert core.greedy_cliff(core.cliff_spec(), q["q"], max_steps=100)["returns"][0] == -13.0


def test_one_floor_seed_matches_capture() -> None:
    run = core.train(core.floor_spec(), "q_learning", agents=1, episodes=2000, alpha=0.1, gamma=0.9, epsilon=(1.0, 0.05, 500), seed=0, max_steps=100)
    summary = core.summarize_floor(core.floor_spec(), run["q"])
    row = DATA["floor_q"][0]
    assert summary["value"] == row["value"] and summary["best_actions"] == row["best_actions"]


def test_cliff_summary_matches_capture() -> None:
    sarsa = DATA["summary"]["cliff"]["sarsa"]
    q = DATA["summary"]["cliff"]["q_learning"]
    assert (sarsa["greedy_goal"]["count"], sarsa["greedy_goal"]["of"], sarsa["greedy_goal"]["proportion"]) == (46, 50, 0.92)
    assert (sarsa["greedy_return"]["mean"], sarsa["greedy_return"]["sd"], sarsa["greedy_return"]["min"], sarsa["greedy_return"]["max"]) == (-23.8, 22.7048, -100.0, -17.0)
    assert (sarsa["training_return"]["mean"], sarsa["training_return"]["sd"]) == (-26.5276, 3.6951)
    assert (q["greedy_goal"]["count"], q["greedy_return"]["mean"], q["greedy_return"]["sd"]) == (50, -13.0, 0.0)
    assert (q["training_return"]["mean"], q["training_return"]["sd"]) == (-49.4125, 4.7973)
    assert (sarsa["training_cliff_falls_per_episode"]["mean"], q["training_cliff_falls_per_episode"]["mean"]) == (0.0486, 0.3283)


def test_seed_budget_and_paired_capture() -> None:
    budget = DATA["seed_budget"]
    err = {row["n"]: row for row in budget["cliff_sarsa_training_return"]["error_by_seed_count"]}
    assert err[3]["mean_abs_error"] == 1.7054 and err[20]["mean_abs_error"] == 0.5075 and err[50]["mean_abs_error"] == 0.0
    greedy = {row["n"]: row for row in budget["cliff_sarsa_greedy_return"]["error_by_seed_count"]}
    assert greedy[3]["mean_abs_error"] == 10.2485 and greedy[3]["max_abs_error"] == 49.2
    floor_value = {row["n"]: row for row in budget["floor_q_value"]["error_by_seed_count"]}
    assert floor_value[3]["mean_abs_error"] == 0.0003 and floor_value[3]["max_abs_error"] == 0.0014
    paired = DATA["paired_seeds"]
    assert (paired["training_return"]["left_wins"], paired["training_return"]["right_wins"], paired["training_return"]["ties"]) == (50, 0, 0)
    assert (paired["greedy_return"]["left_wins"], paired["greedy_return"]["right_wins"], paired["greedy_return"]["ties"]) == (0, 50, 0)
    assert (paired["greedy_goal"]["right_wins"], paired["greedy_goal"]["ties"]) == (4, 46)
    assert paired["training_return"]["mean_diff"] == 22.8849 and paired["greedy_return"]["mean_diff"] == -10.8


def test_hand_values() -> None:
    assert HAND["first_three_seed_training_returns"] == [-25.82, -23.995, -23.125]
    assert (HAND["first_three_mean"], HAND["first_three_stdev"]) == (-24.3133, 1.3754)
    assert HAND["greedy_return_counts"] == {"-100.0": 4, "-19.0": 4, "-17.0": 42}
    assert (HAND["greedy_goal_seeds"], HAND["greedy_fail_seeds"]) == (46, 4)
    assert HAND["floor_step_cost"] == -0.04 and HAND["floor_slip"] == 0.2
