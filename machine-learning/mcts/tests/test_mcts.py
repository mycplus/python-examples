"""Tests for RL07: board logic, minimax, UCT, backpropagation signs, play and captures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import mcts_lab as lab

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATA = json.loads((RESULTS / "mcts-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((RESULTS / "hand-windows.json").read_text(encoding="utf-8"))


def test_board_winner_and_draw() -> None:
    x_row = (1, 1, 1, 0, 2, 0, 0, 0, 2)
    o_column = (2, 1, 0, 2, 1, 0, 2, 0, 1)
    draw = (1, 2, 1, 1, 2, 2, 2, 1, 1)
    assert lab.winner(x_row) == 1 and lab.winner(o_column) == 2 and lab.winner(draw) == 0
    assert lab.is_terminal(x_row) and lab.is_terminal(draw) and not lab.is_terminal((0,) * 9)
    assert lab.legal((0,) * 9) == list(range(9))


def test_minimax_empty_and_terminal() -> None:
    assert lab.minimax((0,) * 9, 1) == 0 and lab.minimax((0,) * 9, 2) == 0
    x_row = (1, 1, 1, 0, 2, 0, 0, 0, 2)
    assert lab.minimax(x_row, 1) == 1 and lab.minimax(x_row, 2) == -1
    assert set(lab.optimal_actions(x_row, 1)) <= set(lab.legal(x_row))
    assert lab.optimal_actions((0,) * 9, 1)


def test_hand_uct_and_backprop() -> None:
    rows = {row["child"]: row for row in HAND["uct_children"]}
    assert (rows["A"]["q"], rows["A"]["exploration"], rows["A"]["uct"]) == (0.6, 0.9501, 1.5501)
    assert (rows["B"]["q"], rows["B"]["exploration"], rows["B"]["uct"]) == (0.75, 1.0622, 1.8122)
    assert (rows["C"]["q"], rows["C"]["exploration"], rows["C"]["uct"]) == (0.0, 2.1244, 2.1244)
    assert HAND["uct_selected"] == "C"
    assert [row["reward_added"] for row in HAND["backprop"]["path_root_to_terminal"]] == [-1, 1, -1, 1]
    assert [row["to_move"] for row in HAND["backprop"]["path_root_to_terminal"]] == ["X", "O", "X", "O"]


def test_search_root_visits_and_move() -> None:
    rng = np.random.default_rng(0)
    action, root = lab.search((0,) * 9, 1, 50, 1.4, rng)
    assert action in lab.legal((0,) * 9)
    assert root.visits == 50
    assert sum(child.visits for child in root.children) == 50
    best = max(root.children, key=lambda child: (child.visits, child.value / child.visits, -child.action))
    assert action == best.action


def test_play_is_deterministic_and_minimax_never_loses_to_agent() -> None:
    first = lab.play(0, 1, "random", 50, 1.4)
    second = lab.play(0, 1, "random", 50, 1.4)
    assert first == second and first in {"win", "draw", "loss"}
    # Against perfect minimax the agent can draw or lose, never win.
    for seed in (0, 1):
        for player in (1, 2):
            assert lab.play(seed, player, "minimax", 200, 1.4) in {"draw", "loss"}


def test_capture_budget_random_and_scores() -> None:
    b = DATA["budgets"]
    assert (b["50"]["random"]["overall"]["wins"], b["50"]["random"]["overall"]["draws"], b["50"]["random"]["overall"]["losses"]) == (69, 6, 5)
    assert (b["200"]["random"]["overall"]["wins"], b["200"]["random"]["overall"]["draws"], b["200"]["random"]["overall"]["losses"]) == (74, 6, 0)
    assert (b["800"]["random"]["overall"]["wins"], b["800"]["random"]["overall"]["draws"], b["800"]["random"]["overall"]["losses"]) == (76, 4, 0)
    assert (b["50"]["random"]["overall"]["win_rate"], b["200"]["random"]["overall"]["win_rate"], b["800"]["random"]["overall"]["win_rate"]) == (0.8625, 0.925, 0.95)
    assert (b["50"]["random"]["overall"]["score"], b["200"]["random"]["overall"]["score"], b["800"]["random"]["overall"]["score"]) == (0.9, 0.9625, 0.975)


def test_capture_minimax_and_roles() -> None:
    b = DATA["budgets"]
    for budget in ("50", "200", "800"):
        assert b[budget]["minimax"]["overall"]["wins"] == 0
        assert b[budget]["minimax"]["first_player"]["losses"] == 0
        assert b[budget]["minimax"]["first_player"]["draws"] == 40
    assert (b["50"]["minimax"]["overall"]["draws"], b["50"]["minimax"]["overall"]["losses"]) == (53, 27)
    assert (b["200"]["minimax"]["overall"]["draws"], b["200"]["minimax"]["overall"]["losses"]) == (63, 17)
    assert (b["800"]["minimax"]["overall"]["draws"], b["800"]["minimax"]["overall"]["losses"]) == (78, 2)
    assert (b["50"]["minimax"]["second_player"]["losses"], b["200"]["minimax"]["second_player"]["losses"], b["800"]["minimax"]["second_player"]["losses"]) == (27, 17, 2)
    assert (b["800"]["minimax"]["overall"]["draw_rate"], b["800"]["minimax"]["overall"]["score"]) == (0.975, 0.4875)


def test_capture_random_role_splits() -> None:
    b = DATA["budgets"]
    first_50 = b["50"]["random"]["first_player"]
    second_50 = b["50"]["random"]["second_player"]
    first_800 = b["800"]["random"]["first_player"]
    second_800 = b["800"]["random"]["second_player"]
    assert (first_50["wins"], first_50["draws"], first_50["losses"]) == (39, 1, 0)
    assert (second_50["wins"], second_50["draws"], second_50["losses"]) == (30, 5, 5)
    assert (first_800["wins"], first_800["draws"], first_800["losses"]) == (39, 1, 0)
    assert (second_800["wins"], second_800["draws"], second_800["losses"]) == (37, 3, 0)


def test_capture_exploration_sweep() -> None:
    e = DATA["exploration"]
    assert (e["0.2"]["random"]["overall"]["score"], e["1.4"]["random"]["overall"]["score"], e["2.8"]["random"]["overall"]["score"]) == (0.925, 0.9625, 0.95)
    assert (e["0.2"]["minimax"]["overall"]["draw_rate"], e["1.4"]["minimax"]["overall"]["draw_rate"], e["2.8"]["minimax"]["overall"]["draw_rate"]) == (0.7875, 0.7875, 0.8)
    assert (e["0.2"]["minimax"]["overall"]["losses"], e["1.4"]["minimax"]["overall"]["losses"], e["2.8"]["minimax"]["overall"]["losses"]) == (17, 17, 16)


def test_capture_settings_and_tree() -> None:
    assert DATA["settings"]["seeds"] == list(range(40))
    assert DATA["settings"]["games_per_matchup"] == 80
    assert DATA["settings"]["budgets"] == [50, 200, 800]
    assert DATA["settings"]["exploration"] == 1.4 and DATA["settings"]["exploration_sweep"] == [0.2, 1.4, 2.8]
    for budget in ("50", "200", "800"):
        for opponent in ("random", "minimax"):
            assert DATA["budgets"][budget][opponent]["overall"]["games"] == 80
    tree = DATA["hero_tree"]
    nodes = tree["nodes"]
    assert tree["simulations"] == 800 and tree["root_player"] == 1
    assert len(nodes) == 21
    root = next(node for node in nodes if node["depth"] == 0)
    assert root["visits"] == 800
    children = [node for node in nodes if node["parent"] == 0]
    assert len(children) == 9 and sum(child["visits"] for child in children) == 800
    center = next(node for node in children if node["action"] == 4)
    assert center["visits"] == 301
    assert sorted(node["depth"] for node in nodes).count(2) == 11
