"""Tests for the short program, the two-corner position and Connect Four."""

import json
import math
import random
from pathlib import Path

import numpy as np

import connect_four as c4
import corner_trap as trap
import mcts_lab as lab
import quick_start as qs


def four_by_eye(discs: int) -> bool:
    cells = {(bit // 7, bit % 7) for bit in range(49) if discs >> bit & 1}
    return any(all((x + i * dx, y + i * dy) in cells for i in range(4)) for x, y in cells for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)))


def test_has_four_agrees_with_a_slow_check() -> None:
    rng = random.Random(0)
    found = 0
    for _ in range(3000):
        board = c4.Board()
        while not board.over():
            board = board.play(rng.choice(board.legal()))
            assert c4.has_four(board.other) == four_by_eye(board.other)
        found += board.last_player_won()
    assert found > 2900


def test_playout_reports_for_the_player_who_just_moved() -> None:
    board = c4.Board()
    for column in (0, 1, 0, 1, 0, 1, 0):
        board = board.play(column)
    assert board.last_player_won()
    assert c4.playout(board, random.Random(0)) == 1.0


def test_connect_four_players_take_a_win_and_block_a_loss() -> None:
    win, block = c4.Board(), c4.Board()
    for column in (0, 1, 0, 1, 0, 1):
        win = win.play(column)
    for column in (0, 6, 0, 5, 0):
        block = block.play(column)
    for player in (("tree", 400, 1.0), ("lookahead", 4), ("flat", 700)):
        assert c4.choose(player, win, random.Random(1)) == 0
        assert c4.choose(player, block, random.Random(1)) == 0


def test_tree_counts_add_up() -> None:
    root = c4.tree_search(c4.Board(), 300, 1.0, random.Random(2))
    assert root.visits == 300 == sum(child.visits for child in root.children)
    stack = [root]
    while stack:
        node = stack.pop()
        assert 0 <= node.wins <= node.visits
        assert node.visits >= sum(child.visits for child in node.children)
        stack += node.children


def test_random_games_prefer_the_centre_but_a_corner_wins() -> None:
    table = trap.move_table(trap.TWO_CORNERS, trap.X)
    assert max(table, key=lambda move: table[move]["random_play"]) == 4
    assert table[4]["perfect_play"] == 0
    assert [move for move in table if table[move]["perfect_play"] == 1] == [3, 6, 8]


def test_only_the_centre_answers_a_corner() -> None:
    assert lab.optimal_actions(trap.CORNER_OPENING, trap.O) == [4]


def test_tree_finds_the_corner_and_flat_search_does_not() -> None:
    tree = [lab.search(trap.TWO_CORNERS, 1, 800, 1.4, np.random.default_rng(seed))[0] for seed in range(10)]
    flat = [trap.flat_search(trap.TWO_CORNERS, 1, 3200, np.random.default_rng(seed)) for seed in range(10)]
    assert sum(move in (3, 6, 8) for move in tree) >= 9
    assert sum(move == 4 for move in flat) >= 6


def test_quick_start_finds_a_winning_corner() -> None:
    root = qs.search("X.O......", "X", 1600)
    assert root.visits == 1600 == sum(child.visits for child in root.children)
    assert max(root.children, key=lambda child: child.visits).move in (3, 6, 8)


def test_a_reward_scale_change_is_a_change_of_c() -> None:
    """Rewards of -1 to 1 with c give the same order as rewards of 0 to 1 with c / 2."""
    wins, visits, parent, c = 7.0, 10, 40, 1.4
    small = wins / visits + c / 2 * (np.log(parent) / visits) ** 0.5
    large = (2 * wins - visits) / visits + c * (np.log(parent) / visits) ** 0.5
    assert abs(large - (2 * small - 1)) < 1e-12


def test_uct_example_from_the_article() -> None:
    def score(wins: float, visits: int, c: float) -> float:
        return round(wins / visits + c * math.sqrt(math.log(10) / visits), 2)

    children = {"A": (4, 5), "B": (3, 4), "C": (0, 1)}
    assert {name: score(*child, 1.0) for name, child in children.items()} == {"A": 1.48, "B": 1.51, "C": 1.52}
    assert {name: score(*child, 0.5) for name, child in children.items()} == {"A": 1.14, "B": 1.13, "C": 0.76}


def test_stored_results() -> None:
    results = Path(__file__).resolve().parent.parent / "results"
    corner = json.loads((results / "corner-trap-ubuntu.json").read_text(encoding="utf-8"))["two_corners"]["share"]
    assert (corner["tree"]["50"], corner["tree"]["3200"]) == (0.55, 1.0)
    assert (corner["flat"]["50"], corner["flat"]["3200"]) == (0.635, 0.16)
    rows = json.loads((results / "connect-four-ubuntu.json").read_text(encoding="utf-8"))["rows"]
    score = {(row["match"], row["setting"]): row["score"] for row in rows}
    assert all(row["wins"] + row["draws"] + row["losses"] == row["games"] == 500 for row in rows)
    assert score["tree vs lookahead 6", 100] < score["tree vs lookahead 6", 400] < score["tree vs lookahead 6", 1600]
    assert score["c against 1.0", 0.0] < 0.1
