"""Three questions about MCTS on tic-tac-toe, where every answer can be checked against minimax.

1. Two corners are taken. The centre looks best in random games, but only a corner wins. Who notices?
2. X opens in a corner. Only the centre saves O. How often is it found?
3. How many games are lost against a perfect player that varies its moves?
"""

from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np

import mcts_lab as lab

X, O = 1, 2
TWO_CORNERS = (X, 0, O, 0, 0, 0, 0, 0, 0)
CORNER_OPENING = (X, 0, 0, 0, 0, 0, 0, 0, 0)
BUDGETS = (50, 100, 200, 400, 800, 1600, 3200)
RUNS = 200
GAMES = 200
GAME_BUDGETS = (50, 200, 800)
C = 1.4


@cache
def random_value(state: tuple[int, ...], to_move: int, player: int) -> float:
    """Average result for `player` if both sides play every remaining move at random."""
    if lab.is_terminal(state):
        return lab.outcome(state, player)
    moves = lab.legal(state)
    return sum(random_value(lab.apply_move(state, move, to_move), 3 - to_move, player) for move in moves) / len(moves)


def move_table(state: tuple[int, ...], player: int) -> dict[int, dict[str, float]]:
    table = {}
    for move in lab.legal(state):
        after = lab.apply_move(state, move, player)
        table[move] = {
            "random_play": round(random_value(after, 3 - player, player), 4),
            "perfect_play": -lab.minimax(after, 3 - player),
        }
    return table


def flat_search(state: tuple[int, ...], player: int, playouts: int, rng: np.random.Generator) -> int:
    """The same playouts without a tree: shared equally among the moves, best average wins."""
    moves = rng.permutation(lab.legal(state)).tolist()
    totals, counts = dict.fromkeys(moves, 0.0), dict.fromkeys(moves, 0)
    for i in range(playouts):
        move = moves[i % len(moves)]
        totals[move] += lab.rollout(lab.apply_move(state, move, player), 3 - player, player, rng)
        counts[move] += 1
    return max(moves, key=lambda move: totals[move] / counts[move])


def share_correct(state: tuple[int, ...], player: int) -> dict[str, dict[str, float]]:
    best = set(lab.optimal_actions(state, player))
    result: dict[str, dict[str, float]] = {"tree": {}, "flat": {}}
    for playouts in BUDGETS:
        tree = [lab.search(state, player, playouts, C, np.random.default_rng(seed))[0] in best for seed in range(RUNS)]
        flat = [flat_search(state, player, playouts, np.random.default_rng(seed)) in best for seed in range(RUNS)]
        result["tree"][str(playouts)] = sum(tree) / RUNS
        result["flat"][str(playouts)] = sum(flat) / RUNS
    return result


def visit_history(state: tuple[int, ...], player: int, seed: int) -> dict[str, dict[int, int]]:
    """Visits per move in one search, at several moments. The seed is fixed, so each run repeats the last one."""
    return {
        str(n): {child.action: child.visits for child in lab.search(state, player, n, C, np.random.default_rng(seed))[1].children}
        for n in BUDGETS
    }


def perfect_games(agent: int, playouts: int) -> dict[str, float]:
    """Games against a perfect player that picks at random among its best moves."""
    lost, played = 0, set()
    for seed in range(GAMES):
        rng = np.random.default_rng([seed, agent, playouts])
        state, player, moves = (0,) * 9, X, []
        while not lab.is_terminal(state):
            if player == agent:
                move = lab.search(state, player, playouts, C, rng)[0]
            else:
                move = int(rng.choice(lab.optimal_actions(state, player)))
            moves.append(move)
            state, player = lab.apply_move(state, move, player), 3 - player
        lost += lab.winner(state) == 3 - agent
        played.add(tuple(moves))
    return {"games": GAMES, "lost": lost, "different_games": len(played)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/corner-trap.json")
    args = parser.parse_args()
    data = {
        "runs": RUNS,
        "c": C,
        "two_corners": {"moves": move_table(TWO_CORNERS, X), "share": share_correct(TWO_CORNERS, X), "visits_seed_0": visit_history(TWO_CORNERS, X, 0)},
        "corner_opening": {"moves": move_table(CORNER_OPENING, O), "share": share_correct(CORNER_OPENING, O)},
        "perfect_opponent": {name: {str(n): perfect_games(agent, n) for n in GAME_BUDGETS} for name, agent in (("first", X), ("second", O))},
    }
    Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("X in the top left corner, O in the top right, X to move")
    for move, row in data["two_corners"]["moves"].items():
        print(f"  square {move}: random play {row['random_play']:+.3f}, perfect play {row['perfect_play']:+d}")
    for name, title in (("two_corners", "Runs that choose a winning move"), ("corner_opening", "Runs that answer a corner with the centre")):
        print(title)
        for n in BUDGETS:
            print(f"  {n:5} playouts: tree {data[name]['share']['tree'][str(n)]:.3f}, no tree {data[name]['share']['flat'][str(n)]:.3f}")
    print("One search, visits per square")
    for n, visits in data["two_corners"]["visits_seed_0"].items():
        print(f"  {n:>5}: " + ", ".join(f"{move}: {visits[move]}" for move in sorted(visits)))
    print("Against a perfect player that varies its moves")
    for name, rows in data["perfect_opponent"].items():
        for n, row in rows.items():
            print(f"  moving {name}, {n:>3} playouts: {row['lost']} of {row['games']} lost, {row['different_games']} different games")


if __name__ == "__main__":
    main()
