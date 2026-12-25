"""RL07: Monte Carlo Tree Search on tic-tac-toe with UCT, rollouts and backpropagation."""

from __future__ import annotations

import argparse
import json
import math
from functools import cache
from pathlib import Path

import numpy as np

WIN_LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
SEEDS = tuple(range(40))
BUDGETS = (50, 200, 800)
EXPLORATION = 1.4
EXPLORATION_SWEEP = (0.2, 1.4, 2.8)
SWEEP_BUDGET = 200


def winner(state: tuple[int, ...]) -> int:
    for a, b, c in WIN_LINES:
        if state[a] and state[a] == state[b] == state[c]:
            return state[a]
    return 0


def legal(state: tuple[int, ...]) -> list[int]:
    return [i for i, value in enumerate(state) if value == 0]


def apply_move(state: tuple[int, ...], action: int, player: int) -> tuple[int, ...]:
    board = list(state)
    board[action] = player
    return tuple(board)


def is_terminal(state: tuple[int, ...]) -> bool:
    return winner(state) != 0 or 0 not in state


@cache
def minimax(state: tuple[int, ...], player: int) -> int:
    w = winner(state)
    if w:
        return 1 if w == player else -1
    if 0 not in state:
        return 0
    return max(-minimax(apply_move(state, action, player), 3 - player) for action in legal(state))


def optimal_actions(state: tuple[int, ...], player: int) -> list[int]:
    values = {action: -minimax(apply_move(state, action, player), 3 - player) for action in legal(state)}
    best = max(values.values())
    return [action for action, value in values.items() if value == best]


class Node:
    __slots__ = ("action", "children", "parent", "state", "to_move", "untried", "value", "visits")

    def __init__(self, state: tuple[int, ...], to_move: int, parent=None, action=None):
        self.state = state
        self.to_move = to_move
        self.parent = parent
        self.action = action
        self.children: list[Node] = []
        self.untried = legal(state)
        self.visits = 0
        self.value = 0.0


def outcome(state: tuple[int, ...], root_player: int) -> float:
    w = winner(state)
    if w == root_player:
        return 1.0
    if w:
        return -1.0
    return 0.0


def rollout(state: tuple[int, ...], to_move: int, root_player: int, rng: np.random.Generator) -> float:
    while not is_terminal(state):
        state = apply_move(state, int(rng.choice(legal(state))), to_move)
        to_move = 3 - to_move
    return outcome(state, root_player)


def search(root_state: tuple[int, ...], root_player: int, simulations: int, c: float, rng: np.random.Generator) -> tuple[int, Node]:
    root = Node(root_state, root_player)
    for _ in range(simulations):
        node = root
        while not is_terminal(node.state) and not node.untried:
            best, best_score = None, -1e18
            for child in node.children:
                score = child.value / child.visits + c * math.sqrt(math.log(node.visits) / child.visits)
                if score > best_score:
                    best_score, best = score, child
            node = best
        if not is_terminal(node.state) and node.untried:
            action = node.untried.pop()
            child = Node(apply_move(node.state, action, node.to_move), 3 - node.to_move, node, action)
            node.children.append(child)
            node = child
        result = rollout(node.state, node.to_move, root_player, rng) if not is_terminal(node.state) else outcome(node.state, root_player)
        while node is not None:
            node.visits += 1
            node.value += result if node.to_move != root_player else -result
            node = node.parent
    if not root.children:
        return legal(root_state)[0], root
    best_child = max(root.children, key=lambda child: (child.visits, child.value / child.visits, -child.action))
    return best_child.action, root


def random_action(state: tuple[int, ...], rng: np.random.Generator) -> int:
    return int(rng.choice(legal(state)))


def play(mcts_seed: int, mcts_player: int, opponent: str, simulations: int, c: float) -> str:
    rng = np.random.default_rng(mcts_seed)
    state = (0,) * 9
    player = 1
    while not is_terminal(state):
        if player == mcts_player:
            action, _root = search(state, player, simulations, c, rng)
        elif opponent == "random":
            action = random_action(state, rng)
        else:
            action = optimal_actions(state, player)[0]
        state = apply_move(state, action, player)
        player = 3 - player
    w = winner(state)
    if w == 0:
        return "draw"
    return "win" if w == mcts_player else "loss"


def tally(results: list[str]) -> dict[str, float]:
    wins, draws, losses = results.count("win"), results.count("draw"), results.count("loss")
    games = len(results)
    return {
        "games": games, "wins": wins, "draws": draws, "losses": losses,
        "win_rate": round(wins / games, 4), "draw_rate": round(draws / games, 4), "loss_rate": round(losses / games, 4),
        "score": round((wins + 0.5 * draws) / games, 4),
    }


def matchup(opponent: str, simulations: int, c: float, seeds=SEEDS) -> dict[str, object]:
    first: list[str] = []
    second: list[str] = []
    for seed in seeds:
        first.append(play(seed, 1, opponent, simulations, c))
        second.append(play(seed, 2, opponent, simulations, c))
    return {"overall": tally(first + second), "first_player": tally(first), "second_player": tally(second)}


def dump_tree(root_state, root_player, simulations, c, seed, min_visits=8, max_depth=2) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    _action, root = search(root_state, root_player, simulations, c, rng)
    nodes: list[dict[str, object]] = []

    def attach_grandchildren(node: Node, node_id: int, depth: int) -> None:
        if depth >= max_depth:
            return
        children = sorted(node.children, key=lambda child: (-child.visits, child.action))[:2]
        for child in children:
            if child.visits < min_visits:
                continue
            nodes.append({"id": len(nodes), "parent": node_id, "depth": depth + 1, "visits": child.visits, "value": round(child.value, 2), "to_move": child.to_move, "action": child.action})

    nodes.append({"id": 0, "parent": None, "depth": 0, "visits": root.visits, "value": round(root.value, 2), "to_move": root.to_move, "action": None})
    for child in sorted(root.children, key=lambda child: (-child.visits, child.action)):
        if child.visits < min_visits:
            continue
        nodes.append({"id": len(nodes), "parent": 0, "depth": 1, "visits": child.visits, "value": round(child.value, 2), "to_move": child.to_move, "action": child.action})
        attach_grandchildren(child, len(nodes) - 1, 1)
    return {"root_state": list(root_state), "root_player": root_player, "simulations": simulations, "c": c, "seed": seed, "nodes": nodes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/mcts.json")
    args = parser.parse_args()
    budgets: dict[str, dict[str, object]] = {}
    for simulations in BUDGETS:
        budgets[str(simulations)] = {opponent: matchup(opponent, simulations, EXPLORATION) for opponent in ("random", "minimax")}
    sweep: dict[str, dict[str, object]] = {}
    for c in EXPLORATION_SWEEP:
        sweep[str(c)] = {opponent: matchup(opponent, SWEEP_BUDGET, c) for opponent in ("random", "minimax")}
    payload = {
        "settings": {
            "game": "3x3 tic-tac-toe; X moves first; win line wins, full board without a winner is a draw",
            "seeds": list(SEEDS), "games_per_matchup": len(SEEDS) * 2,
            "budgets": list(BUDGETS), "exploration": EXPLORATION, "exploration_sweep": list(EXPLORATION_SWEEP), "sweep_budget": SWEEP_BUDGET,
            "opponents": ["random", "minimax"], "mcts_policy": "UCT with random rollouts, fresh tree each move, most-visited root child for the move",
            "tie_break": "highest visits, then highest mean value, then lowest action index",
            "opponent_minimax": "perfect play; first optimal action in ascending board order",
            "note": "One MCTS seed is used for both roles against one opponent; the same seeds are reused across budgets and C values.",
        },
        "budgets": budgets,
        "exploration": sweep,
        "hero_tree": dump_tree((0,) * 9, 1, 800, EXPLORATION, 0),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for simulations, opponents in budgets.items():
        print("budget", simulations, {opp: opponents[opp]["overall"] for opp in opponents})
    for c, opponents in sweep.items():
        print("c", c, {opp: opponents[opp]["overall"] for opp in opponents})


if __name__ == "__main__":
    main()
