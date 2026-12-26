"""Monte Carlo tree search on Connect Four, a game too large for a plain minimax search.

The board is 7 columns by 6 rows. Each player's discs are the bits of one integer, seven bits per
column, so a line of four can be found with a few shifts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

COLUMNS, ROWS = 7, 6
CENTRE_FIRST = (3, 2, 4, 1, 5, 0, 6)
FULL = COLUMNS * ROWS


def has_four(discs: int) -> bool:
    for shift in (1, 7, 6, 8):
        pairs = discs & (discs >> shift)
        if pairs & (pairs >> (2 * shift)):
            return True
    return False


class Board:
    """`mine` belongs to the player to move, `other` to the player who moved last."""

    __slots__ = ("heights", "mine", "moves", "other")

    def __init__(self, mine: int = 0, other: int = 0, heights: tuple[int, ...] = (0,) * COLUMNS, moves: int = 0):
        self.mine, self.other, self.heights, self.moves = mine, other, heights, moves

    def legal(self) -> list[int]:
        return [column for column in range(COLUMNS) if self.heights[column] < ROWS]

    def play(self, column: int) -> Board:
        heights = list(self.heights)
        disc = 1 << (column * 7 + heights[column])
        heights[column] += 1
        return Board(self.other, self.mine | disc, tuple(heights), self.moves + 1)

    def last_player_won(self) -> bool:
        return has_four(self.other)

    def over(self) -> bool:
        return self.moves == FULL or self.last_player_won()


def playout(board: Board, rng: random.Random) -> float:
    """Play random moves to the end. Returns 1, 0.5 or 0 for the player who moved last on `board`."""
    if has_four(board.other):
        return 1.0
    mine, other, heights, moves = board.mine, board.other, list(board.heights), board.moves
    open_columns = [column for column in range(COLUMNS) if heights[column] < ROWS]
    mover_is_last_player = False
    while moves < FULL:
        column = open_columns[int(rng.random() * len(open_columns))]
        mine |= 1 << (column * 7 + heights[column])
        heights[column] += 1
        moves += 1
        if heights[column] == ROWS:
            open_columns.remove(column)
        if has_four(mine):
            return 1.0 if mover_is_last_player else 0.0
        mine, other = other, mine
        mover_is_last_player = not mover_is_last_player
    return 0.5


class Node:
    __slots__ = ("board", "children", "move", "parent", "untried", "visits", "wins")

    def __init__(self, board: Board, parent: Node | None = None, move: int | None = None, rng: random.Random | None = None):
        self.board, self.parent, self.move = board, parent, move
        self.children: list[Node] = []
        self.untried = [] if board.over() else board.legal()
        if rng is not None:
            rng.shuffle(self.untried)
        self.visits = 0
        self.wins = 0.0


def tree_search(board: Board, playouts: int, c: float, rng: random.Random) -> Node:
    root = Node(board, rng=rng)
    for _ in range(playouts):
        node = root
        while not node.untried and node.children:
            log_visits = math.log(node.visits)
            node = max(node.children, key=lambda child: child.wins / child.visits + c * math.sqrt(log_visits / child.visits))
        if node.untried:
            move = node.untried.pop()
            node.children.append(Node(node.board.play(move), node, move, rng))
            node = node.children[-1]
        result = playout(node.board, rng)
        while node is not None:
            node.visits += 1
            node.wins += result
            result = 1.0 - result
            node = node.parent
    return root


def tree_move(board: Board, playouts: int, c: float, rng: random.Random) -> int:
    return max(tree_search(board, playouts, c, rng).children, key=lambda child: child.visits).move


def flat_move(board: Board, playouts: int, rng: random.Random) -> int:
    """No tree: share the same number of playouts equally among the legal moves, keep the best average."""
    moves = board.legal()
    rng.shuffle(moves)
    after = [board.play(move) for move in moves]
    totals = [0.0] * len(moves)
    counts = [0] * len(moves)
    for i in range(playouts):
        k = i % len(moves)
        totals[k] += playout(after[k], rng)
        counts[k] += 1
    averages = [total / count if count else -1.0 for total, count in zip(totals, counts, strict=True)]
    return moves[averages.index(max(averages))]


def forced(board: Board, depth: int, alpha: int, beta: int) -> int:
    """1 if the player to move can force a win within `depth` moves, -1 if they must lose, else 0."""
    if board.last_player_won():
        return -1
    if depth == 0 or board.moves == FULL:
        return 0
    for column in CENTRE_FIRST:
        if board.heights[column] < ROWS:
            alpha = max(alpha, -forced(board.play(column), depth - 1, -beta, -alpha))
            if alpha >= beta:
                break
    return alpha


def lookahead_move(board: Board, depth: int, rng: random.Random) -> int:
    """Minimax cut off at `depth` moves. It sees forced wins and losses and is otherwise blind."""
    moves = board.legal()
    rng.shuffle(moves)
    return max(moves, key=lambda move: -forced(board.play(move), depth - 1, -1, 1))


def choose(player: tuple, board: Board, rng: random.Random) -> int:
    kind = player[0]
    if kind == "tree":
        return tree_move(board, player[1], player[2], rng)
    if kind == "flat":
        return flat_move(board, player[1], rng)
    if kind == "lookahead":
        return lookahead_move(board, player[1], rng)
    return rng.choice(board.legal())


def game(job: tuple) -> float:
    """One game after two random opening moves. Returns the points of player `a`."""
    a, b, opening, a_first = job
    rng = random.Random(opening)
    board = Board().play(rng.randrange(COLUMNS)).play(rng.randrange(COLUMNS))
    rng = random.Random(1000 * opening + a_first)
    players = (a, b) if a_first else (b, a)
    while not board.over():
        board = board.play(choose(players[board.moves % 2], board, rng))
    if not board.last_player_won():
        return 0.5
    winner = players[(board.moves - 1) % 2]
    return 1.0 if winner is players[0 if a_first else 1] else 0.0


TREE_C = 1.0
GAMES = 500
FLAT_BUDGETS = (100, 400, 1600)
DEPTHS = (4, 6)
LOOKAHEAD_BUDGETS = (100, 400, 1600)
EXPLORATION = (0.0, 0.25, 0.5, 1.0, 1.4, 2.8)
SWEEP_PLAYOUTS = 400


def match(a: tuple, b: tuple, games: int, pool: ProcessPoolExecutor) -> dict[str, float]:
    """Every opening is played twice, once with each player moving first."""
    jobs = [(a, b, opening, first) for opening in range(games // 2) for first in (1, 0)]
    points = list(pool.map(game, jobs, chunksize=2))
    pairs = [(points[i] + points[i + 1]) / 2 for i in range(0, games, 2)]
    mean = sum(pairs) / len(pairs)
    spread = math.sqrt(sum((pair - mean) ** 2 for pair in pairs) / (len(pairs) - 1) / len(pairs))
    return {
        "games": games,
        "wins": points.count(1.0),
        "draws": points.count(0.5),
        "losses": points.count(0.0),
        "score": round(mean, 4),
        "standard_error": round(spread, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/connect-four.json")
    parser.add_argument("--games", type=int, default=GAMES)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    pairings = [("tree vs flat", n, ("tree", n, TREE_C), ("flat", n)) for n in FLAT_BUDGETS]
    pairings += [("tree vs random", 100, ("tree", 100, TREE_C), ("random",))]
    pairings += [
        (f"tree vs lookahead {depth}", n, ("tree", n, TREE_C), ("lookahead", depth)) for depth in DEPTHS for n in LOOKAHEAD_BUDGETS
    ]
    pairings += [
        ("c against 1.0", c, ("tree", SWEEP_PLAYOUTS, c), ("tree", SWEEP_PLAYOUTS, TREE_C)) for c in EXPLORATION if c != TREE_C
    ]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for name, setting, a, b in pairings:
            rows.append({"match": name, "setting": setting, **match(a, b, args.games, pool)})
            row = rows[-1]
            print(f"{name:22} {setting!s:>5}  {row['wins']:3} won {row['draws']:3} drawn {row['losses']:3} lost  "
                  f"score {row['score']:.3f} +- {row['standard_error']:.3f}", flush=True)
            Path(args.out).write_text(json.dumps({"games_per_match": args.games, "tree_c": TREE_C, "rows": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
