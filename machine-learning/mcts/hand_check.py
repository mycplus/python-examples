"""Hand checks for RL07: UCT child selection and backpropagation signs on a winning line."""

from __future__ import annotations

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    c = 1.4
    root_visits = 10
    children = [("A", 5, 3.0, 3), ("B", 4, 3.0, 3), ("C", 1, 0.0, 0)]
    rows = []
    for name, visits, value, wins in children:
        q = value / visits
        exploration = c * math.sqrt(math.log(root_visits) / visits)
        rows.append({"child": name, "visits": visits, "value": value, "wins": wins, "q": round(q, 4), "exploration": round(exploration, 4), "uct": round(q + exploration, 4)})
    selected = max(rows, key=lambda row: row["uct"])["child"]
    # Root X moves; O moves; X wins on the third move. Nodes along the path, root first.
    path = [
        {"node": "root", "to_move": "X", "reward_added": -1, "reason": "player who moved before root is O; root value is not used for selection"},
        {"node": "after X's first move", "to_move": "O", "reward_added": 1, "reason": "X moved into this node and X won"},
        {"node": "after O's reply", "to_move": "X", "reward_added": -1, "reason": "O moved into this node and O lost"},
        {"node": "after X's winning move (terminal)", "to_move": "O", "reward_added": 1, "reason": "X just moved and won"},
    ]
    payload = {
        "c": c,
        "ln_root_visits": round(math.log(root_visits), 6),
        "uct_children": rows,
        "uct_selected": selected,
        "backprop": {"root_player": "X", "result": "X wins", "path_root_to_terminal": path},
        "draw_backprop": "if the terminal result is a draw, reward_added is 0 on every node of the path",
        "notes": "UCT score = value/visits + c * sqrt(ln(parent visits)/visits). Child value is the total reward for the player who moved into that child; at the root the children's values are rewards for the root player. Root X to move: nodes after X's moves have to_move O and receive +1 when X wins; nodes after O's moves have to_move X and receive -1.",
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
