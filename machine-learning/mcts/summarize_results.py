"""Compare Windows and Ubuntu RL07 captures."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main() -> None:
    win = json.loads((RESULTS / "mcts-windows.json").read_text(encoding="utf-8"))
    ubu = json.loads((RESULTS / "mcts-ubuntu.json").read_text(encoding="utf-8"))
    hand_win = json.loads((RESULTS / "hand-windows.json").read_text(encoding="utf-8"))
    hand_ubu = json.loads((RESULTS / "hand-ubuntu.json").read_text(encoding="utf-8"))
    payload = dict(win)
    payload["cross_system"] = {
        "identical": win == ubu and hand_win == hand_ubu,
        "windows": "Windows 11, Python 3.14.6, NumPy 2.4.2",
        "ubuntu": "Ubuntu 24.04.5, Python 3.12.3, NumPy 2.4.2",
    }
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("identical:", payload["cross_system"]["identical"])
    print("800 vs random", win["budgets"]["800"]["random"]["overall"])
    print("800 vs minimax", win["budgets"]["800"]["minimax"]["overall"])


if __name__ == "__main__":
    main()
