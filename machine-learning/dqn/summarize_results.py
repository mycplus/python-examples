"""Compare Windows and Ubuntu RL04 captures."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main() -> None:
    win = json.loads((RESULTS / "dqn-windows.json").read_text(encoding="utf-8"))
    ubu = json.loads((RESULTS / "dqn-ubuntu.json").read_text(encoding="utf-8"))
    hand_win = json.loads((RESULTS / "hand-windows.json").read_text(encoding="utf-8"))
    hand_ubu = json.loads((RESULTS / "hand-ubuntu.json").read_text(encoding="utf-8"))
    derived_win = json.loads((RESULTS / "derived-windows.json").read_text(encoding="utf-8"))
    derived_ubu = json.loads((RESULTS / "derived-ubuntu.json").read_text(encoding="utf-8"))
    payload = dict(win)
    payload["cross_system"] = {
        "identical": win == ubu and hand_win == hand_ubu and derived_win == derived_ubu,
        "windows": "Windows 11, Python 3.14.6, torch 2.15.0+cpu",
        "ubuntu": "Ubuntu 24.04.5, Python 3.12.3, torch 2.15.0+cpu",
    }
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("identical:", payload["cross_system"]["identical"])
    print("DQN value", win["summary"]["dqn_full"]["value"]["mean"], "success", win["summary"]["dqn_full"]["reaches_goal"]["mean"])
    print("Q-table value", win["summary"]["tabular"]["value"]["mean"], "success", win["summary"]["tabular"]["reaches_goal"]["mean"])


if __name__ == "__main__":
    main()
