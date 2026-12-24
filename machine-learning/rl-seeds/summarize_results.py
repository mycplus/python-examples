"""Compare Windows and Ubuntu SUP06 captures."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main() -> None:
    win = json.loads((RESULTS / "seeds-windows.json").read_text(encoding="utf-8"))
    ubu = json.loads((RESULTS / "seeds-ubuntu.json").read_text(encoding="utf-8"))
    payload = dict(win)
    payload["cross_system"] = {"identical": win == ubu, "windows": "Windows 11, Python 3.14.6", "ubuntu": "Ubuntu 24.04.5, Python 3.12.3"}
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("identical:", payload["cross_system"]["identical"])
    print("cliff sarsa goal", win["summary"]["cliff"]["sarsa"]["greedy_goal"]["count"], "of 50")
    print("floor value", win["summary"]["floor_q"]["value"])


if __name__ == "__main__":
    main()
