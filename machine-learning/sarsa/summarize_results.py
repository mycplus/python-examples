"""Compare Windows and Ubuntu RL03 captures."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main() -> None:
    win = json.loads((RESULTS / "sarsa-windows.json").read_text(encoding="utf-8"))
    ubu = json.loads((RESULTS / "sarsa-ubuntu.json").read_text(encoding="utf-8"))
    payload = dict(win)
    payload["cross_system"] = {"identical": win == ubu, "windows": "Windows 11, Python 3.14.6", "ubuntu": "Ubuntu 24.04.5, Python 3.12.3"}
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("identical:", payload["cross_system"]["identical"])
    for section in ("floor", "cliff"):
        for name in ("sarsa", "q_learning"):
            print(section, name, payload[section][name]["final"], payload[section][name]["training"])


if __name__ == "__main__":
    main()
