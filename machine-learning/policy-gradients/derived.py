"""Derived aggregates for RL05: checkpoint means and per-baseline paired differences."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CHECKS = ("500", "1000", "1500", "2000")


def mean(rows: list[dict], key: str) -> float:
    return round(statistics.mean(float(row[key]) for row in rows), 4)


def main() -> None:
    data = json.loads((RESULTS / "pg.json").read_text(encoding="utf-8"))
    runs = data["runs"]
    payload: dict[str, object] = {"checkpoint_mean": {}, "paired": {}}
    for name in ("none", "constant", "state"):
        rows = runs[name]
        payload["checkpoint_mean"][name] = {cp: {"value": round(statistics.mean(row["progress"][cp]["value"] for row in rows), 4), "goal": round(statistics.mean(row["progress"][cp]["goal"] for row in rows), 4)} for cp in CHECKS}
    payload["checkpoint_mean"]["q_reference"] = {cp: {"value": round(statistics.mean(row["progress"][cp]["value"] for row in data["q_reference"]), 4), "goal": round(statistics.mean(row["progress"][cp]["goal"] for row in data["q_reference"]), 4)} for cp in CHECKS}
    for left, right in (("constant", "none"), ("state", "none")):
        a = runs[left]
        b = runs[right]
        payload["paired"][f"{left}_minus_{right}"] = {}
        for metric in ("value", "goal", "match", "entropy"):
            diff = [float(row[metric]) - float(other[metric]) for row, other in zip(a, b)]
            payload["paired"][f"{left}_minus_{right}"][metric] = {
                "mean_diff": round(statistics.mean(diff), 4),
                "left_wins": sum(value > 0 for value in diff),
                "right_wins": sum(value < 0 for value in diff),
                "ties": sum(value == 0 for value in diff),
            }
    (RESULTS / "derived.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
