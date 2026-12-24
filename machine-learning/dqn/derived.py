"""Derived aggregates used in the RL04 article: mean checkpoint values and matched-subset means."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CHECKS = ("200", "400", "600", "800")


def mean(rows: list[dict], key: str) -> float:
    return round(statistics.mean(float(row[key]) for row in rows), 4)


def main() -> None:
    data = json.loads((RESULTS / "dqn.json").read_text(encoding="utf-8"))
    payload: dict[str, object] = {"progress_mean": {}, "matched_full": {}}
    for name in ("full", "tabular"):
        rows = data[name]
        payload["progress_mean"][name] = {
            checkpoint: {
                "value": mean([row["progress"][checkpoint] for row in rows], "value"),
                "reaches_goal": mean([row["progress"][checkpoint] for row in rows], "reaches_goal"),
            }
            for checkpoint in CHECKS
        }
    for count in (3, 5):
        rows = data["full"][:count]
        payload["matched_full"][str(count)] = {
            metric: mean(rows, metric) for metric in ("value", "reaches_goal", "best_actions", "late_return", "late_goal")
        }
    (RESULTS / "derived.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
