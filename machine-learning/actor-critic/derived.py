"""Derived aggregates for RL06: checkpoint means and spans used in the article."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CHECKS = ("500", "1000", "1500", "2000")
NAMES = ("one_step", "four_step", "monte_carlo", "q_reference")


def rows_for(data: dict, name: str) -> list[dict]:
    return data["runs"][name] if name in data["runs"] else data["q_reference"]


def main() -> None:
    data = json.loads((RESULTS / "ac.json").read_text(encoding="utf-8"))
    payload: dict[str, object] = {"checkpoint_mean": {}, "spans": {}}
    for name in NAMES:
        rows = rows_for(data, name)
        payload["checkpoint_mean"][name] = {}
        for cp in CHECKS:
            entry = {
                "value": round(statistics.mean(row["progress"][cp]["value"] for row in rows), 4),
                "goal": round(statistics.mean(row["progress"][cp]["goal"] for row in rows), 4),
            }
            if name != "q_reference":
                entry["critic_mae"] = round(statistics.mean(row["progress"][cp]["critic_mae"] for row in rows), 4)
            payload["checkpoint_mean"][name][cp] = entry
    summary = data["summary"]
    ac_value = [summary[name]["value"]["mean"] for name in ("one_step", "four_step", "monte_carlo")]
    ac_success = [summary[name]["goal"]["mean"] for name in ("one_step", "four_step", "monte_carlo")]
    q_value = summary["q_reference"]["value"]["mean"]
    q_success = summary["q_reference"]["goal"]["mean"]
    payload["spans"] = {
        "actor_critic_value_span": round(max(ac_value) - min(ac_value), 4),
        "actor_critic_success_span": round(max(ac_success) - min(ac_success), 4),
        "q_value_gap_min": round(min(ac_value) - q_value, 4),
        "q_value_gap_max": round(max(ac_value) - q_value, 4),
        "q_success_gap_min": round(q_success - max(ac_success), 4),
        "q_success_gap_max": round(q_success - min(ac_success), 4),
    }
    (RESULTS / "derived.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
