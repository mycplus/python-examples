"""Hand check for SUP06: first three SARSA seed returns, their mean and sample SD, plus greedy counts."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    data = json.loads((RESULTS / "seeds.json").read_text(encoding="utf-8"))
    sarsa = data["cliff"]["sarsa"]
    first = [row["training_return"] for row in sarsa[:3]]
    first_mean = float(statistics.mean(first))
    deviations = [round(value - first_mean, 4) for value in first]
    squared = [round(value * value, 4) for value in deviations]
    variance = round(sum(squared) / 2, 4)
    greedy_counts = Counter(row["greedy_return"] for row in sarsa)
    payload = {
        "first_three_seed_training_returns": first,
        "first_three_mean": round(first_mean, 4),
        "first_three_stdev": round(float(statistics.stdev(first)), 4),
        "deviations": deviations,
        "squared_deviations": squared,
        "sum_squared_deviations": round(sum(squared), 4),
        "sample_variance": variance,
        "full_fifty_mean": data["summary"]["cliff"]["sarsa"]["training_return"]["mean"],
        "full_fifty_sd": data["summary"]["cliff"]["sarsa"]["training_return"]["sd"],
        "greedy_return_counts": {str(key): int(value) for key, value in sorted(greedy_counts.items())},
        "greedy_goal_seeds": int(sum(row["greedy_goal"] for row in sarsa)),
        "greedy_fail_seeds": int(len(sarsa) - sum(row["greedy_goal"] for row in sarsa)),
        "training_return_min": min(row["training_return"] for row in sarsa),
        "training_return_max": max(row["training_return"] for row in sarsa),
        "best_greedy_return": max(row["greedy_return"] for row in sarsa),
        "worst_greedy_return": min(row["greedy_return"] for row in sarsa),
        "floor_step_cost": -0.04,
        "floor_slip": 0.2,
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
