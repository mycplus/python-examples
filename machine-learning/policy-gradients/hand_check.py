"""Hand check for RL05: a one-context, two-action bandit, exact gradient and estimator variance."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    p_a, p_b = 0.6, 0.4
    q_a, q_b = 0.8, 0.0
    j = p_a * q_a + p_b * q_b
    exact_gradient = round(p_a * (1 - p_a) * (q_a - q_b), 6)
    rows = []
    for name, baseline in (("none", 0.0), ("optimal_constant", j)):
        estimates = []
        detail = []
        for action, prob, reward_prob, reward in (("A", p_a, q_a, 1.0), ("B", p_b, 0.0, 0.0)):
            score = (1.0 if action == "A" else 0.0) - p_a
            if reward_prob > 0:
                estimates.append((prob * reward_prob, (reward - baseline) * score))
                detail.append(round((reward - baseline) * score, 4))
            if reward_prob < 1:
                estimates.append((prob * (1 - reward_prob), (0.0 - baseline) * score))
                detail.append(round((0.0 - baseline) * score, 4))
        mean = sum(weight * value for weight, value in estimates)
        second = sum(weight * value * value for weight, value in estimates)
        variance = second - mean * mean
        rows.append({"baseline": name, "baseline_value": round(baseline, 4), "estimates_A1_A0_B0": detail, "mean": round(mean, 6), "second_moment": round(second, 6), "variance": round(variance, 6)})
    no_base = rows[0]
    with_base = rows[1]
    payload = {
        "p_a": p_a, "p_b": p_b, "q_a": q_a, "q_b": q_b,
        "expected_reward": round(j, 4), "exact_gradient": exact_gradient,
        "action_terminal_scores": {"A": round(1 - p_a, 4), "B": round(0 - p_a, 4)},
        "estimates": rows,
        "variance_ratio": round(no_base["variance"] / with_base["variance"], 4),
        "variance_reduction_percent": round(100 * (no_base["variance"] - with_base["variance"]) / no_base["variance"], 2),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
