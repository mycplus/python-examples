"""Hand check for RL06: one actor-critic step with a two-action actor and a scalar critic."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def one_step(reward: float, value_s: float, value_next: float, gamma: float = 0.9, p_a: float = 0.6, alpha: float = 0.05, beta: float = 0.1, chosen: str = "A") -> dict[str, float]:
    target = round(reward + gamma * value_next, 4)
    delta = round(target - value_s, 4)
    new_value = round(value_s + beta * delta, 4)
    p_b = round(1 - p_a, 4)
    score_a = round(1 - p_a, 4)
    if chosen == "A":
        update_a = round(alpha * delta * score_a, 4)
        update_b = round(alpha * delta * (0 - p_b), 4)
    else:
        update_a = round(alpha * delta * (0 - p_a), 4)
        update_b = round(alpha * delta * (1 - p_b), 4)
    return {"target": target, "delta": delta, "new_value_s": new_value, "chosen": chosen, "chosen_score": score_a if chosen == "A" else round(1 - p_b, 4), "update_chosen_logit": update_a if chosen == "A" else update_b, "update_other_logit": update_b if chosen == "A" else update_a}


def main() -> None:
    nonterminal = one_step(-0.04, 0.10, 0.20)
    terminal = one_step(-0.04, 0.10, 0.0)
    payload = {
        "gamma": 0.9, "p_a": 0.6, "p_b": 0.4, "alpha": 0.05, "beta": 0.1,
        "nonterminal": {"reward": -0.04, "value_s": 0.10, "value_next": 0.20, **nonterminal},
        "terminal": {"reward": -0.04, "value_s": 0.10, "value_next": 0.0, **terminal},
        "actor_scores": {"theta_A_if_A": 0.4, "theta_A_if_B": -0.6, "theta_B_if_A": -0.4, "theta_B_if_B": 0.6},
        "notes": "For chosen A, theta_A gets 1-pA=0.4 and theta_B gets -pB=-0.4. For chosen B, theta_A gets -pA=-0.6 and theta_B gets 1-pB=0.6. Both hand rows choose A, including the terminal row with delta=-0.14.",
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
