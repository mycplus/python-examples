"""Hand check for RL03: SARSA uses the actual next action; Q-learning uses the maximum."""

from __future__ import annotations

import json
from pathlib import Path

from sarsa_lab import q_learning_update, sarsa_update

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    alpha, gamma = 0.5, 0.9
    current, reward = 0.0, -1.0
    up_target = reward + gamma * 1.0
    down_target = reward + gamma * 2.0
    payload = {
        "alpha": alpha,
        "gamma": gamma,
        "current": current,
        "reward": reward,
        "next_values": {"up": 1.0, "down": 2.0},
        "sarsa_up": {"target": round(up_target, 4), "new_q": round(sarsa_update(current, reward, 1.0, alpha, gamma), 4)},
        "sarsa_down": {"target": round(down_target, 4), "new_q": round(sarsa_update(current, reward, 2.0, alpha, gamma), 4)},
        "q_learning_max": {"target": round(down_target, 4), "new_q": round(q_learning_update(current, reward, 2.0, alpha, gamma), 4)},
        "terminal": {"reward": 1.0, "target": 1.0, "new_q": round(sarsa_update(0.0, 1.0, 0.0, alpha, 0.0), 4)},
        "first_floor_step": {"current": 0.0, "reward": -0.04, "next_value": 0.0, "new_q": round(sarsa_update(0.0, -0.04, 0.0, 0.1, 0.9), 4)},
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
