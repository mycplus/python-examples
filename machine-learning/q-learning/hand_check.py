"""Hand check: Q* and three Q-learning updates in a risky-versus-safe two-state MDP."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
GAMMA = 0.9
ALPHA = 0.5

# State A is the start; state G is terminal.
# safe: reward 0, to G. risky: reward 1, 50 percent to G and 50 percent stay in A.
Q_RISKY = 1.0 / (1.0 - GAMMA * 0.5)


def main() -> None:
    updates = []
    q = 0.0
    for sample in range(1, 4):
        reward = 1.0
        next_max = q  # the agent stayed in A, and A's best Q is the risky action's current Q
        target = reward + GAMMA * next_max
        td_error = target - q
        new_q = q + ALPHA * td_error
        updates.append({"sample": sample, "old_q": round(q, 4), "reward": reward, "next_max": round(next_max, 4), "target": round(target, 4), "td_error": round(td_error, 4), "new_q": round(new_q, 4)})
        q = new_q
    payload = {
        "gamma": GAMMA,
        "alpha": ALPHA,
        "q_safe": 0.0,
        "q_risky": round(Q_RISKY, 4),
        "bellman_check": round(1.0 + GAMMA * 0.5 * Q_RISKY, 4),
        "updates": updates,
        "note": "safe gives reward 0 and goes to G; risky gives reward 1 and goes to G with probability 0.5 or stays in A with probability 0.5",
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
