"""Hand check: a two-state MDP evaluated exactly, then improved three times."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
GAMMA = 0.9

# States: A = 0, B = 1. Actions: A = (wait, invest), B = (harvest, wait).
# Each action is (reward, probability of staying in A, probability of staying in B),
# represented by its next-state distribution; all transitions are deterministic here.
TRANSITIONS = {
    ("A", "wait"): (1.0, {"A": 1.0}),
    ("A", "invest"): (0.0, {"B": 1.0}),
    ("B", "harvest"): (3.0, {"A": 1.0}),
    ("B", "wait"): (0.0, {"B": 1.0}),
}
ACTIONS = {"A": ("wait", "invest"), "B": ("harvest", "wait")}


def evaluate(policy: dict[str, str]) -> np.ndarray:
    """Solve V = r_pi + gamma P_pi V for the two-state chain."""
    order = ("A", "B")
    P = np.zeros((2, 2))
    r = np.zeros(2)
    for i, state in enumerate(order):
        reward, nxt = TRANSITIONS[(state, policy[state])]
        r[i] = reward
        for target, prob in nxt.items():
            P[i, order.index(target)] += prob
    return np.linalg.solve(np.eye(2) - GAMMA * P, r)


def q_values(V: np.ndarray) -> dict[tuple[str, str], float]:
    order = ("A", "B")
    out = {}
    for state in order:
        for action in ACTIONS[state]:
            reward, nxt = TRANSITIONS[(state, action)]
            future = sum(prob * V[order.index(target)] for target, prob in nxt.items())
            out[(state, action)] = reward + GAMMA * future
    return out


def improve(V: np.ndarray, policy: dict[str, str]) -> dict[str, str]:
    q = q_values(V)
    new = dict(policy)
    for state in ("A", "B"):
        best = max(ACTIONS[state], key=lambda action: q[(state, action)])
        if q[(state, best)] > q[(state, policy[state])] + 1e-12:
            new[state] = best
    return new


def main() -> None:
    order = ("A", "B")
    policy = {"A": "wait", "B": "wait"}
    trace = []
    for step in range(4):
        V = evaluate(policy)
        q = q_values(V)
        trace.append({
            "policy": dict(policy),
            "values": {state: round(float(V[i]), 4) for i, state in enumerate(order)},
            "q": {f"{state}:{action}": round(float(value), 4) for (state, action), value in q.items()},
        })
        print("step", step, trace[-1])
        new_policy = improve(V, policy)
        if new_policy == policy:
            break
        policy = new_policy

    V = evaluate({"A": "invest", "B": "harvest"})
    payload = {
        "gamma": GAMMA,
        "states": ["A", "B"],
        "actions": {state: list(actions) for state, actions in ACTIONS.items()},
        "trace": trace,
        "optimal_policy": {"A": "invest", "B": "harvest"},
        "optimal_values": {state: round(float(V[i]), 4) for i, state in enumerate(order)},
        "fractions": {"A": "270/19", "B": "300/19"},
        "q_values": {f"{state}:{action}": round(float(value), 4) for (state, action), value in q_values(V).items()},
        "return_from_A": round(2.7 / (1 - GAMMA**2), 4),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("optimal values", payload["optimal_values"], "Q", payload["q_values"], "return", payload["return_from_A"])
    print("wrote hand.json")


if __name__ == "__main__":
    main()
