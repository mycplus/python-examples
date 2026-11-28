"""Tabular Q-learning on a 4x4 gridworld, over ten seeds.

There is no dataset here: the agent generates its own experience from rewards.
Ten seeds are run so the article can report a spread rather than one path.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SEEDS = 10
SIZE = 4
RESULTS = Path(__file__).resolve().parent / "results"


def train(seed: int) -> dict[str, object]:
    goals = (3, 3)
    holes = {(1, 1), (2, 2)}
    actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    rng = np.random.default_rng(seed)
    q = np.zeros((SIZE, SIZE, len(actions)))
    alpha, gamma, epsilon, episodes = 0.5, 0.9, 0.2, 300

    def step(state, action):
        dr, dc = actions[action]
        nxt = (min(max(state[0] + dr, 0), SIZE - 1), min(max(state[1] + dc, 0), SIZE - 1))
        if nxt == goals:
            return nxt, 1.0, True
        if nxt in holes:
            return nxt, -1.0, True
        return nxt, -0.01, False

    for _ in range(episodes):
        state = (0, 0)
        for _ in range(50):
            if rng.random() < epsilon:
                action = int(rng.integers(len(actions)))
            else:
                action = int(np.argmax(q[state[0], state[1]]))
            nxt, reward, done = step(state, action)
            best_next = 0.0 if done else float(np.max(q[nxt[0], nxt[1]]))
            q[state[0], state[1], action] += alpha * (
                reward + gamma * best_next - q[state[0], state[1], action]
            )
            state = nxt
            if done:
                break

    path, state, reached = [(0, 0)], (0, 0), False
    for _ in range(SIZE * SIZE):
        action = int(np.argmax(q[state[0], state[1]]))
        state, _, done = step(state, action)
        path.append(state)
        if done:
            reached = state == goals
            break
    return {"path": [list(p) for p in path], "steps": len(path) - 1, "reached": reached}


def main() -> None:
    runs = [train(seed) for seed in range(SEEDS)]
    steps = np.array([run["steps"] for run in runs])
    reached = sum(1 for run in runs if run["reached"])
    print("reinforcement learning: tabular Q-learning, no dataset")
    print(f"grid              {SIZE}x{SIZE}, goal (3, 3), holes (1, 1) and (2, 2)")
    print("settings          alpha 0.5, gamma 0.9, epsilon 0.2, 300 episodes")
    print(f"seeds             {SEEDS}")
    print()
    for seed, run in enumerate(runs):
        print(f"seed {seed:>2}  steps to goal {run['steps']}  "
              f"reached {run['reached']}  path {run['path']}")
    print()
    print(f"steps to goal     mean {steps.mean():.2f}   sd {steps.std(ddof=1):.2f}   "
          f"min {steps.min()}   max {steps.max()}")
    print(f"reached the goal  {reached} of {SEEDS} seeds")

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "seeds": SEEDS,
        "steps_mean": float(steps.mean()),
        "steps_sd": float(steps.std(ddof=1)),
        "steps_min": int(steps.min()),
        "steps_max": int(steps.max()),
        "reached": reached,
        "runs": [
            {"steps": int(r["steps"]), "reached": bool(r["reached"]), "path": r["path"]}
            for r in runs
        ],
    }
    out = RESULTS / "reinforcement.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print()
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
