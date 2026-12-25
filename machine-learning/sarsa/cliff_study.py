"""What SARSA learns on the cliff: the exact best route for each level of exploration, and 500 agents per setting."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from sarsa_lab import cliff_spec

RESULTS = Path(__file__).resolve().parent / "results"
SPEC = cliff_spec()
NEXT, FALL, START, GOAL, N = SPEC["next"][:, :, 0], SPEC["cliff_next"], SPEC["start"], SPEC["goal"], SPEC["n"]
REWARD = np.where(FALL, -100.0, -1.0)
AGENTS = 500


def best_values(explore: float) -> np.ndarray:
    """Exact action values of the best policy that still makes a random move with chance `explore`."""
    v = np.zeros(N)
    while True:
        q = REWARD + v[NEXT]
        new = (1 - explore) * q.max(axis=1) + explore * q.mean(axis=1)
        new[GOAL] = 0.0
        if np.abs(new - v).max() < 1e-10:
            return q
        v = new


def expected_score(policy: np.ndarray, explore: float) -> float:
    """Exact average score from the start when the policy is followed with some random moves."""
    move, reward = np.zeros((N, N)), np.zeros(N)
    for s in range(N):
        for a in range(4):
            p = explore / 4 + (1 - explore) * (a == policy[s])
            move[s, NEXT[s, a]] += p
            reward[s] += p * REWARD[s, a]
    move[:, GOAL] = 0.0
    reward[GOAL] = 0.0
    return float(np.linalg.solve(np.eye(N) - move, reward)[START])


def route(policy: np.ndarray, limit: int = 100) -> list[int] | None:
    """Squares visited without random moves, or None if the goal is not reached."""
    s, cells = START, [START]
    for _ in range(limit):
        if FALL[s, policy[s]]:
            return None
        s = int(NEXT[s, policy[s]])
        cells.append(s)
        if s == GOAL:
            return cells
    return None


def standing_still(policy: np.ndarray) -> bool:
    """Does the agent end up walking against the outer wall, so that it stays on one square?"""
    s = START
    for _ in range(N):
        s = int(NEXT[s, policy[s]])
    return bool(NEXT[s, policy[s]] == s)


def train(method: str, episodes: int = 500, alpha: float = 0.5, explore: float = 0.1, fade: bool = False, agents: int = AGENTS, seed: int = 0, limit: int = 1000):
    """Agents side by side. fade=True lowers exploration to zero in a straight line."""
    rng = np.random.default_rng(seed)
    q = np.zeros((agents, N, 4))
    who = np.arange(agents)
    falls, score = np.zeros((agents, episodes)), np.zeros((agents, episodes))
    episode, moves, state = np.zeros(agents, int), np.zeros(agents, int), np.full(agents, START)

    def chance(ids):
        return explore * (1 - episode[ids] / episodes) if fade else np.full(len(ids), explore)

    def choose(ids, s):
        rows = q[ids, s]
        best = np.where(rows == rows.max(axis=1, keepdims=True), rng.random(rows.shape), -1.0).argmax(axis=1)
        return np.where(rng.random(len(ids)) < chance(ids), rng.integers(0, 4, len(ids)), best)

    action = choose(who, state)
    while len(who):
        s, a = state[who], action[who]
        after, reward, end = NEXT[s, a], REWARD[s, a], NEXT[s, a] == GOAL
        if method == "q-learning":
            ahead = q[who, after].max(axis=1)
        elif method == "expected sarsa":
            e = chance(who)
            ahead = (1 - e) * q[who, after].max(axis=1) + e * q[who, after].mean(axis=1)
        else:
            follow = choose(who, after)
            ahead = q[who, after, follow]
        q[who, s, a] += alpha * (reward + np.where(end, 0.0, ahead) - q[who, s, a])
        falls[who, episode[who]] += FALL[s, a]
        score[who, episode[who]] += reward
        state[who] = after
        moves[who] += 1
        action[who] = follow if method == "sarsa" else choose(who, after)
        done = who[end | (moves[who] >= limit)]
        if len(done):
            episode[done] += 1
            state[done], moves[done] = START, 0
            who = who[episode[who] < episodes]
            again = done[episode[done] < episodes]
            action[again] = choose(again, state[again])
    return q, falls, score


def describe(method: str, **settings) -> dict:
    q, falls, score = train(method, **settings)
    policies = q.argmax(axis=2)
    routes = [route(p) for p in policies]
    top = Counter("no route" if r is None else ("edge", "one row up", "top")[2 - min(c // 12 for c in r)] for r in routes)
    tenth = [expected_score(p, 0.1) for p in policies]
    return {
        "reaches the goal without random moves": sum(r is not None for r in routes),
        "routes": dict(sorted(top.items(), key=lambda kv: -kv[1])),
        "no route because it walks against the wall": sum(r is None and standing_still(p) for r, p in zip(routes, policies)),
        "typical moves": float(np.median([len(r) - 1 for r in routes if r])),
        "falls per agent, all training": round(float(falls.sum(axis=1).mean()), 1),
        "score per episode, last 100": round(float(score[:, -100:].mean()), 1),
        "median exact score with 10 percent random moves": round(float(np.median(tenth)), 1),
        "median score of the agents with no route, 10 percent random moves": round(float(np.median([t for t, r in zip(tenth, routes) if r is None])), 1) if None in routes else None,
    }


def exact_routes() -> dict:
    edge = best_values(0.0).argmax(axis=1)
    out = {}
    for explore in (0.0, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3):
        policy = best_values(explore).argmax(axis=1)
        cells = route(policy)
        out[str(explore)] = {"moves": len(cells) - 1, "highest row": min(c // 12 for c in cells), "score": round(expected_score(policy, explore), 1), "score of the edge route": round(expected_score(edge, explore), 1)}
    return out


SETTINGS = {
    "q-learning": {"method": "q-learning"},
    "sarsa": {"method": "sarsa"},
    "expected sarsa": {"method": "expected sarsa"},
    "sarsa, 5000 episodes": {"method": "sarsa", "episodes": 5000},
    "sarsa, alpha 0.1, 5000 episodes": {"method": "sarsa", "alpha": 0.1, "episodes": 5000},
    "expected sarsa, 5000 episodes": {"method": "expected sarsa", "episodes": 5000},
    "sarsa, alpha 0.1, fading exploration, 5000 episodes": {"method": "sarsa", "alpha": 0.1, "fade": True, "episodes": 5000},
    "q-learning, fading exploration": {"method": "q-learning", "fade": True},
}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    out = {"exact": exact_routes(), "agents": {name: describe(**s) for name, s in SETTINGS.items()}}
    (RESULTS / "cliff_study.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for part, rows in out.items():
        print("==", part)
        for name, row in rows.items():
            print(f"  {name}: {row}")


if __name__ == "__main__":
    main()
