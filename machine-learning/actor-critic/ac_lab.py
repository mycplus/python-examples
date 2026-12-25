"""RL06: tabular actor-critic with one-step, four-step and Monte Carlo advantages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import rl_core as core

N_STATES, N_ACTIONS = 25, 4
SEEDS = tuple(range(10))
EPISODES = 2000
ALPHA = 0.05
BETA = 0.1
GAMMA = 0.9
MAX_STEPS = 100
CHECKPOINTS = (500, 1000, 1500, 2000)
HORIZONS = {"one_step": 1, "four_step": 4, "monte_carlo": None}


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def step_env(env, state: int, action: int, rng: np.random.Generator):
    outcomes = env.outcomes(state, action)
    next_states = list(outcomes)
    probabilities = np.array([outcomes[nxt] for nxt in next_states])
    nxt = int(rng.choice(next_states, p=probabilities))
    return nxt, env.transition_reward(nxt)


def exact_policy_values(env, probs: np.ndarray) -> np.ndarray:
    P_pi = np.einsum("sa,asn->sn", probs, env.P)
    r_pi = np.einsum("sa,as->s", probs, env.R)
    return np.linalg.solve(np.eye(env.n) - env.gamma * P_pi, r_pi)


def greedy_summary(env, theta: np.ndarray) -> dict[str, float]:
    probs = softmax(theta)
    policy = probs.argmax(axis=1)
    live = np.array([s for s in range(env.n) if s not in env.terminal])
    _, best = env.optimal()
    P_pi = env.P[policy, np.arange(env.n)]
    r_pi = env.R[policy, np.arange(env.n)]
    values = np.linalg.solve(np.eye(env.n) - env.gamma * P_pi, r_pi)
    inside = P_pi[np.ix_(live, live)]
    goal = np.linalg.solve(np.eye(len(live)) - (1 - 1e-9) * inside, P_pi[live, env.goal_id])[0]
    moves = np.linalg.solve(np.eye(len(live)) - (1 - 1e-9) * inside, np.ones(len(live)))[0]
    match = float(np.mean(best[live, policy[live]] >= best[live].max(axis=1) - 1e-8))
    entropy = float(np.mean(-(probs[live] * np.log(np.clip(probs[live], 1e-12, 1.0))).sum(axis=1)))
    return {
        "value": round(float(values[0]), 4), "goal": round(float(goal), 4), "moves": round(float(moves), 2),
        "match": round(match, 4), "entropy": round(entropy, 4), "max_prob": round(float(probs[live].max(axis=1).mean()), 4),
    }


def critic_error(env, V: np.ndarray, theta: np.ndarray) -> tuple[float, float, float]:
    probs = softmax(theta)
    exact = exact_policy_values(env, probs)
    live = np.array([s for s in range(env.n) if s not in env.terminal])
    return round(float(V[0]), 4), round(float(exact[0]), 4), round(float(np.mean(np.abs(V[live] - exact[live]))), 4)


def train_actor_critic(seed: int, horizon: int | None = 1, episodes: int = EPISODES, alpha: float = ALPHA, beta: float = BETA, gamma: float = GAMMA, checkpoints=CHECKPOINTS, include_probs: bool = False) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    env = core.floor_spec()["env"]
    theta = np.zeros((N_STATES, N_ACTIONS))
    V = np.zeros(N_STATES)
    return_history: list[float] = []
    goal_history: list[bool] = []
    progress: dict[str, dict] = {}
    for episode in range(episodes):
        state = env.idx(env.start)
        trajectory: list[tuple[int, int, float, int]] = []
        for _ in range(MAX_STEPS):
            probs = softmax(theta[state][None])[0]
            action = int(rng.choice(N_ACTIONS, p=probs))
            next_state, reward = step_env(env, state, action, rng)
            trajectory.append((state, action, reward, next_state))
            state = next_state
            if state in env.terminal:
                break
        T = len(trajectory)
        ep_return = 0.0
        running = 0.0
        for t in range(T - 1, -1, -1):
            running = trajectory[t][2] + gamma * running
            if t == 0:
                ep_return = running
        return_history.append(ep_return)
        goal_history.append(bool(T and trajectory[-1][3] == env.goal_id))
        for t, (st, action, _reward, next_state) in enumerate(trajectory):
            if horizon is None:
                target = sum((gamma ** (k - t)) * trajectory[k][2] for k in range(t, T))
            else:
                end = min(t + horizon, T)
                target = sum((gamma ** (k - t)) * trajectory[k][2] for k in range(t, end))
                if end < T:
                    target += (gamma ** (end - t)) * V[trajectory[end][0]]
            delta = target - V[st]
            probs = softmax(theta[st][None])[0]
            V[st] += beta * delta
            theta[st] += alpha * delta * ((np.arange(N_ACTIONS) == action).astype(float) - probs)
        if episode + 1 in checkpoints:
            summary = greedy_summary(env, theta)
            start_v, _exact_start, mae = critic_error(env, V, theta)
            progress[str(episode + 1)] = {"value": summary["value"], "goal": summary["goal"], "critic_mae": mae, "critic_start": start_v}
    final = greedy_summary(env, theta)
    critic_start, exact_start, critic_mae = critic_error(env, V, theta)
    result = {
        "seed": seed,
        "value": final["value"], "goal": final["goal"], "moves": final["moves"], "match": final["match"],
        "entropy": final["entropy"], "max_prob": final["max_prob"],
        "train_return_last100": round(float(np.mean(return_history[-100:])), 4),
        "train_goal_last100": round(float(np.mean(goal_history[-100:])), 4),
        "critic_start": critic_start, "exact_policy_start": exact_start, "critic_mae": critic_mae,
        "progress": progress,
    }
    if include_probs:
        result["probs"] = softmax(theta).round(6).tolist()
    return result


def train_q_reference() -> list[dict[str, object]]:
    floor = core.floor_spec()
    rows = []
    for seed in SEEDS:
        run = core.train(floor, "q_learning", agents=1, episodes=EPISODES, alpha=0.1, gamma=GAMMA, epsilon=(1.0, 0.05, 500), seed=seed, max_steps=MAX_STEPS, checkpoints=CHECKPOINTS)
        summary = core.summarize_floor(floor, run["q"])
        progress = {}
        for checkpoint in CHECKPOINTS:
            snap = core.summarize_floor(floor, run["snapshots"][checkpoint])
            progress[str(checkpoint)] = {"value": snap["value"], "goal": snap["reaches_goal"], "critic_mae": None, "critic_start": None}
        rows.append({
            "seed": seed, "value": summary["value"], "goal": summary["reaches_goal"], "moves": summary["median_moves"], "match": summary["best_actions"],
            "entropy": None, "max_prob": None, "train_return_last100": run["training"]["mean_return_last_200"],
            "train_goal_last100": run["training"]["goal_rate_last_200"], "critic_start": None, "exact_policy_start": None, "critic_mae": None, "progress": progress,
        })
    return rows


def describe(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {"mean": round(float(array.mean()), 4), "sd": round(float(array.std(ddof=1)), 4), "median": round(float(np.median(array)), 4), "min": round(float(array.min()), 4), "max": round(float(array.max()), 4)}


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for metric in ("value", "goal", "match", "entropy", "max_prob", "train_return_last100", "critic_start", "exact_policy_start", "critic_mae"):
        present = [row[metric] for row in rows if row.get(metric) is not None]
        if present:
            out[metric] = describe([float(value) for value in present])
    out["all_seeds"] = len(rows)
    out["seeds_above_95"] = int(sum(float(row["goal"]) > 0.95 for row in rows))
    return out


def paired_rows(left: list[dict[str, object]], right: list[dict[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for metric in ("value", "goal", "match", "critic_mae", "train_return_last100"):
        a, b = [], []
        for lrow, rrow in zip(left, right):
            if lrow.get(metric) is None or rrow.get(metric) is None:
                continue
            a.append(float(lrow[metric]))
            b.append(float(rrow[metric]))
        diff = np.array(a) - np.array(b)
        out[metric] = {"mean_diff": round(float(diff.mean()), 4), "left_wins": int((diff > 0).sum()), "right_wins": int((diff < 0).sum()), "ties": int((diff == 0).sum())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/ac.json")
    args = parser.parse_args()
    runs = {name: [train_actor_critic(seed, horizon=horizon) for seed in SEEDS] for name, horizon in HORIZONS.items()}
    q_reference = train_q_reference()
    payload = {
        "settings": {
            "floor": "RL02 5x5: start (0,0), goal (4,4), traps (1,2),(2,2), step -0.04, slip 0.2, gamma 0.9",
            "seeds": list(SEEDS), "episodes": EPISODES, "alpha": ALPHA, "beta": BETA, "gamma": GAMMA, "max_steps": MAX_STEPS,
            "horizons": {"one_step": 1, "four_step": 4, "monte_carlo": "full return to episode end, no bootstrap"},
            "actor": "tabular softmax, 25 states x 4 actions, zero logits",
            "critic": "tabular state values, zero init, updated by beta * advantage",
            "checkpoints": list(CHECKPOINTS), "q_reference": "tabular Q-learning, alpha 0.1, gamma 0.9, epsilon 1.0 to 0.05 over 500, 2000 episodes, 10 seeds",
            "exact_value": 0.102, "exact_goal": 0.9767,
            "note": "n-step target is the sum of rewards to t+n plus gamma^n V(s_(t+n)); at the episode end no bootstrap. Monte Carlo target is the full reward-to-go. Actor and critic both use the same advantage.",
        },
        "runs": runs,
        "q_reference": q_reference,
        "summary": {name: summarize(rows) for name, rows in runs.items()} | {"q_reference": summarize(q_reference)},
        "paired": {
            "one_step_minus_four_step": paired_rows(runs["one_step"], runs["four_step"]),
            "one_step_minus_monte_carlo": paired_rows(runs["one_step"], runs["monte_carlo"]),
            "four_step_minus_monte_carlo": paired_rows(runs["four_step"], runs["monte_carlo"]),
        },
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for name, summary in payload["summary"].items():
        print(name, "value", summary["value"], "goal", summary["goal"], "match", summary["match"], "mae", summary.get("critic_mae"), "entropy", summary.get("entropy"))
    for name, paired in payload["paired"].items():
        print("paired", name, {metric: (row["mean_diff"], row["left_wins"], row["right_wins"], row["ties"]) for metric, row in paired.items() if metric in ("value", "goal", "match", "critic_mae")})


if __name__ == "__main__":
    main()
