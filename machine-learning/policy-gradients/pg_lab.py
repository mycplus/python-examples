"""RL05: policy gradients with a tabular softmax REINFORCE agent, baselines and a variance check."""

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
GAMMA = 0.9
BASELINE_BETA = 0.05
MAX_STEPS = 100
CHECKPOINTS = (500, 1000, 1500, 2000)

# Controlled two-context bandit: contexts uniform, two actions, rewards deterministic given action.
BANDIT_PROBS_A = (0.7, 0.3)
BANDIT_REWARDS = ((0.9, 0.1), (0.2, 0.8))
BANDIT_SAMPLES = 20000
BANDIT_SEED = 20261225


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


def evaluate_policy(env, logits: np.ndarray) -> dict[str, float]:
    probs = softmax(logits)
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
        "value": round(float(values[0]), 4),
        "goal": round(float(goal), 4),
        "moves": round(float(moves), 2),
        "match": round(match, 4),
        "entropy": round(entropy, 4),
        "max_prob": round(float(probs[live].max(axis=1).mean()), 4),
    }


def train_reinforce(seed: int, baseline: str = "none", episodes: int = EPISODES, alpha: float = ALPHA, gamma: float = GAMMA, beta: float = BASELINE_BETA, checkpoints=CHECKPOINTS, include_probs: bool = False) -> dict[str, object]:
    if baseline not in ("none", "constant", "state"):
        raise ValueError("unknown baseline")
    rng = np.random.default_rng(seed)
    env = core.floor_spec()["env"]
    logits = np.zeros((N_STATES, N_ACTIONS))
    state_values = np.zeros(N_STATES)
    return_history: list[float] = []
    progress: dict[str, float] = {}
    last_goal = 0
    goal_history: list[bool] = []
    for episode in range(episodes):
        state = env.idx(env.start)
        trajectory: list[tuple[int, int, float]] = []
        for _ in range(MAX_STEPS):
            probs = softmax(logits[state][None])[0]
            action = int(rng.choice(N_ACTIONS, p=probs))
            next_state, reward = step_env(env, state, action, rng)
            trajectory.append((state, action, reward))
            state = next_state
            if state in env.terminal:
                break
        returns = np.zeros(len(trajectory))
        running = 0.0
        for step in range(len(trajectory) - 1, -1, -1):
            running = trajectory[step][2] + gamma * running
            returns[step] = running
        episode_return = float(returns[0]) if len(returns) else 0.0
        if baseline == "constant":
            b = float(np.mean(return_history[-100:])) if return_history else 0.0
        else:
            b = 0.0
        for step, (st, action, _reward) in enumerate(trajectory):
            probs = softmax(logits[st][None])[0]
            baseline_value = state_values[st] if baseline == "state" else b
            advantage = returns[step] - baseline_value
            gradient = (np.arange(N_ACTIONS) == action).astype(float) - probs
            logits[st] += alpha * advantage * gradient
            if baseline == "state":
                state_values[st] += beta * (returns[step] - state_values[st])
        return_history.append(episode_return)
        reached = state == env.goal_id
        goal_history.append(reached)
        if reached:
            last_goal += 1
        if episode + 1 in checkpoints:
            summary = evaluate_policy(env, logits)
            progress[str(episode + 1)] = {"value": summary["value"], "goal": summary["goal"]}
    final = evaluate_policy(env, logits)
    result = {
        "seed": seed,
        "baseline": baseline,
        "value": final["value"],
        "goal": final["goal"],
        "moves": final["moves"],
        "match": final["match"],
        "entropy": final["entropy"],
        "max_prob": final["max_prob"],
        "train_return_last100": round(float(np.mean(return_history[-100:])), 4),
        "train_goal_last100": round(float(np.mean(goal_history[-100:])), 4),
        "progress": progress,
    }
    if include_probs:
        result["probs"] = softmax(logits).round(6).tolist()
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
            progress[str(checkpoint)] = {"value": snap["value"], "goal": snap["reaches_goal"]}
        rows.append({
            "seed": seed, "value": summary["value"], "goal": summary["reaches_goal"], "moves": summary["median_moves"], "match": summary["best_actions"],
            "entropy": None, "max_prob": None, "train_return_last100": run["training"]["mean_return_last_200"],
            "train_goal_last100": run["training"]["goal_rate_last_200"], "progress": progress,
        })
    return rows


def bandit_exact() -> dict[str, object]:
    probabilities = np.array(BANDIT_PROBS_A)
    rewards = np.array(BANDIT_REWARDS)
    expected = (probabilities * rewards[:, 0] + (1 - probabilities) * rewards[:, 1])
    # Contexts are uniform, so the gradient of the average reward carries a factor of one half.
    gradient = probabilities * (1 - probabilities) * (rewards[:, 0] - rewards[:, 1]) * 0.5
    return {
        "p_a": [float(v) for v in probabilities],
        "rewards": [[float(v) for v in row] for row in rewards],
        "context_values": [round(float(v), 6) for v in expected],
        "average_value": round(float(expected.mean()), 6),
        "gradient": [round(float(v), 6) for v in gradient],
        "mean_gradient": round(float(gradient.mean()), 6),
    }


def bandit_variance() -> dict[str, object]:
    exact = bandit_exact()
    values = np.array(exact["context_values"])
    constant = float(exact["average_value"])
    gradient = np.array(exact["gradient"])
    p_a = np.array(BANDIT_PROBS_A)
    rng = np.random.default_rng(BANDIT_SEED)
    out: dict[str, object] = {"samples": BANDIT_SAMPLES, "exact": exact, "rows": []}
    contexts = rng.integers(0, 2, size=BANDIT_SAMPLES)
    actions = (rng.random(size=BANDIT_SAMPLES) >= p_a[contexts]).astype(int)
    rewards = np.array(BANDIT_REWARDS)[contexts, actions]
    for name in ("none", "constant", "state"):
        if name == "none":
            baseline = np.zeros(BANDIT_SAMPLES)
        elif name == "constant":
            baseline = np.full(BANDIT_SAMPLES, constant)
        else:
            baseline = values[contexts]
        estimates = np.zeros((BANDIT_SAMPLES, 2))
        estimates[np.arange(BANDIT_SAMPLES), contexts] = (rewards - baseline) * ((actions == 0).astype(float) - p_a[contexts])
        mean = estimates.mean(axis=0)
        mse = float(np.mean(np.sum((estimates - gradient) ** 2, axis=1)))
        bias = float(np.linalg.norm(mean - gradient))
        out["rows"].append({"baseline": name, "mean": [round(float(v), 6) for v in mean], "mse": round(mse, 6), "bias_norm": round(bias, 6)})
    base_mse = out["rows"][0]["mse"]
    for row in out["rows"]:
        row["mse_vs_none"] = round(base_mse / row["mse"], 4) if row["mse"] else None
    return out


def describe(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {"mean": round(float(array.mean()), 4), "sd": round(float(array.std(ddof=1)), 4), "median": round(float(np.median(array)), 4), "min": round(float(array.min()), 4), "max": round(float(array.max()), 4)}


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for metric in ("value", "goal", "match", "entropy", "max_prob", "train_return_last100"):
        values = [row[metric] for row in rows if row.get(metric) is not None]
        if values:
            out[metric] = describe([float(value) for value in values])
    out["all_seeds"] = len(rows)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/pg.json")
    args = parser.parse_args()
    baseline_runs = {}
    for baseline in ("none", "constant", "state"):
        baseline_runs[baseline] = [train_reinforce(seed, baseline=baseline) for seed in SEEDS]
    q_reference = train_q_reference()
    payload = {
        "settings": {
            "floor": "RL02 5x5: start (0,0), goal (4,4), traps (1,2),(2,2), step -0.04, slip 0.2, gamma 0.9",
            "seeds": list(SEEDS), "episodes": EPISODES, "alpha": ALPHA, "gamma": GAMMA, "max_steps": MAX_STEPS,
            "baselines": ["none", "constant", "state"], "state_baseline_beta": BASELINE_BETA, "constant_baseline_window": 100,
            "checkpoints": list(CHECKPOINTS), "policy": "tabular softmax, 25 states x 4 actions, argmax for greedy evaluation",
            "bandit_probs_a": list(BANDIT_PROBS_A), "bandit_rewards": [list(row) for row in BANDIT_REWARDS],
            "bandit_samples": BANDIT_SAMPLES, "bandit_seed": BANDIT_SEED,
            "q_reference": "tabular Q-learning, alpha 0.1, gamma 0.9, epsilon 1.0 to 0.05 over 500, 2000 episodes, 10 seeds",
            "exact_value": 0.102, "exact_goal": 0.9767,
        },
        "runs": baseline_runs,
        "q_reference": q_reference,
        "summary": {name: summarize(rows) for name, rows in baseline_runs.items()} | {"q_reference": summarize(q_reference)},
        "bandit": bandit_variance(),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for name, summary in payload["summary"].items():
        print(name, "value", summary["value"], "goal", summary["goal"], "match", summary.get("match"), "entropy", summary.get("entropy"), "train_return", summary["train_return_last100"])
    print("bandit", json.dumps(payload["bandit"]["rows"], indent=1))


if __name__ == "__main__":
    main()
