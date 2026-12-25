"""RL03: SARSA and Q-learning on RL02's 5x5 floor and a 4x12 cliff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = ["^", ">", "v", "<"]
AGENTS = 500
FLOOR_EPISODES = 2000
CLIFF_EPISODES = 500
FLOOR_CHECKPOINTS = (50, 100, 250, 500, 1000, 2000)
CLIFF_CHECKPOINTS = (50, 100, 250, 500)


class GridWorld:
    """RL02's 5x5 stochastic floor: start (0,0), goal (4,4), traps (1,2) and (2,2)."""

    def __init__(self, rows=5, cols=5, start=(0, 0), goal=(4, 4), traps=((1, 2), (2, 2)), step_cost=-0.04, slip=0.2, gamma=0.9):
        self.rows, self.cols = rows, cols
        self.start, self.goal = start, tuple(goal)
        self.traps = {tuple(t) for t in traps}
        self.step_cost, self.slip, self.gamma = step_cost, slip, gamma
        self.n = rows * cols
        self.goal_id = self.idx(self.goal)
        self.trap_ids = {self.idx(t) for t in self.traps}
        self.terminal = {self.goal_id} | self.trap_ids
        self.P = np.zeros((4, self.n, self.n))
        self.R = np.zeros((4, self.n))
        for s in range(self.n):
            for a in range(4):
                if s in self.terminal:
                    self.P[a, s, s] = 1.0
                    continue
                for ns, prob in self.outcomes(s, a).items():
                    self.P[a, s, ns] += prob
                    self.R[a, s] += prob * self.transition_reward(ns)

    def idx(self, cell):
        return cell[0] * self.cols + cell[1]

    def cell(self, s):
        return divmod(s, self.cols)

    def outcomes(self, s, a):
        r, c = self.cell(s)
        perpendicular = {0: (1, 3), 1: (0, 2), 2: (1, 3), 3: (0, 2)}[a]
        choices = [(a, 1.0)] if self.slip == 0 else [(a, 1.0 - self.slip), (perpendicular[0], self.slip / 2), (perpendicular[1], self.slip / 2)]
        out = {}
        for act, prob in choices:
            dr, dc = ACTIONS[act]
            nr, nc = r + dr, c + dc
            ns = self.idx((nr, nc)) if 0 <= nr < self.rows and 0 <= nc < self.cols else s
            out[ns] = out.get(ns, 0.0) + prob
        return out

    def transition_reward(self, ns):
        reward = self.step_cost
        if ns == self.goal_id:
            reward += 1.0
        if ns in self.trap_ids:
            reward -= 1.0
        return reward

    def evaluate(self, policy):
        Ppi = np.zeros((self.n, self.n))
        rpi = np.zeros(self.n)
        for s in range(self.n):
            a = int(policy[s])
            Ppi[s] = self.P[a, s]
            rpi[s] = self.R[a, s]
        return np.linalg.solve(np.eye(self.n) - self.gamma * Ppi, rpi)

    def optimal(self):
        V = np.zeros(self.n)
        for _ in range(10000):
            Vnew = (self.R + self.gamma * np.einsum("asn,n->as", self.P, V)).max(axis=0)
            if np.max(np.abs(Vnew - V)) < 1e-12:
                V = Vnew
                break
            V = Vnew
        Q = (self.R + self.gamma * np.einsum("asn,n->as", self.P, V)).T
        return V, Q

    def path(self, policy, max_steps=100):
        s = self.idx(self.start)
        path = [self.cell(s)]
        for _ in range(max_steps):
            if s in self.terminal:
                break
            s = int(np.argmax(self.P[int(policy[s]), s]))
            path.append(self.cell(s))
        return path


def floor_spec() -> dict:
    env = GridWorld()
    next_states = np.zeros((env.n, 4, 3), dtype=int)
    probs = np.array([1.0 - env.slip, env.slip / 2, env.slip / 2])
    for s in range(env.n):
        for a in range(4):
            pairs = sorted(env.outcomes(s, a).items(), key=lambda item: -item[1])
            for k in range(3):
                next_states[s, a, k] = pairs[k][0] if k < len(pairs) else pairs[0][0]
    reward_next = np.array([env.transition_reward(s) for s in range(env.n)])
    return {"name": "floor", "env": env, "n": env.n, "start": env.idx(env.start), "goal": env.goal_id, "terminal": np.array([s in env.terminal for s in range(env.n)]), "next": next_states, "probs": probs, "reward_next": reward_next, "trap_ids": env.trap_ids, "cliff_next": None}


def cliff_spec() -> dict:
    rows, cols = 4, 12
    n = rows * cols
    start = (3, 0)
    goal = (3, 11)
    cliff = {(3, c) for c in range(1, 11)}
    next_states = np.zeros((n, 4, 3), dtype=int)
    cliff_next = np.zeros((n, 4), dtype=bool)
    reward_next = np.full(n, -1.0)
    for s in range(n):
        r, c = divmod(s, cols)
        for a, (dr, dc) in enumerate(ACTIONS):
            nr, nc = r + dr, c + dc
            ns = (nr * cols + nc) if 0 <= nr < rows and 0 <= nc < cols else s
            if (nr, nc) in cliff:
                next_states[s, a, 0] = start[0] * cols + start[1]
                cliff_next[s, a] = True
            else:
                next_states[s, a, 0] = ns
            next_states[s, a, 1:] = next_states[s, a, 0]
    start_id, goal_id = start[0] * cols + start[1], goal[0] * cols + goal[1]
    terminal = np.zeros(n, dtype=bool)
    terminal[goal_id] = True
    return {"name": "cliff", "rows": rows, "cols": cols, "n": n, "start": start_id, "goal": goal_id, "terminal": terminal, "next": next_states, "probs": np.array([1.0, 0.0, 0.0]), "reward_next": reward_next, "cliff_next": cliff_next, "cliff_cells": cliff}


def train(spec, algorithm="sarsa", agents=AGENTS, episodes=2000, alpha=0.1, gamma=0.9, epsilon=(1.0, 0.05, 500), max_steps=100, seed=0, checkpoints=()):
    """Vectorised agents. SARSA uses the next action actually chosen; Q-learning uses the max."""
    if algorithm not in ("sarsa", "q_learning"):
        raise ValueError(f"unknown algorithm: {algorithm}")
    rng = np.random.default_rng(seed)
    n = spec["n"]
    start, goal = spec["start"], spec["goal"]
    terminal, next_states, probs = spec["terminal"], spec["next"], spec["probs"]
    reward_next = spec["reward_next"]
    cliff_next = spec["cliff_next"]
    trap_ids = spec.get("trap_ids", set())
    q = np.zeros((agents, n, 4))
    visits = np.zeros((agents, n, 4), dtype=int)
    state = np.full(agents, start, dtype=int)
    episode = np.zeros(agents, dtype=int)
    moves = np.zeros(agents, dtype=int)
    episode_return = np.zeros(agents)
    cliff_episode = np.zeros(agents, dtype=int)
    action = np.zeros(agents, dtype=int)
    snapshots = {mark: np.zeros_like(q) for mark in checkpoints}
    late_goal = np.zeros(agents)
    late_trap = np.zeros(agents)
    late_cliff = np.zeros(agents)
    late_cliff_falls = np.zeros(agents)
    late_steps = np.zeros(agents)
    late_return = np.zeros(agents)
    active = np.arange(agents)
    first, last, span = epsilon

    def eps_for(ep):
        return np.maximum(last, first - (first - last) * ep / span) if span else np.full(len(ep), first)

    def choose(agent_ids, states, eps_values):
        rows = q[agent_ids, states]
        ties = np.where(rows == rows.max(axis=1, keepdims=True), rng.random(rows.shape), -1.0)
        greedy = ties.argmax(axis=1)
        random = rng.integers(0, 4, len(agent_ids))
        return np.where(rng.random(len(agent_ids)) < eps_values, random, greedy)

    if algorithm == "sarsa":
        action[active] = choose(active, state[active], eps_for(episode[active]))

    while len(active):
        s = state[active]
        eps = eps_for(episode[active])
        a = action[active] if algorithm == "sarsa" else choose(active, s, eps)
        u = rng.random(len(active))
        k = np.where(u < probs[0], 0, np.where(u < probs[0] + probs[1], 1, 2))
        ns = next_states[s, a, k]
        if cliff_next is not None:
            reward = np.where(cliff_next[s, a], -100.0, reward_next[ns])
        else:
            reward = reward_next[ns]
        terminal_ns = terminal[ns]
        if algorithm == "sarsa":
            next_a = choose(active, ns, eps)
            target = reward + gamma * np.where(terminal_ns, 0.0, q[active, ns, next_a])
        else:
            next_a = np.zeros(len(active), dtype=int)
            target = reward + gamma * np.where(terminal_ns, 0.0, q[active, ns].max(axis=1))
        visits[active, s, a] += 1
        q[active, s, a] += alpha * (target - q[active, s, a])
        if algorithm == "sarsa":
            action[active] = next_a
        moves[active] += 1
        episode_return[active] += reward
        if cliff_next is not None:
            cliff_episode[active] += cliff_next[s, a].astype(int)
        state[active] = ns
        done = terminal_ns | (moves[active] >= max_steps)
        if done.any():
            finished = active[done]
            fin_state = state[finished].copy()
            late = episode[finished] >= episodes - 200
            late_goal[finished] += ((fin_state == goal) & late).astype(float)
            if cliff_next is not None:
                late_cliff[finished] += ((cliff_episode[finished] > 0) & late).astype(float)
                late_cliff_falls[finished] += cliff_episode[finished] * late
            else:
                late_trap[finished] += (np.isin(fin_state, list(trap_ids)) & late).astype(float)
            late_steps[finished] += moves[finished] * late
            late_return[finished] += episode_return[finished] * late
            episode[finished] += 1
            state[finished] = start
            moves[finished] = 0
            episode_return[finished] = 0
            cliff_episode[finished] = 0
            if algorithm == "sarsa":
                action[finished] = choose(finished, state[finished], eps_for(episode[finished]))
            for mark, saved in snapshots.items():
                hit = finished[episode[finished] == mark]
                saved[hit] = q[hit]
        active = active[episode[active] < episodes]

    denom = min(200, episodes)
    payload = {
        "q": q,
        "visits": visits,
        "snapshots": snapshots,
        "training": {
            "goal_rate_last_200": round(float(late_goal.mean() / denom), 4),
            "trap_rate_last_200": round(float(late_trap.mean() / denom), 4),
            "cliff_episode_rate_last_200": round(float(late_cliff.mean() / denom), 4),
            "cliff_falls_per_episode_last_200": round(float(late_cliff_falls.mean() / denom), 4),
            "mean_steps_last_200": round(float(late_steps.mean() / denom), 4),
            "mean_return_last_200": round(float(late_return.mean() / denom), 4),
            "total_moves_mean": round(float(visits.sum(axis=(1, 2)).mean()), 2),
        },
    }
    return payload


def score_floor(spec, tables):
    env = spec["env"]
    policies = tables.argmax(axis=2)
    states = np.arange(env.n)
    step = env.P[policies, states]
    reward = env.R[policies, states]
    value = np.linalg.solve(np.eye(env.n) - env.gamma * step, reward[..., None])[:, env.idx(env.start), 0]
    live = np.array([s for s in states if s not in env.terminal])
    inside = step[:, live][:, :, live]
    reach = np.linalg.solve(np.eye(len(live)) - (1 - 1e-9) * inside, step[:, live][:, :, [env.goal_id]])[:, 0, 0]
    moves = np.linalg.solve(np.eye(len(live)) - (1 - 1e-9) * inside, np.ones((len(tables), len(live), 1)))[:, 0, 0]
    _, best = env.optimal()
    chosen = best[live, policies[:, live]]
    return {"value": value, "goal": reach, "moves": moves, "best_actions": (chosen >= best[live].max(axis=1) - 1e-8).mean(axis=1)}


def summarize_floor(spec, tables):
    result = score_floor(spec, tables)
    start = spec["start"]
    return {
        "value": round(float(result["value"].mean()), 4),
        "reaches_goal": round(float(result["goal"].mean()), 4),
        "median_moves": round(float(np.median(result["moves"])), 2),
        "worst_agent_reaches_goal": round(float(result["goal"].min()), 4),
        "agents_above_95_percent": round(float((result["goal"] > 0.95).mean()), 4),
        "best_actions": round(float(result["best_actions"].mean()), 4),
        "believed_start_value": round(float(tables[:, start].max(axis=1).mean()), 4),
    }


def greedy_cliff(spec, tables, max_steps=100):
    """Deterministic greedy rollout for each cliff agent: goal, moves, cliff falls and return."""
    policy = tables.argmax(axis=2)
    start, goal = spec["start"], spec["goal"]
    cliff_next, next_states, reward_next = spec["cliff_next"], spec["next"], spec["reward_next"]
    agents = len(tables)
    goals = np.zeros(agents, dtype=bool)
    moves = np.zeros(agents, dtype=int)
    falls = np.zeros(agents, dtype=int)
    returns = np.zeros(agents)
    paths = []
    for agent in range(agents):
        s = start
        path = [s]
        for _ in range(max_steps):
            a = int(policy[agent, s])
            moves[agent] += 1
            if cliff_next[s, a]:
                falls[agent] += 1
                returns[agent] -= 100.0
                s = start
                path.append(s)
                continue
            ns = int(next_states[s, a, 0])
            returns[agent] += float(reward_next[ns])
            s = ns
            path.append(s)
            if s == goal:
                goals[agent] = True
                break
        paths.append(path)
    return {"goals": goals, "moves": moves, "falls": falls, "returns": returns, "paths": paths}


def summarize_cliff(spec, tables):
    results = greedy_cliff(spec, tables)
    paths = [" ".join(f"{s // 12},{s % 12}" for s in path) for path in results["paths"]]
    unique, counts = np.unique(paths, return_counts=True)
    order = np.argsort(-counts)
    return {
        "greedy_goal_rate": round(float(results["goals"].mean()), 4),
        "greedy_failures": int((~results["goals"]).sum()),
        "greedy_fall_agents": int((results["falls"] > 0).sum()),
        "greedy_timeout_agents": int((~results["goals"] & (results["falls"] == 0)).sum()),
        "median_moves": round(float(np.median(results["moves"])), 2),
        "mean_moves": round(float(results["moves"].mean()), 4),
        "mean_cliff_falls": round(float(results["falls"].mean()), 4),
        "mean_return": round(float(results["returns"].mean()), 4),
        "path_count": len(unique),
        "top_paths": [{"path": str(unique[i]), "agents": int(counts[i])} for i in order[:5]],
    }


def experiment() -> dict:
    floor = floor_spec()
    cliff = cliff_spec()
    exact_v, exact_q = floor["env"].optimal()
    out = {
        "settings": {"agents": AGENTS, "floor_episodes": FLOOR_EPISODES, "cliff_episodes": CLIFF_EPISODES, "floor_alpha": 0.1, "floor_gamma": 0.9, "floor_epsilon": [1.0, 0.05, 500], "cliff_alpha": 0.5, "cliff_gamma": 1.0, "cliff_epsilon": [0.1, 0.1, 0], "max_steps": 100, "seed": 0},
        "floor": {"exact": {**summarize_floor(floor, exact_q[None]), "value": round(float(exact_v[0]), 4)}},
        "cliff": {"grid": {"rows": 4, "cols": 12, "start": [3, 0], "goal": [3, 11], "cliff": [[3, c] for c in range(1, 11)]}},
    }
    for name, algorithm in (("sarsa", "sarsa"), ("q_learning", "q_learning")):
        run = train(floor, algorithm, agents=AGENTS, episodes=FLOOR_EPISODES, alpha=0.1, gamma=0.9, epsilon=(1.0, 0.05, 500), seed=0, checkpoints=FLOOR_CHECKPOINTS)
        out["floor"][name] = {"final": summarize_floor(floor, run["q"]), "training": run["training"], "progress": {str(mark): summarize_floor(floor, run["snapshots"][mark]) for mark in FLOOR_CHECKPOINTS}}
        run = train(cliff, algorithm, agents=AGENTS, episodes=CLIFF_EPISODES, alpha=0.5, gamma=1.0, epsilon=(0.1, 0.1, 0), seed=0, checkpoints=CLIFF_CHECKPOINTS)
        out["cliff"][name] = {"final": summarize_cliff(cliff, run["q"]), "training": run["training"], "progress": {str(mark): summarize_cliff(cliff, run["snapshots"][mark]) for mark in CLIFF_CHECKPOINTS}}
    return out


def sarsa_update(current: float, reward: float, next_value: float, alpha: float, gamma: float) -> float:
    """On-policy TD update toward reward + gamma * Q(s', a') for the action actually chosen."""
    return current + alpha * (reward + gamma * next_value - current)


def q_learning_update(current: float, reward: float, max_next: float, alpha: float, gamma: float) -> float:
    """Off-policy TD update toward reward + gamma * max_a Q(s', a)."""
    return current + alpha * (reward + gamma * max_next - current)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/sarsa.json")
    args = parser.parse_args()
    payload = experiment()
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("settings", payload["settings"])
    print("floor exact", payload["floor"]["exact"])
    for name in ("sarsa", "q_learning"):
        print("floor", name, payload["floor"][name]["final"], payload["floor"][name]["training"])
        print("cliff", name, payload["cliff"][name]["final"], payload["cliff"][name]["training"])


if __name__ == "__main__":
    main()
