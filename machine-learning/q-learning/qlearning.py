"""Tabular Q-learning on a 5x5 stochastic gridworld, with exact reference values."""

from __future__ import annotations

import numpy as np

ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = ["^", ">", "v", "<"]


class GridWorld:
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

    def idx(self, cell) -> int:
        return cell[0] * self.cols + cell[1]

    def cell(self, s: int) -> tuple[int, int]:
        return divmod(s, self.cols)

    def outcomes(self, s: int, a: int) -> dict[int, float]:
        r, c = self.cell(s)
        perpendicular = {0: (1, 3), 1: (0, 2), 2: (1, 3), 3: (0, 2)}[a]
        if self.slip == 0:
            choices = [(a, 1.0)]
        else:
            choices = [(a, 1.0 - self.slip), (perpendicular[0], self.slip / 2), (perpendicular[1], self.slip / 2)]
        out: dict[int, float] = {}
        for act, prob in choices:
            dr, dc = ACTIONS[act]
            nr, nc = r + dr, c + dc
            ns = self.idx((nr, nc)) if 0 <= nr < self.rows and 0 <= nc < self.cols else s
            out[ns] = out.get(ns, 0.0) + prob
        return out

    def transition_reward(self, ns: int) -> float:
        reward = self.step_cost
        if ns == self.goal_id:
            reward += 1.0
        if ns in self.trap_ids:
            reward -= 1.0
        return reward

    def step(self, s: int, a: int, rng: np.random.Generator) -> tuple[int, float]:
        ns_list = list(self.outcomes(s, a))
        probs = np.array([self.outcomes(s, a)[ns] for ns in ns_list])
        ns = int(rng.choice(ns_list, p=probs))
        return ns, self.transition_reward(ns)

    def evaluate(self, policy: np.ndarray) -> np.ndarray:
        Ppi = np.zeros((self.n, self.n))
        rpi = np.zeros(self.n)
        for s in range(self.n):
            a = int(policy[s])
            Ppi[s] = self.P[a, s]
            rpi[s] = self.R[a, s]
        return np.linalg.solve(np.eye(self.n) - self.gamma * Ppi, rpi)

    def optimal(self) -> tuple[np.ndarray, np.ndarray]:
        V = np.zeros(self.n)
        for _ in range(10000):
            Vnew = (self.R + self.gamma * np.einsum("asn,n->as", self.P, V)).max(axis=0)
            if np.max(np.abs(Vnew - V)) < 1e-12:
                V = Vnew
                break
            V = Vnew
        Q = (self.R + self.gamma * np.einsum("asn,n->as", self.P, V)).T
        return V, Q

    def greedy_policy(self, Q: np.ndarray) -> np.ndarray:
        return np.argmax(Q, axis=1)

    def policy_match(self, Q: np.ndarray, Q_star: np.ndarray, tol: float = 1e-8) -> float:
        nonterminal = [s for s in range(self.n) if s not in self.terminal]
        chosen = np.argmax(Q[nonterminal], axis=1)
        best = Q_star[nonterminal, chosen]
        optimal = Q_star[nonterminal].max(axis=1)
        return float(np.mean(best >= optimal - tol))

    def path(self, policy: np.ndarray, max_steps: int = 100) -> list[tuple[int, int]]:
        s = self.idx(self.start)
        path = [self.cell(s)]
        for _ in range(max_steps):
            if s in self.terminal:
                break
            s = int(np.argmax(self.P[int(policy[s]), s]))
            path.append(self.cell(s))
        return path


def epsilon_greedy(Q: np.ndarray, s: int, epsilon: float, rng: np.random.Generator) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, 4))
    row = Q[s]
    best = np.flatnonzero(row == row.max())
    return int(rng.choice(best))


def train_q_learning(env: GridWorld, seed: int, episodes: int = 2000, alpha: float = 0.1, gamma: float = 0.9, epsilon_start: float = 1.0, epsilon_end: float = 0.05, decay_episodes: int = 500, max_steps: int = 100, checkpoints: tuple[int, ...] = ()) -> dict:
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n, 4))
    visits = np.zeros((env.n, 4), dtype=int)
    returns: list[float] = []
    successes: list[int] = []
    steps_list: list[int] = []
    traps_hit: list[int] = []
    checkpoint_rows: list[dict] = []
    V_star, Q_star = env.optimal()
    for episode in range(episodes):
        if decay_episodes > 0:
            epsilon = max(epsilon_end, epsilon_start - (epsilon_start - epsilon_end) * episode / decay_episodes)
        else:
            epsilon = epsilon_start
        s = env.idx(env.start)
        total = 0.0
        steps = 0
        for _ in range(max_steps):
            a = epsilon_greedy(Q, s, epsilon, rng)
            visits[s, a] += 1
            ns, reward = env.step(s, a, rng)
            target = reward if ns in env.terminal else reward + gamma * float(np.max(Q[ns]))
            Q[s, a] += alpha * (target - Q[s, a])
            total += reward
            steps += 1
            s = ns
            if s in env.terminal:
                break
        returns.append(total)
        successes.append(int(s == env.goal_id))
        steps_list.append(steps)
        traps_hit.append(int(s in env.trap_ids))
        if (episode + 1) in checkpoints:
            greedy = env.greedy_policy(Q)
            V_greedy = env.evaluate(greedy)
            checkpoint_rows.append({
                "episode": episode + 1,
                "greedy_start": round(float(V_greedy[0]), 4),
                "policy_match": round(env.policy_match(Q, Q_star), 4),
                "q_error_max": round(float(np.max(np.abs(Q - Q_star))), 4),
                "q_error_mean": round(float(np.mean(np.abs(Q - Q_star))), 4),
            })
    greedy = env.greedy_policy(Q)
    V_greedy = env.evaluate(greedy)
    V_star, Q_star = env.optimal()
    final = {
        "seed": seed,
        "greedy_start": round(float(V_greedy[0]), 4),
        "gap_to_optimal": round(float(V_star[0] - V_greedy[0]), 4),
        "policy_match": round(env.policy_match(Q, Q_star), 4),
        "q_error_max": round(float(np.max(np.abs(Q - Q_star))), 4),
        "q_error_mean": round(float(np.mean(np.abs(Q - Q_star))), 4),
        "path": [list(c) for c in env.path(greedy)],
        "final_q": [[round(float(v), 4) for v in row] for row in Q],
        "final_policy": [int(v) for v in greedy],
        "visits": [[int(v) for v in row] for row in visits],
    }
    return {
        "returns": returns,
        "successes": successes,
        "steps": steps_list,
        "traps": traps_hit,
        "checkpoints": checkpoint_rows,
        "final": final,
    }
