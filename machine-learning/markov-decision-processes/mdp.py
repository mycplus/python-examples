"""Finite MDP tools for RL01: gridworld transitions, policy evaluation and two solvers."""

from __future__ import annotations

import numpy as np

ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = ["^", ">", "v", "<"]


class GridWorld:
    """A small stochastic gridworld with terminal goal and trap cells."""

    def __init__(self, rows=5, cols=5, start=(0, 0), goal=(4, 4), traps=((1, 2), (2, 2)), step_cost=-0.04, slip=0.2, gamma=0.9):
        self.rows, self.cols = rows, cols
        self.start, self.goal = start, tuple(goal)
        self.traps = {tuple(t) for t in traps}
        self.step_cost, self.slip, self.gamma = step_cost, slip, gamma
        self.n = rows * cols
        self.terminal = {self.idx(self.goal)} | {self.idx(t) for t in self.traps}
        self.trap_ids = {self.idx(t) for t in self.traps}
        self.P = np.zeros((4, self.n, self.n))
        self.R = np.zeros((4, self.n))
        for s in range(self.n):
            for a in range(4):
                if s in self.terminal:
                    self.P[a, s, s] = 1.0
                    continue
                for ns, prob in self._outcomes(s, a).items():
                    self.P[a, s, ns] += prob
                    reward = self.step_cost
                    if ns == self.idx(self.goal):
                        reward += 1.0
                    if ns in self.trap_ids:
                        reward -= 1.0
                    self.R[a, s] += prob * reward

    def idx(self, cell) -> int:
        return cell[0] * self.cols + cell[1]

    def cell(self, s: int) -> tuple[int, int]:
        return divmod(s, self.cols)

    def _outcomes(self, s: int, a: int) -> dict[int, float]:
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

    def evaluate(self, policy: np.ndarray) -> np.ndarray:
        Ppi = np.zeros((self.n, self.n))
        rpi = np.zeros(self.n)
        for s in range(self.n):
            a = int(policy[s])
            Ppi[s] = self.P[a, s]
            rpi[s] = self.R[a, s]
        return np.linalg.solve(np.eye(self.n) - self.gamma * Ppi, rpi)

    def q_values(self, V: np.ndarray) -> np.ndarray:
        return self.R + self.gamma * np.einsum("asn,n->as", self.P, V)

    def value_iteration(self, tol: float = 1e-12, max_iter: int = 10000):
        V = np.zeros(self.n)
        deltas: list[float] = []
        count = 0
        for count in range(1, max_iter + 1):
            Vnew = self.q_values(V).max(axis=0)
            delta = float(np.max(np.abs(Vnew - V)))
            deltas.append(delta)
            V = Vnew
            if delta < tol:
                break
        policy = np.argmax(self.q_values(V), axis=0)
        return V, policy, count, deltas

    def policy_iteration(self, tol: float = 1e-12, max_iter: int = 1000):
        policy = np.zeros(self.n, dtype=int)
        count = 0
        for count in range(1, max_iter + 1):
            V = self.evaluate(policy)
            Q = self.q_values(V)
            new_policy = policy.copy()
            for s in range(self.n):
                best = int(np.argmax(Q[:, s]))
                if Q[best, s] > Q[policy[s], s] + tol:
                    new_policy[s] = best
            if np.array_equal(new_policy, policy):
                break
            policy = new_policy
        return self.evaluate(policy), policy, count

    def path(self, policy: np.ndarray, max_steps: int = 100) -> list[tuple[int, int]]:
        s = self.idx(self.start)
        path = [self.cell(s)]
        for _ in range(max_steps):
            if s in self.terminal:
                break
            s = int(np.argmax(self.P[int(policy[s]), s]))
            path.append(self.cell(s))
        return path
