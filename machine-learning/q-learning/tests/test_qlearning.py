"""Tests for the Q-learning hand check, gridworld reference, epsilon-greedy and seed-0 run."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qlearning as ql


class TestHand(unittest.TestCase):
    def test_hand_fixed_point(self) -> None:
        q_risky = 1.0 / (1 - 0.9 * 0.5)
        self.assertAlmostEqual(q_risky, 1.8181818181818181)
        self.assertAlmostEqual(1.0 + 0.45 * q_risky, q_risky)
        self.assertEqual(q_risky > 0.0, True)

    def test_three_updates(self) -> None:
        expected = [
            (0.0, 1.0, 0.0, 1.0, 1.0, 0.5),
            (0.5, 1.0, 0.5, 1.45, 0.95, 0.975),
            (0.975, 1.0, 0.975, 1.8775, 0.9025, 1.4263),
        ]
        q = 0.0
        for old, reward, next_max, target, td_error, new_q in expected:
            self.assertAlmostEqual(q, old)
            self.assertAlmostEqual(reward + 0.9 * next_max, target)
            self.assertAlmostEqual(target - q, td_error)
            q = q + 0.5 * (target - q)
            self.assertAlmostEqual(q, new_q, places=4)


class TestEnvironment(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = ql.GridWorld()
        cls.V_star, cls.Q_star = cls.env.optimal()

    def test_transitions(self) -> None:
        env = self.env
        self.assertEqual(env.n, 25)
        for s in range(env.n):
            for a in range(4):
                self.assertAlmostEqual(float(env.P[a, s].sum()), 1.0)
        self.assertAlmostEqual(float(env.P[2, env.idx((3, 4)), env.goal_id]), 0.8)
        self.assertAlmostEqual(float(env.R[2, env.idx((3, 4))]), 0.76)
        self.assertAlmostEqual(float(env.R[1, env.idx((0, 1))]), -0.04)
        for s in env.terminal:
            self.assertEqual(float(env.R[:, s].max()), 0.0)
        self.assertEqual(env.transition_reward(env.goal_id), 0.96)
        self.assertEqual(env.transition_reward(env.idx((2, 2))), -1.04)

    def test_exact_reference(self) -> None:
        env, V, Q = self.env, self.V_star, self.Q_star
        self.assertAlmostEqual(float(V[0]), 0.102, places=4)
        self.assertEqual([round(float(v), 4) for v in Q[0]], [0.049, 0.0364, 0.102, 0.0584])
        self.assertEqual(env.greedy_policy(Q).tolist()[0], 2)
        self.assertEqual(env.path(env.greedy_policy(Q)), [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)])
        residual = np.max(np.abs(V - (env.R + env.gamma * np.einsum("asn,n->as", env.P, V)).max(axis=0)))
        self.assertLess(float(residual), 1e-12)
        self.assertEqual(env.policy_match(Q, Q), 1.0)

    def test_epsilon_greedy(self) -> None:
        rng = np.random.default_rng(0)
        Q = np.zeros((25, 4))
        Q[0] = [0.0, 1.0, 0.0, 0.0]
        for _ in range(20):
            self.assertEqual(ql.epsilon_greedy(Q, 0, 0.0, rng), 1)
        actions = {ql.epsilon_greedy(Q, 0, 1.0, rng) for _ in range(100)}
        self.assertEqual(actions, {0, 1, 2, 3})


class TestSeed0(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = ql.GridWorld()
        cls.V_star, cls.Q_star = cls.env.optimal()
        cls.result = ql.train_q_learning(cls.env, 0, episodes=2000, checkpoints=(50, 100, 250, 500, 1000, 2000))
        cls.final = cls.result["final"]

    def test_final_metrics(self) -> None:
        final = self.final
        self.assertEqual(final["greedy_start"], 0.0976)
        self.assertEqual(final["gap_to_optimal"], 0.0044)
        self.assertEqual(final["policy_match"], 0.8636)
        self.assertEqual(final["q_error_max"], 0.5375)
        self.assertEqual(final["q_error_mean"], 0.144)
        self.assertEqual(final["path"][0], [0, 0])
        self.assertEqual(final["path"][-1], [4, 4])
        self.assertEqual(len(final["path"]), 9)

    def test_stale_q_error(self) -> None:
        final = self.final
        q = np.array(final["final_q"])
        visits = np.array(final["visits"])
        error = np.abs(q - self.Q_star)
        state, action = np.unravel_index(int(np.argmax(error)), error.shape)
        self.assertEqual((int(state), int(action)), (19, 0))
        self.assertEqual(int(visits[state, action]), 12)
        self.assertEqual(self.env.cell(19), (3, 4))
        self.assertEqual(final["final_q"][19], [0.1009, 0.2991, 0.9012, 0.2083])
        self.assertEqual([round(float(v), 4) for v in self.Q_star[19]], [0.6384, 0.7809, 0.9094, 0.6665])
        self.assertEqual(final["final_q"][19][2], 0.9012)

    def test_learning_progress(self) -> None:
        checkpoints = {row["episode"]: row for row in self.result["checkpoints"]}
        self.assertEqual(checkpoints[50]["greedy_start"], -0.2827)
        self.assertEqual(checkpoints[100]["greedy_start"], -0.2932)
        self.assertEqual(checkpoints[250]["greedy_start"], 0.0976)
        final = self.final["greedy_start"]
        self.assertGreater(final, 0.09)
        self.assertLess(checkpoints[50]["policy_match"], checkpoints[2000]["policy_match"])

    def test_training_tail(self) -> None:
        self.assertEqual(round(float(np.mean(self.result["successes"][-200:])), 4), 0.995)
        self.assertEqual(int(np.sum(self.result["traps"][-200:])), 1)
        self.assertEqual(round(float(np.mean(self.result["steps"][-200:])), 4), 11.72)
        self.assertEqual(round(float(np.mean(self.result["returns"][-200:])), 4), 0.5212)

    def test_visits_match_steps(self) -> None:
        visits = np.array(self.final["visits"])
        self.assertEqual(int(visits.sum()), int(np.sum(self.result["steps"])))
        self.assertGreater(int(visits[0, 2]), int(visits[19, 0]))
        self.assertEqual(int(visits[19, 0]), 12)


if __name__ == "__main__":
    unittest.main()
