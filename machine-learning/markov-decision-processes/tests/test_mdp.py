"""Tests for the two-state MDP hand check, gridworld transitions, solvers and sensitivity rows."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hand_check as hand
import mdp


class TestHand(unittest.TestCase):
    def test_policy_values(self) -> None:
        wait_wait = hand.evaluate({"A": "wait", "B": "wait"})
        wait_harvest = hand.evaluate({"A": "wait", "B": "harvest"})
        optimal = hand.evaluate({"A": "invest", "B": "harvest"})
        self.assertEqual([round(float(v), 4) for v in wait_wait], [10.0, 0.0])
        self.assertEqual([round(float(v), 4) for v in wait_harvest], [10.0, 12.0])
        self.assertEqual([round(float(v), 4) for v in optimal], [14.2105, 15.7895])
        self.assertTrue(np.allclose(optimal, [270 / 19, 300 / 19]))

    def test_q_values_and_improvement(self) -> None:
        V = hand.evaluate({"A": "invest", "B": "harvest"})
        q = hand.q_values(V)
        self.assertEqual({f"{state}:{action}": round(float(value), 4) for (state, action), value in q.items()}, {"A:wait": 13.7895, "A:invest": 14.2105, "B:harvest": 15.7895, "B:wait": 14.2105})
        self.assertEqual(hand.improve(hand.evaluate({"A": "wait", "B": "wait"}), {"A": "wait", "B": "wait"}), {"A": "wait", "B": "harvest"})
        self.assertEqual(hand.improve(hand.evaluate({"A": "wait", "B": "harvest"}), {"A": "wait", "B": "harvest"}), {"A": "invest", "B": "harvest"})
        self.assertEqual(hand.improve(V, {"A": "invest", "B": "harvest"}), {"A": "invest", "B": "harvest"})
        self.assertAlmostEqual(2.7 / (1 - 0.9**2), 14.210526315789474)


class TestGridWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ws = mdp.GridWorld(gamma=0.9, slip=0.2)

    def test_transitions_and_rewards(self) -> None:
        ws = self.ws
        self.assertEqual(ws.n, 25)
        self.assertAlmostEqual(float(ws.P[:, 0, :].sum()), 4.0)
        for s in range(ws.n):
            for a in range(4):
                self.assertAlmostEqual(float(ws.P[a, s].sum()), 1.0)
        goal = ws.idx((4, 4))
        for s in ws.terminal:
            self.assertEqual(int(np.argmax(ws.P[0, s])), s)
            self.assertEqual(float(ws.R[:, s].max()), 0.0)
        self.assertAlmostEqual(float(ws.P[2, ws.idx((3, 4)), goal]), 0.8)
        self.assertAlmostEqual(float(ws.R[1, ws.idx((0, 1))]), -0.04)
        self.assertAlmostEqual(float(ws.R[2, ws.idx((3, 4))]), 0.76)

    def test_main_solution(self) -> None:
        ws = self.ws
        V_vi, p_vi, vi_iters, deltas = ws.value_iteration()
        V_pi, p_pi, pi_iters = ws.policy_iteration()
        self.assertEqual(vi_iters, 49)
        self.assertEqual(pi_iters, 6)
        self.assertEqual(len(deltas), 49)
        self.assertTrue(np.array_equal(p_vi, p_pi))
        self.assertLess(float(np.max(np.abs(V_vi - V_pi))), 1e-11)
        self.assertLess(float(np.max(np.abs(V_vi - ws.q_values(V_vi).max(axis=0)))), 1e-11)
        self.assertAlmostEqual(float(V_pi[ws.idx((0, 0))]), 0.102, places=4)
        self.assertEqual(ws.path(p_pi), [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)])
        self.assertAlmostEqual(float(V_pi[ws.idx((4, 4))]), 0.0)
        self.assertAlmostEqual(float(V_pi[ws.idx((1, 2))]), 0.0)

    def test_main_grid_and_policy(self) -> None:
        V_pi, p_pi, _ = self.ws.policy_iteration()
        values = [[round(float(V_pi[self.ws.idx((r, c))]), 4) for c in range(5)] for r in range(5)]
        self.assertEqual(values[0], [0.102, 0.0714, 0.1317, 0.3609, 0.4534])
        self.assertEqual(values[1], [0.1755, 0.1126, 0.0, 0.4665, 0.5835])
        self.assertEqual(values[4], [0.4534, 0.5835, 0.7348, 0.9094, 0.0])
        arrows = [[mdp.ARROWS[int(p_pi[self.ws.idx((r, c))])] for c in range(5)] for r in range(5)]
        self.assertEqual(arrows[0], ["v", ">", ">", ">", "v"])
        self.assertEqual(arrows[1], ["v", "<", "^", ">", "v"])
        self.assertEqual(arrows[4], [">", ">", ">", ">", "^"])

    def test_slip_rows(self) -> None:
        expected = {
            0.0: (0.2505, 9, 8, None, [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (4, 3), (4, 4)]),
            0.1: (0.1869, 35, 6, 0, [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (4, 2), (4, 3), (4, 4)]),
            0.2: (0.102, 49, 6, 0, [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)]),
            0.3: (0.0138, 77, 7, None, [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)]),
        }
        for slip, (start_value, vi_iters, pi_iters, diff_states, path) in expected.items():
            ws = mdp.GridWorld(gamma=0.9, slip=slip)
            V_vi, p_vi, vi, _ = ws.value_iteration()
            V_pi, p_pi, pi = ws.policy_iteration()
            self.assertEqual((vi, pi), (vi_iters, pi_iters))
            self.assertAlmostEqual(float(V_pi[0]), start_value, places=4)
            if diff_states is not None:
                self.assertEqual(int((p_vi != p_pi).sum()), diff_states)
            else:
                # Deterministic ties can be broken differently by the two solvers.
                self.assertLessEqual(int((p_vi != p_pi).sum()), 2)
            self.assertLess(float(np.max(np.abs(V_vi - V_pi))), 1e-11)
            self.assertEqual(ws.path(p_pi), path)
            diff = np.where(p_vi != p_pi)[0]
            q = ws.q_values(V_pi)
            for s in diff:
                self.assertAlmostEqual(float(q[p_vi[s], s]), float(q[p_pi[s], s]), places=9)

    def test_gamma_rows(self) -> None:
        expected = {
            0.5: (-0.077, 33, 6, 0, [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (4, 2), (4, 3), (4, 4)]),
            0.9: (0.102, 49, 6, 0, [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)]),
            0.99: (0.4943, 59, 6, None, [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)]),
        }
        for gamma, (start_value, vi_iters, pi_iters, diff_states, path) in expected.items():
            ws = mdp.GridWorld(gamma=gamma, slip=0.2)
            V_vi, p_vi, vi, _ = ws.value_iteration()
            V_pi, p_pi, pi = ws.policy_iteration()
            self.assertEqual((vi, pi), (vi_iters, pi_iters))
            self.assertAlmostEqual(float(V_pi[0]), start_value, places=4)
            if diff_states is not None:
                self.assertEqual(int((p_vi != p_pi).sum()), diff_states)
            else:
                self.assertLessEqual(int((p_vi != p_pi).sum()), 1)
            self.assertEqual(ws.path(p_pi), path)
            self.assertLess(float(np.max(np.abs(V_vi - V_pi))), 1e-11)
            diff = np.where(p_vi != p_pi)[0]
            q = ws.q_values(V_pi)
            for s in diff:
                self.assertAlmostEqual(float(q[p_vi[s], s]), float(q[p_pi[s], s]), places=9)

    def test_convergence_lengths_and_tolerance(self) -> None:
        for gamma, expected_length in ((0.5, 33), (0.9, 49), (0.99, 59)):
            ws = mdp.GridWorld(gamma=gamma, slip=0.2)
            _, _, count, deltas = ws.value_iteration()
            self.assertEqual(len(deltas), expected_length)
            self.assertEqual(count, expected_length)
            self.assertAlmostEqual(deltas[0], 0.76)
            self.assertLess(deltas[-1], 1e-12)

    def test_stochastic_value_identity(self) -> None:
        ws = self.ws
        V_pi, p_pi, _ = ws.policy_iteration()
        Ppi = np.array([ws.P[int(p_pi[s]), s] for s in range(ws.n)])
        rpi = np.array([ws.R[int(p_pi[s]), s] for s in range(ws.n)])
        residual = V_pi - (rpi + ws.gamma * Ppi @ V_pi)
        self.assertLess(float(np.max(np.abs(residual))), 1e-12)


if __name__ == "__main__":
    unittest.main()
