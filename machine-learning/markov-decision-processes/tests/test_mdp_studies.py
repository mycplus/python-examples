"""Tests for policy outcomes, the plan that ignores slip, reward design and the simulation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mdp_studies as studies


class TestOutcomes(unittest.TestCase):
    def test_chances_add_up(self) -> None:
        for row in studies.sweep("slip", (0.0, 0.1, 0.2, 0.3)).values():
            self.assertAlmostEqual(row["reaches_goal"] + row["hits_trap"], 1.0, places=3)
            self.assertEqual(row["route_moves"], 8)

    def test_main_policy(self) -> None:
        row = studies.sweep("slip", (0.2,))["0.2"]
        self.assertEqual((row["value"], row["reaches_goal"], row["hits_trap"], row["expected_moves"]), (0.102, 0.9767, 0.0233, 10.12))

    def test_low_discount_does_not_seek_the_traps(self) -> None:
        rows = studies.sweep("gamma", (0.5, 0.9))
        self.assertEqual(rows["0.5"]["hits_trap"], 0.0)
        self.assertGreater(rows["0.9"]["hits_trap"], 0.0)

    def test_ignoring_slip_costs_reliability(self) -> None:
        rows = studies.ignoring_slip()
        for name in ("plan_from_policy_iteration", "plan_from_value_iteration"):
            self.assertLess(rows[name]["value"], 0)
            self.assertGreater(rows[name]["hits_trap"], 5 * rows["plan_with_slip"]["hits_trap"])

    def test_reward_design_changes_the_goal(self) -> None:
        rows = studies.sweep("step_cost", (-2.0, -0.04, 0.2))
        self.assertGreater(rows["-2.0"]["hits_trap"], 0.99)
        self.assertGreater(rows["-0.04"]["reaches_goal"], 0.97)
        self.assertIsNone(rows["0.2"]["expected_moves"])
        self.assertAlmostEqual(rows["0.2"]["value"], 0.2 / (1 - 0.9), places=4)

    def test_simulation_matches_the_exact_answer(self) -> None:
        result = studies.simulate(episodes=40_000, seed=1)
        self.assertAlmostEqual(result["average_return"], 0.102, delta=0.01)
        self.assertAlmostEqual(result["reaches_goal"], 0.9767, delta=0.005)

    def test_sweeps_follow_gamma_only_when_the_task_never_ends(self) -> None:
        self.assertEqual(studies.sweeps_needed(0.9)["grid"], 49)
        long_run = studies.sweeps_needed(0.99)
        self.assertLess(long_run["grid"], 100)
        self.assertGreater(long_run["two_state"], 2000)


if __name__ == "__main__":
    unittest.main()
