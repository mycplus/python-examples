"""Tests for the side-by-side trainer and the claims made from it."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import many_agents as many


class TestManyAgents(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = many.GridWorld()
        cls.exact_v, cls.exact_q = cls.env.optimal()

    def test_next_states_match_the_transition_model(self) -> None:
        table = many.next_states(self.env)
        for s in range(self.env.n):
            if s in self.env.terminal:
                continue
            for a in range(4):
                chances = np.zeros(self.env.n)
                for k, p in enumerate((0.8, 0.1, 0.1)):
                    chances[table[s, a, k]] += p
                np.testing.assert_allclose(chances, self.env.P[a, s])

    def test_scoring_the_exact_table(self) -> None:
        result = many.score(self.env, self.exact_q[None])
        self.assertAlmostEqual(float(result["value"][0]), 0.102, places=4)
        self.assertAlmostEqual(float(result["goal"][0]), 0.9767, places=4)
        self.assertAlmostEqual(float(result["moves"][0]), 10.12, places=2)

    def test_agents_learn_a_safe_but_slightly_worse_policy(self) -> None:
        run = many.train(self.env, 2000, agents=60, seed=3)
        result = many.score(self.env, run["q"])
        self.assertGreater(result["goal"].mean(), 0.985)
        self.assertLess(result["value"].mean(), 0.102)
        self.assertGreater(result["value"].mean(), 0.09)

    def test_random_behaviour_still_teaches_a_good_policy(self) -> None:
        run = many.train(self.env, 2000, epsilon=(1.0, 1.0, 0), agents=60, seed=4)
        self.assertLess(run["goals_late"].mean(), 0.15)
        self.assertGreater(many.score(self.env, run["q"])["goal"].mean(), 0.93)

    def test_visits_count_every_move(self) -> None:
        run = many.train(self.env, 50, agents=10)
        np.testing.assert_array_equal(run["visits"].sum(axis=(1, 2)), run["moves"])

    def test_a_learning_rate_of_one_is_worse(self) -> None:
        good = many.score(self.env, many.train(self.env, 1000, agents=60)["q"])["value"].mean()
        bad = many.score(self.env, many.train(self.env, 1000, alpha=1.0, agents=60)["q"])["value"].mean()
        self.assertGreater(good, bad + 0.05)


if __name__ == "__main__":
    unittest.main()
