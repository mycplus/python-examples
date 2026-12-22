"""Tests for the rule, search and learning agents and the random-maze comparison."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import approaches as a
import grid_search as g


class TestAgents(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.grid = g.parse_grid(g.MAIN_GRID)
        cls.start, cls.goal = (0, 0), (10, 10)

    def test_simple_rule_gets_stuck(self) -> None:
        self.assertIsNone(a.go_towards(self.grid, self.start, self.goal))

    def test_wall_follower_arrives_with_legal_moves(self) -> None:
        path = a.wall_follower(self.grid, self.start, self.goal)
        self.assertTrue(g.path_is_valid(self.grid, path, self.start, self.goal))
        self.assertEqual(len(path) - 1, 50)

    def test_a_star_is_shortest_with_fewer_cells(self) -> None:
        result = a.a_star(self.grid, self.start, self.goal)
        self.assertEqual((result["steps"], result["expanded"]), (20, 39))

    def test_depth_first_backtracks(self) -> None:
        result = a.depth_first(self.grid, self.start, self.goal)
        self.assertTrue(g.path_is_valid(self.grid, result["path"], self.start, self.goal))
        self.assertEqual((result["steps"], result["expanded"]), (44, 72))

    def test_learning_reaches_the_shortest_route_then_fails_on_a_new_wall(self) -> None:
        run = a.learn(self.grid, self.start, self.goal, random.Random(0))
        route = a.follow(self.grid, run["values"], self.start, self.goal)
        self.assertTrue(g.path_is_valid(self.grid, route, self.start, self.goal))
        self.assertEqual(len(route) - 1, 20)
        steps, cell, changed = min(a.breaking_cells(self.grid, self.start, self.goal))
        self.assertEqual((steps, cell), (22, (3, 5)))
        self.assertIsNone(a.follow(changed, run["values"], self.start, self.goal))

    def test_visits_count_every_move(self) -> None:
        run = a.learn(self.grid, self.start, self.goal, random.Random(1), episodes=30)
        self.assertEqual(sum(run["visits"].values()), sum(run["episode_moves"]))


class TestManyMazes(unittest.TestCase):
    def test_guarantees_hold_on_random_mazes(self) -> None:
        rng = random.Random(9)
        for _ in range(60):
            grid = a.random_maze(rng)
            goal = (a.SIZE - 1, a.SIZE - 1)
            shortest = g.bfs(grid, (0, 0), goal)["steps"]
            self.assertEqual(a.a_star(grid, (0, 0), goal)["steps"], shortest)
            self.assertGreaterEqual(g.greedy(grid, (0, 0), goal)["steps"], shortest)
            self.assertIsNotNone(a.wall_follower(grid, (0, 0), goal))


if __name__ == "__main__":
    unittest.main()
