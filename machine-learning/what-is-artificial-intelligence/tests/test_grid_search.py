"""Tests for the grid search agents and the hand-check maze."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import grid_search as g


class TestGrid(unittest.TestCase):
    def test_grid_properties(self) -> None:
        grid = g.parse_grid(g.MAIN_GRID)
        self.assertEqual((len(grid), len(grid[0])), (11, 11))
        self.assertEqual(g.open_cells(grid), 91)
        self.assertEqual(11 * 11 - g.open_cells(grid), 30)
        self.assertEqual(g.locate(grid, "S"), (0, 0))
        self.assertEqual(g.locate(grid, "G"), (10, 10))
        self.assertEqual(g.manhattan((0, 0), (10, 10)), 20)
        hand = g.parse_grid(g.HAND_GRID)
        self.assertEqual((len(hand), len(hand[0])), (5, 5))
        self.assertEqual(g.open_cells(hand), 19)
        self.assertEqual(g.manhattan((0, 0), (4, 4)), 8)


class TestMainGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.grid = g.parse_grid(g.MAIN_GRID)
        cls.start = g.locate(cls.grid, "S")
        cls.goal = g.locate(cls.grid, "G")
        cls.bfs = g.bfs(cls.grid, cls.start, cls.goal)
        cls.dfs = g.dfs(cls.grid, cls.start, cls.goal)
        cls.greedy = g.greedy(cls.grid, cls.start, cls.goal)
        cls.greedy_alt = g.greedy(cls.grid, cls.start, cls.goal, g.ALT_MOVES)

    def test_paths_are_valid(self) -> None:
        for result in (self.bfs, self.dfs, self.greedy, self.greedy_alt):
            self.assertTrue(g.path_is_valid(self.grid, result["path"], self.start, self.goal))
            self.assertEqual(result["steps"], len(result["path"]) - 1)

    def test_bfs_is_optimal_and_exhaustive(self) -> None:
        self.assertEqual(self.bfs["steps"], 20)
        self.assertEqual(self.bfs["steps"], g.manhattan(self.start, self.goal))
        self.assertEqual(self.bfs["expanded"], 91)
        self.assertEqual(len(self.bfs["explored"]), g.open_cells(self.grid))

    def test_dfs_metrics(self) -> None:
        self.assertEqual(self.dfs["expanded"], 70)
        self.assertEqual(self.dfs["steps"], 28)
        self.assertGreater(self.dfs["steps"], self.bfs["steps"])

    def test_greedy_metrics(self) -> None:
        self.assertEqual(self.greedy["expanded"], 34)
        self.assertEqual(self.greedy["steps"], 28)
        self.assertEqual(self.greedy_alt["expanded"], 34)
        self.assertEqual(self.greedy_alt["steps"], 28)
        self.assertTrue(g.path_is_valid(self.grid, self.greedy_alt["path"], self.start, self.goal))

    def test_greedy_trades_optimality_for_expansions(self) -> None:
        self.assertGreater(self.greedy["steps"], self.bfs["steps"])
        self.assertLess(self.greedy["expanded"], self.bfs["expanded"])
        self.assertEqual(self.greedy["steps"], self.dfs["steps"])

    def test_no_path_beats_manhattan(self) -> None:
        for result in (self.bfs, self.dfs, self.greedy):
            self.assertGreaterEqual(result["steps"], g.manhattan(self.start, self.goal))

    def test_repeatable(self) -> None:
        again = g.bfs(self.grid, self.start, self.goal)
        self.assertEqual(again["path"], self.bfs["path"])
        self.assertEqual(again["explored"], self.bfs["explored"])


class TestHandGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.grid = g.parse_grid(g.HAND_GRID)
        cls.start = g.locate(cls.grid, "S")
        cls.goal = g.locate(cls.grid, "G")

    def test_hand_metrics(self) -> None:
        self.assertEqual(g.bfs(self.grid, self.start, self.goal)["expanded"], 19)
        self.assertEqual(g.bfs(self.grid, self.start, self.goal)["steps"], 8)
        self.assertEqual(g.dfs(self.grid, self.start, self.goal)["expanded"], 17)
        self.assertEqual(g.dfs(self.grid, self.start, self.goal)["steps"], 16)
        self.assertEqual(g.greedy(self.grid, self.start, self.goal)["expanded"], 9)
        self.assertEqual(g.greedy(self.grid, self.start, self.goal)["steps"], 8)

    def test_hand_path(self) -> None:
        expected = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)]
        self.assertEqual(g.bfs(self.grid, self.start, self.goal)["path"], expected)
        self.assertEqual(g.greedy(self.grid, self.start, self.goal)["path"], expected)

    def test_hand_expansion_order(self) -> None:
        expected = [
            (0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (3, 0), (2, 1), (0, 3), (4, 0), (2, 2),
            (0, 4), (4, 1), (2, 3), (1, 4), (4, 2), (2, 4), (4, 3), (3, 4), (4, 4),
        ]
        self.assertEqual(g.bfs(self.grid, self.start, self.goal)["explored"], expected)


if __name__ == "__main__":
    unittest.main()
