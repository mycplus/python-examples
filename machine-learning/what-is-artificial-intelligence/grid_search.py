"""Grid search agents: breadth-first, depth-first and greedy best-first."""

from __future__ import annotations

import heapq
import itertools
from collections import deque

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ALT_MOVES = [(0, 1), (1, 0), (0, -1), (-1, 0)]

MAIN_GRID = (
    "S...#.###..",
    "...........",
    "......#.#..",
    "...........",
    ".#...#....#",
    ".#.#.#.#.#.",
    "...###..##.",
    ".##..#.....",
    ".###.......",
    "..#....#...",
    "##.......#G",
)

HAND_GRID = (
    "S....",
    ".###.",
    ".....",
    ".###.",
    "....G",
)


def parse_grid(lines: tuple[str, ...]) -> list[list[str]]:
    return [list(row) for row in lines]


def locate(grid: list[list[str]], symbol: str) -> tuple[int, int]:
    for row, line in enumerate(grid):
        for col, cell in enumerate(line):
            if cell == symbol:
                return row, col
    raise ValueError(f"no {symbol} in grid")


def open_cells(grid: list[list[str]]) -> int:
    return sum(1 for row in grid for cell in row if cell != "#")


def neighbors(grid: list[list[str]], node: tuple[int, int], moves: list[tuple[int, int]] = MOVES):
    rows, cols = len(grid), len(grid[0])
    for dr, dc in moves:
        nr, nc = node[0] + dr, node[1] + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#":
            yield nr, nc


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reconstruct(parent: dict, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1]


def bfs(grid: list[list[str]], start: tuple[int, int], goal: tuple[int, int]) -> dict:
    queue = deque([start])
    parent = {start: None}
    explored: list[tuple[int, int]] = []
    while queue:
        node = queue.popleft()
        explored.append(node)
        if node == goal:
            path = reconstruct(parent, start, goal)
            return {"expanded": len(explored), "path": path, "steps": len(path) - 1, "explored": explored}
        for nxt in neighbors(grid, node):
            if nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)
    raise ValueError("goal unreachable")


def dfs(grid: list[list[str]], start: tuple[int, int], goal: tuple[int, int]) -> dict:
    """Stack search that marks cells when they are pushed. See approaches.depth_first for the backtracking version."""
    stack = [start]
    parent = {start: None}
    explored: list[tuple[int, int]] = []
    while stack:
        node = stack.pop()
        explored.append(node)
        if node == goal:
            path = reconstruct(parent, start, goal)
            return {"expanded": len(explored), "path": path, "steps": len(path) - 1, "explored": explored}
        for nxt in neighbors(grid, node):
            if nxt not in parent:
                parent[nxt] = node
                stack.append(nxt)
    raise ValueError("goal unreachable")


def greedy(
    grid: list[list[str]],
    start: tuple[int, int],
    goal: tuple[int, int],
    moves: list[tuple[int, int]] = MOVES,
) -> dict:
    heap = [(manhattan(start, goal), 0, start)]
    parent = {start: None}
    counter = 1
    explored: list[tuple[int, int]] = []
    while heap:
        _, _, node = heapq.heappop(heap)
        explored.append(node)
        if node == goal:
            path = reconstruct(parent, start, goal)
            return {"expanded": len(explored), "path": path, "steps": len(path) - 1, "explored": explored}
        for nxt in neighbors(grid, node, moves):
            if nxt not in parent:
                parent[nxt] = node
                heapq.heappush(heap, (manhattan(nxt, goal), counter, nxt))
                counter += 1
    raise ValueError("goal unreachable")


def path_is_valid(grid: list[list[str]], path: list[tuple[int, int]], start, goal) -> bool:
    if path[0] != start or path[-1] != goal:
        return False
    if any(grid[row][col] == "#" for row, col in path):
        return False
    return all(manhattan(a, b) == 1 for a, b in itertools.pairwise(path))
