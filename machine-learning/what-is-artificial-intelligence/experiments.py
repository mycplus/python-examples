"""F01 measurements: BFS, DFS and greedy best-first on an 11x11 grid."""

from __future__ import annotations

import json
from pathlib import Path

import grid_search as g

RESULTS = Path(__file__).resolve().parent / "results"


def summarize(result: dict) -> dict:
    return {
        "expanded": result["expanded"],
        "steps": result["steps"],
        "path": [list(cell) for cell in result["path"]],
        "explored": [list(cell) for cell in result["explored"]],
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    grid = g.parse_grid(g.MAIN_GRID)
    start = g.locate(grid, "S")
    goal = g.locate(grid, "G")
    rows, cols = len(grid), len(grid[0])
    opened = g.open_cells(grid)
    print("grid", rows, "x", cols, "open cells", opened, "walls", rows * cols - opened)
    print("start", start, "goal", goal, "manhattan", g.manhattan(start, goal))

    results = {}
    for name, fn in (("bfs", g.bfs), ("dfs", g.dfs), ("greedy", g.greedy)):
        result = fn(grid, start, goal)
        valid = g.path_is_valid(grid, result["path"], start, goal)
        print(name, "expanded", result["expanded"], "steps", result["steps"], "valid path", valid)
        results[name] = summarize(result)

    alt = g.greedy(grid, start, goal, g.ALT_MOVES)
    print("greedy alternate move order", "expanded", alt["expanded"], "steps", alt["steps"], "valid path", g.path_is_valid(grid, alt["path"], start, goal))
    results["greedy_alt"] = summarize(alt)
    print("bfs covers every open cell", len(results["bfs"]["explored"]) == opened)
    print("greedy path", results["greedy"]["path"])

    payload = {
        "main": {
            "rows": rows,
            "cols": cols,
            "open_cells": opened,
            "walls": rows * cols - opened,
            "start": list(start),
            "goal": list(goal),
            "manhattan": g.manhattan(start, goal),
            "layout": list(g.MAIN_GRID),
            "algorithms": results,
            "bfs_covers_all_open": len(results["bfs"]["explored"]) == opened,
        }
    }
    (RESULTS / "grid_search.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote grid_search.json")


if __name__ == "__main__":
    main()
