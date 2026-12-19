"""Hand check: a 5x5 maze traced with breadth-first, depth-first and greedy search."""

from __future__ import annotations

import json
from pathlib import Path

import grid_search as g

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    grid = g.parse_grid(g.HAND_GRID)
    start = g.locate(grid, "S")
    goal = g.locate(grid, "G")
    print("grid", len(grid), "x", len(grid[0]), "open cells", g.open_cells(grid), "manhattan", g.manhattan(start, goal))
    print("\n".join(g.HAND_GRID))
    results = {}
    for name, fn in (("bfs", g.bfs), ("dfs", g.dfs), ("greedy", g.greedy)):
        result = fn(grid, start, goal)
        results[name] = {
            "expanded": result["expanded"],
            "steps": result["steps"],
            "path": [list(cell) for cell in result["path"]],
        }
        print(name, "expanded", result["expanded"], "steps", result["steps"])
        print("path", result["path"])
    bfs_result = g.bfs(grid, start, goal)
    print("bfs expansion order", bfs_result["explored"])
    print("bfs covers every open cell", len(bfs_result["explored"]) == g.open_cells(grid))
    print("bfs path on edges", [list(cell) for cell in bfs_result["path"]])

    payload = {
        "rows": len(grid),
        "cols": len(grid[0]),
        "open_cells": g.open_cells(grid),
        "start": list(start),
        "goal": list(goal),
        "manhattan": g.manhattan(start, goal),
        "layout": list(g.HAND_GRID),
        "algorithms": results,
        "bfs_expansion_order": [list(cell) for cell in bfs_result["explored"]],
        "bfs_covers_all_open": len(bfs_result["explored"]) == g.open_cells(grid),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
