"""One maze, three kinds of AI: a fixed rule, search with a map, and learning by trial and error.

Also runs four search strategies on 1,000 random mazes, because one maze cannot compare algorithms.
Standard library only.
"""

from __future__ import annotations

import heapq
import json
import random
import statistics
from pathlib import Path

import grid_search as g

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = 20
EPISODES = 400
MOVE_LIMIT = 2000
ALPHA, EPSILON = 0.5, 0.1
MAZES, SIZE, WALL_SHARE = 1000, 31, 0.30


def step(grid, cell, move):
    """Move if the target is open; otherwise stay."""
    row, col = cell[0] + move[0], cell[1] + move[1]
    if 0 <= row < len(grid) and 0 <= col < len(grid[0]) and grid[row][col] != "#":
        return row, col
    return cell


def go_towards(grid, start, goal):
    """Simplest rule: go down when possible, otherwise right. Returns moves, or None if stuck."""
    cell, moves = start, 0
    while cell != goal:
        nxt = step(grid, cell, (1, 0))
        if nxt == cell:
            nxt = step(grid, cell, (0, 1))
        if nxt == cell:
            return None
        cell, moves = nxt, moves + 1
    return moves


def wall_follower(grid, start, goal, limit=100_000):
    """Keep one hand on the wall. The agent sees only the four cells beside it."""
    turns = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    heading, cell, path = 2, start, [start]
    while cell != goal and len(path) <= limit:
        for turn in (1, 0, 3, 2):
            direction = (heading + turn) % 4
            nxt = step(grid, cell, turns[direction])
            if nxt != cell:
                heading, cell = direction, nxt
                path.append(cell)
                break
        else:
            return None
    return path if cell == goal else None


def depth_first(grid, start, goal):
    """Depth-first search that follows one branch to its end and then backtracks."""
    path, seen, expanded = [(start, iter(list(g.neighbors(grid, start))))], {start}, 1
    while path:
        if path[-1][0] == goal:
            return {"expanded": expanded, "steps": len(path) - 1, "path": [cell for cell, _ in path]}
        for nxt in path[-1][1]:
            if nxt not in seen:
                seen.add(nxt)
                expanded += 1
                path.append((nxt, iter(list(g.neighbors(grid, nxt)))))
                break
        else:
            path.pop()
    raise ValueError("goal unreachable")


def a_star(grid, start, goal):
    """Best-first search on steps so far plus the straight-line grid distance left. Ties prefer less distance left."""
    heap, parent, cost, done, count = [(g.manhattan(start, goal), 0, 0, start)], {start: None}, {start: 0}, [], 0
    closed = set()
    while heap:
        _, _, _, cell = heapq.heappop(heap)
        if cell in closed:
            continue
        closed.add(cell)
        done.append(cell)
        if cell == goal:
            path = g.reconstruct(parent, start, goal)
            return {"expanded": len(done), "steps": len(path) - 1, "path": path, "explored": done}
        for nxt in g.neighbors(grid, cell):
            if nxt not in cost or cost[cell] + 1 < cost[nxt]:
                cost[nxt], parent[nxt] = cost[cell] + 1, cell
                left, count = g.manhattan(nxt, goal), count + 1
                heapq.heappush(heap, (cost[nxt] + left, left, count, nxt))
    raise ValueError("goal unreachable")


def follow(grid, values, start, goal):
    """Walk with the best-valued move each time. None if the agent never arrives."""
    cell, path, seen = start, [start], {start}
    while cell != goal:
        cell = step(grid, cell, g.MOVES[max(range(4), key=lambda a: values[cell][a])])
        if cell in seen:
            return None
        seen.add(cell)
        path.append(cell)
    return path


def learn(grid, start, goal, rng, values=None, episodes=EPISODES):
    """Q-learning, one point lost per move. Reports when the learned route becomes shortest and stays so."""
    if values is None:
        values = {(r, c): [0.0] * 4 for r in range(len(grid)) for c in range(len(grid[0]))}
    shortest = g.bfs(grid, start, goal)["steps"]
    total, history, first, visits = 0, [], None, dict.fromkeys(values, 0)
    for _ in range(episodes):
        cell, moves = start, 0
        while cell != goal and moves < MOVE_LIMIT:
            if rng.random() < EPSILON:
                action = rng.randrange(4)
            else:
                best = max(values[cell])
                action = rng.choice([a for a in range(4) if values[cell][a] == best])
            nxt = step(grid, cell, g.MOVES[action])
            target = -1.0 if nxt == goal else -1.0 + max(values[nxt])
            values[cell][action] += ALPHA * (target - values[cell][action])
            cell, moves = nxt, moves + 1
            visits[cell] += 1
        total += moves
        if first is None:
            first = moves
        route = follow(grid, values, start, goal)
        history.append((total, moves, route is not None and len(route) - 1 == shortest))
    settled = None
    for index in range(len(history) - 1, -1, -1):
        if not history[index][2]:
            break
        settled = index
    return {
        "values": values,
        "visits": visits,
        "first_episode_moves": first,
        "episode_moves": [moves for _, moves, _ in history],
        "settled_episode": None if settled is None else settled + 1,
        "settled_moves": None if settled is None else history[settled][0],
    }


def middle(numbers):
    return {"median": statistics.median(numbers), "low": min(numbers), "high": max(numbers)}


def breaking_cells(grid, start, goal):
    """List the single cells whose closing breaks every shortest route but keeps the goal reachable."""
    options = []
    shortest = g.bfs(grid, start, goal)["steps"]
    for row in range(len(grid)):
        for col in range(len(grid[0])):
            if grid[row][col] != ".":
                continue
            trial = [line[:] for line in grid]
            trial[row][col] = "#"
            try:
                steps = g.bfs(trial, start, goal)["steps"]
            except ValueError:
                continue
            if steps > shortest:
                options.append((steps, (row, col), trial))
    return options


def one_maze_study() -> dict:
    grid = g.parse_grid(g.MAIN_GRID)
    start, goal = g.locate(grid, "S"), g.locate(grid, "G")
    options = breaking_cells(grid, start, goal)
    steps_after, blocked, changed = min(options)
    out = {
        "blocked_cell": list(blocked),
        "cells_that_break_every_shortest_route": [[steps, list(cell)] for steps, cell, _ in options],
        "original": {
            "down_or_right_rule": go_towards(grid, start, goal),
            "wall_follower_moves": len(wall_follower(grid, start, goal)) - 1,
            "wall_follower_path": [list(c) for c in wall_follower(grid, start, goal)],
            "search_steps": g.bfs(grid, start, goal)["steps"],
            "a_star": {k: v for k, v in a_star(grid, start, goal).items() if k in ("expanded", "steps")},
            "depth_first": {k: v for k, v in depth_first(grid, start, goal).items() if k in ("expanded", "steps")},
        },
        "changed": {
            "wall_follower_moves": len(wall_follower(changed, start, goal)) - 1,
            "search_steps": steps_after,
        },
    }
    first, settled, episodes, stuck, again, curves = [], [], [], 0, [], []
    for seed in range(SEEDS):
        rng = random.Random(seed)
        run = learn(grid, start, goal, rng)
        assert run["settled_moves"] is not None
        first.append(run["first_episode_moves"])
        settled.append(run["settled_moves"])
        episodes.append(run["settled_episode"])
        curves.append(run["episode_moves"])
        stuck += follow(changed, run["values"], start, goal) is None
        rerun = learn(changed, start, goal, rng, values=run["values"])
        assert rerun["settled_moves"] is not None
        again.append(rerun["settled_moves"])
    out["learning"] = {
        "seeds": SEEDS,
        "first_attempt_moves": middle(first),
        "attempts_until_shortest_for_good": middle(episodes),
        "moves_until_shortest_for_good": middle(settled),
        "stuck_after_change_without_retraining": stuck,
        "moves_to_recover_after_change": middle(again),
        "median_moves_by_attempt": [statistics.median(c[i] for c in curves) for i in range(100)],
    }
    return out


def random_maze(rng):
    while True:
        grid = [["#" if rng.random() < WALL_SHARE else "." for _ in range(SIZE)] for _ in range(SIZE)]
        grid[0][0], grid[-1][-1] = "S", "G"
        try:
            g.bfs(grid, (0, 0), (SIZE - 1, SIZE - 1))
        except ValueError:
            continue
        return grid


def many_mazes_study() -> dict:
    rng = random.Random(1)
    methods = {"breadth_first": g.bfs, "depth_first": depth_first, "greedy": g.greedy, "a_star": a_star}
    rows = {name: {"share": [], "extra": []} for name in methods}
    walker = []
    for _ in range(MAZES):
        grid = random_maze(rng)
        start, goal = (0, 0), (SIZE - 1, SIZE - 1)
        shortest = g.bfs(grid, start, goal)["steps"]
        opened = g.open_cells(grid)
        for name, method in methods.items():
            result = method(grid, start, goal)
            assert g.path_is_valid(grid, result["path"], start, goal)
            rows[name]["share"].append(result["expanded"] / opened)
            rows[name]["extra"].append(result["steps"] / shortest)
        walk = wall_follower(grid, start, goal)
        walker.append(None if walk is None else (len(walk) - 1) / shortest)
    out = {name: {
        "median_share_of_open_cells_expanded": round(statistics.median(row["share"]), 4),
        "shortest_route_found": sum(x == 1 for x in row["extra"]),
        "median_length_ratio": round(statistics.median(row["extra"]), 4),
        "worst_length_ratio": round(max(row["extra"]), 4),
    } for name, row in rows.items()}
    out["wall_follower"] = {
        "arrived": sum(w is not None for w in walker),
        "median_length_ratio": round(statistics.median(w for w in walker if w is not None), 4),
    }
    return {"mazes": MAZES, "size": SIZE, "wall_share": WALL_SHARE, "methods": out}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {"one_maze": one_maze_study(), "many_mazes": many_mazes_study()}
    for part, section in payload.items():
        for name, value in section.items():
            for key, row in (value.items() if isinstance(value, dict) else [("", value)]):
                print(part, name, key, row)
    (RESULTS / "approaches.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("wrote approaches.json")


if __name__ == "__main__":
    main()
