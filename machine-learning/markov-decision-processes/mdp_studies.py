"""RL01 follow-up: what the optimal policy does in the world, not only what it is worth.

For a fixed policy the grid is a Markov chain, so the chance of ending in the goal or a trap and the expected number
of moves follow from one linear solve. A simulation of 1,000,000 episodes checks the main case.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import hand_check
from mdp import ARROWS, GridWorld

RESULTS = Path(__file__).resolve().parent / "results"


def draw(world: GridWorld, policy: np.ndarray) -> list[str]:
    rows = []
    for r in range(world.rows):
        cells = []
        for c in range(world.cols):
            if (r, c) == world.goal:
                cells.append("G")
            elif (r, c) in world.traps:
                cells.append("X")
            else:
                cells.append(ARROWS[int(policy[world.idx((r, c))])])
        rows.append("".join(cells))
    return rows


def outcome(world: GridWorld, policy: np.ndarray) -> dict:
    """Exact chances of ending in the goal or a trap, and expected moves. None if the agent never has to stop."""
    live = [s for s in range(world.n) if s not in world.terminal]
    step = np.array([world.P[int(policy[s]), s] for s in range(world.n)])
    reachable, frontier = {world.idx(world.start)}, [world.idx(world.start)]
    while frontier:
        for nxt in np.flatnonzero(step[frontier.pop()]):
            if int(nxt) not in reachable:
                reachable.add(int(nxt))
                frontier.append(int(nxt))
    value = round(float(world.evaluate(policy)[world.idx(world.start)]), 4)
    if not reachable & world.terminal:
        return {"value": value, "reaches_goal": 0.0, "hits_trap": 0.0, "expected_moves": None}
    keep = [s for s in live if s in reachable]
    visits = np.linalg.solve((np.eye(len(keep)) - step[np.ix_(keep, keep)]).T, np.eye(len(keep))[keep.index(world.idx(world.start))])
    return {
        "value": value,
        "reaches_goal": round(float(visits @ step[keep, world.idx(world.goal)]), 4),
        "hits_trap": round(float(visits @ step[np.ix_(keep, sorted(world.trap_ids))].sum(axis=1)), 4),
        "expected_moves": round(float(visits.sum()), 2),
    }


def solve(**settings) -> tuple[GridWorld, np.ndarray]:
    world = GridWorld(**settings)
    return world, world.policy_iteration()[1]


def sweep(name: str, values: tuple) -> dict:
    out = {}
    for value in values:
        world, policy = solve(**{name: value})
        out[str(value)] = {**outcome(world, policy), "policy": draw(world, policy), "route_moves": len(world.path(policy)) - 1}
    return out


def ignoring_slip() -> dict:
    """Plan as if every move succeeds, then act where 20 percent of moves slip."""
    planned = GridWorld(slip=0.0)
    real = GridWorld(slip=0.2)
    return {
        "plan_from_policy_iteration": outcome(real, planned.policy_iteration()[1]),
        "plan_from_value_iteration": outcome(real, planned.value_iteration()[1]),
        "plan_with_slip": outcome(real, real.policy_iteration()[1]),
    }


def simulate(episodes: int = 1_000_000, seed: int = 0) -> dict:
    world, policy = solve()
    rng = np.random.default_rng(seed)
    cumulative = np.array([np.cumsum(world.P[int(policy[s]), s]) for s in range(world.n)])
    goal, traps, terminal = world.idx(world.goal), sorted(world.trap_ids), sorted(world.terminal)
    state = np.full(episodes, world.idx(world.start))
    returns, moves, weight = np.zeros(episodes), np.zeros(episodes), 1.0
    active = np.ones(episodes, dtype=bool)
    while active.any():
        here = state[active]
        nxt = (rng.random(len(here))[:, None] > cumulative[here]).sum(axis=1)
        returns[active] += weight * (world.step_cost + (nxt == goal) - np.isin(nxt, traps))
        moves[active] += 1
        state[active] = nxt
        active[active] = ~np.isin(nxt, terminal)
        weight *= world.gamma
    return {
        "episodes": episodes,
        "average_return": round(float(returns.mean()), 4),
        "standard_error": round(float(returns.std() / np.sqrt(episodes)), 4),
        "reaches_goal": round(float(np.mean(state == goal)), 4),
        "average_moves": round(float(moves.mean()), 2),
        "return_middle_90_percent": [round(float(q), 4) for q in np.quantile(returns, [0.05, 0.95])],
    }


def sweeps_needed(gamma: float, tol: float = 1e-12) -> dict:
    """Value-iteration sweeps on the grid, which ends, and on the two-state MDP, which never does."""
    grid = GridWorld(gamma=gamma).value_iteration(tol)[2]
    values, count = {"A": 0.0, "B": 0.0}, 0
    while True:
        count += 1
        new = {state: max(reward + gamma * sum(p * values[t] for t, p in nxt.items())
                          for (s, _), (reward, nxt) in hand_check.TRANSITIONS.items() if s == state) for state in values}
        change = max(abs(new[s] - values[s]) for s in values)
        values = new
        if change < tol:
            break
    return {"grid": grid, "two_state": count}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "slip": sweep("slip", (0.0, 0.1, 0.2, 0.3)),
        "ignoring_slip": ignoring_slip(),
        "gamma": sweep("gamma", (0.5, 0.9, 0.99)),
        "step_cost": sweep("step_cost", (-2.0, -0.5, -0.2, -0.04, 0.0, 0.1, 0.2)),
        "simulation": simulate(),
        "sweeps": {str(gamma): sweeps_needed(gamma) for gamma in (0.5, 0.9, 0.99)},
    }
    for part, section in payload.items():
        for name, row in section.items():
            print(part, name, row)
    (RESULTS / "mdp_studies.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("wrote mdp_studies.json")


if __name__ == "__main__":
    main()
