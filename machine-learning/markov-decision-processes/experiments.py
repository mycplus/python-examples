"""RL01 measurements: 5x5 gridworld, value iteration, policy iteration, slip and discount."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import mdp

RESULTS = Path(__file__).resolve().parent / "results"
GRID = 5
START = (0, 0)
GOAL = (4, 4)
TRAPS = ((1, 2), (2, 2))
ARROWS = mdp.ARROWS


def compare(ws: mdp.GridWorld, V_vi, p_vi, V_pi, p_pi) -> dict:
    diff = np.where(p_vi != p_pi)[0]
    qstar = ws.q_values(V_pi)
    gaps = [abs(float(qstar[p_vi[s], s]) - float(qstar[p_pi[s], s])) for s in diff]
    return {
        "max_value_diff": float(np.max(np.abs(V_vi - V_pi))),
        "policy_equal": bool(np.array_equal(p_vi, p_pi)),
        "policy_diff_states": len(diff),
        "policy_tie_gap": round(max(gaps), 10) if gaps else 0.0,
    }


def run(ws: mdp.GridWorld) -> dict:
    V_vi, p_vi, vi_iters, deltas = ws.value_iteration()
    V_pi, p_pi, pi_iters = ws.policy_iteration()
    cmp = compare(ws, V_vi, p_vi, V_pi, p_pi)
    return {
        "params": {"rows": ws.rows, "cols": ws.cols, "start": list(ws.start), "goal": list(ws.goal), "traps": [list(t) for t in sorted(ws.traps)], "gamma": ws.gamma, "slip": ws.slip, "step_cost": ws.step_cost},
        "start_value": round(float(V_pi[ws.idx(ws.start)]), 4),
        "goal_value": round(float(V_pi[ws.idx(ws.goal)]), 4),
        "trap_values": [round(float(V_pi[ws.idx(t)]), 4) for t in sorted(ws.traps)],
        "path": [list(c) for c in ws.path(p_pi)],
        "vi_iterations": vi_iters,
        "pi_iterations": pi_iters,
        **cmp,
        "residual": float(np.max(np.abs(V_vi - ws.q_values(V_vi).max(axis=0)))),
        "values": [[round(float(V_pi[ws.idx((r, c))]), 4) for c in range(ws.cols)] for r in range(ws.rows)],
        "policy": [[ARROWS[int(p_pi[ws.idx((r, c))])] for c in range(ws.cols)] for r in range(ws.rows)],
        "deltas": deltas,
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ws = mdp.GridWorld(GRID, GRID, START, GOAL, TRAPS, gamma=0.9, slip=0.2)
    main_run = run(ws)
    print("main start value", main_run["start_value"], "VI", main_run["vi_iterations"], "PI", main_run["pi_iterations"], "policy equal", main_run["policy_equal"], "max diff", main_run["max_value_diff"], "residual", main_run["residual"])
    print("path", main_run["path"])
    for row in main_run["values"]:
        print("values", row)
    for row in main_run["policy"]:
        print("policy", row)

    slip_rows = []
    for slip in (0.0, 0.1, 0.2, 0.3):
        result = run(mdp.GridWorld(GRID, GRID, START, GOAL, TRAPS, gamma=0.9, slip=slip))
        row = {"slip": slip, **{key: result[key] for key in ("start_value", "path", "vi_iterations", "pi_iterations", "policy_equal", "max_value_diff", "policy_diff_states", "policy_tie_gap", "residual")}}
        slip_rows.append(row)
        print("slip", row)

    gamma_rows = []
    convergence = {}
    for gamma in (0.5, 0.9, 0.99):
        result = run(mdp.GridWorld(GRID, GRID, START, GOAL, TRAPS, gamma=gamma, slip=0.2))
        row = {"gamma": gamma, **{key: result[key] for key in ("start_value", "path", "vi_iterations", "pi_iterations", "policy_equal", "max_value_diff", "policy_diff_states", "policy_tie_gap", "residual")}}
        gamma_rows.append(row)
        convergence[str(gamma)] = [float(value) for value in result["deltas"]]
        print("gamma", row)

    payload = {
        "settings": {"rows": GRID, "cols": GRID, "start": list(START), "goal": list(GOAL), "traps": [list(t) for t in TRAPS], "step_cost": -0.04, "goal_reward": 1.0, "trap_reward": -1.0, "tolerance": 1e-12},
        "main": main_run,
        "slip_rows": slip_rows,
        "gamma_rows": gamma_rows,
        "convergence": convergence,
    }
    (RESULTS / "mdp.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote mdp.json")


if __name__ == "__main__":
    main()
