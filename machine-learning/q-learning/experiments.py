"""RL02 measurements: tabular Q-learning on the 5x5 gridworld, 20 seeds and ablations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import qlearning as ql

RESULTS = Path(__file__).resolve().parent / "results"
CHECKPOINTS = (50, 100, 250, 500, 1000, 2000)
MAIN_SEEDS = list(range(20))
ABLATION_SEEDS = list(range(10))


def stats(values: list[float]) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    env = ql.GridWorld()
    V_star, Q_star = env.optimal()
    optimal_policy = env.greedy_policy(Q_star)
    optimal_path = env.path(optimal_policy)
    print("exact start", round(float(V_star[0]), 4), "path", optimal_path)

    runs = []
    for seed in MAIN_SEEDS:
        runs.append(ql.train_q_learning(env, seed, episodes=2000, checkpoints=CHECKPOINTS))

    finals = []
    for run in runs:
        final = run["final"]
        visits = np.array(final["visits"])
        q = np.array(final["final_q"])
        error = np.abs(q - Q_star)
        s, a = np.unravel_index(int(np.argmax(error)), error.shape)
        finals.append({
            "seed": final["seed"],
            "greedy_start": final["greedy_start"],
            "gap_to_optimal": final["gap_to_optimal"],
            "policy_match": final["policy_match"],
            "q_error_max": final["q_error_max"],
            "q_error_mean": final["q_error_mean"],
            "q_error_max_state": int(s),
            "q_error_max_action": int(a),
            "q_error_max_visits": int(visits[s, a]),
            "path": final["path"],
            "success_last200": round(float(np.mean(run["successes"][-200:])), 4),
            "steps_last200": round(float(np.mean(run["steps"][-200:])), 4),
            "traps_last200": int(np.sum(run["traps"][-200:])),
            "return_last200": round(float(np.mean(run["returns"][-200:])), 4),
        })
    summary = {key: stats([row[key] for row in finals]) for key in ("greedy_start", "gap_to_optimal", "policy_match", "q_error_max", "q_error_mean", "success_last200", "steps_last200", "return_last200")}
    print("finals summary", summary)

    # Checkpoint means and standard deviations across seeds.
    checkpoint_rows = []
    for index, episode in enumerate(CHECKPOINTS):
        rows = [run["checkpoints"][index] for run in runs]
        checkpoint_rows.append({
            "episode": episode,
            "greedy_start_mean": round(float(np.mean([r["greedy_start"] for r in rows])), 4),
            "greedy_start_std": round(float(np.std([r["greedy_start"] for r in rows])), 4),
            "policy_match_mean": round(float(np.mean([r["policy_match"] for r in rows])), 4),
            "policy_match_std": round(float(np.std([r["policy_match"] for r in rows])), 4),
            "q_error_max_mean": round(float(np.mean([r["q_error_max"] for r in rows])), 4),
            "q_error_mean_mean": round(float(np.mean([r["q_error_mean"] for r in rows])), 4),
        })
    print("checkpoints", checkpoint_rows)

    returns = np.array([run["returns"] for run in runs])
    successes = np.array([run["successes"] for run in runs])
    steps = np.array([run["steps"] for run in runs])
    traps = np.array([run["traps"] for run in runs])
    curve = {
        "episodes": list(range(1, 2001)),
        "returns_mean": [round(float(v), 4) for v in returns.mean(axis=0)],
        "returns_std": [round(float(v), 4) for v in returns.std(axis=0)],
        "success_mean": [round(float(v), 4) for v in successes.mean(axis=0)],
        "steps_mean": [round(float(v), 4) for v in steps.mean(axis=0)],
        "traps_mean": [round(float(v), 4) for v in traps.mean(axis=0)],
    }

    seed0 = runs[0]["final"]
    seed0_visits = np.array(seed0["visits"])
    seed0_q = np.array(seed0["final_q"])
    seed0_error = np.abs(seed0_q - Q_star)
    s0, a0 = np.unravel_index(int(np.argmax(seed0_error)), seed0_error.shape)
    learned_v = np.max(seed0_q, axis=1)
    learned_v_grid = [[round(float(learned_v[env.idx((r, c))]), 4) for c in range(5)] for r in range(5)]
    optimal_v_grid = [[round(float(V_star[env.idx((r, c))]), 4) for c in range(5)] for r in range(5)]
    seed0_detail = {
        "seed": 0,
        "greedy_start": seed0["greedy_start"],
        "gap_to_optimal": seed0["gap_to_optimal"],
        "policy_match": seed0["policy_match"],
        "q_error_max": seed0["q_error_max"],
        "q_error_max_state": int(s0),
        "q_error_max_state_rc": list(env.cell(int(s0))),
        "q_error_max_action": int(a0),
        "q_error_max_visits": int(seed0_visits[s0, a0]),
        "path": seed0["path"],
        "policy": seed0["final_policy"],
        "final_q": seed0["final_q"],
        "visits": seed0["visits"],
        "learned_v_grid": learned_v_grid,
        "q_start": [round(float(v), 4) for v in seed0_q[0]],
        "q_star_start": [round(float(v), 4) for v in Q_star[0]],
        "returns": [round(float(v), 4) for v in runs[0]["returns"]],
        "successes": [int(v) for v in runs[0]["successes"]],
    }

    def ablation(label: str, alpha: float = 0.1, gamma: float = 0.9, eps_start: float = 1.0, eps_end: float = 0.05, decay: int = 500) -> dict:
        e = ql.GridWorld(gamma=gamma)
        v_star, _ = e.optimal()
        rows = []
        for seed in ABLATION_SEEDS:
            final = ql.train_q_learning(e, seed, episodes=1000, alpha=alpha, gamma=gamma, epsilon_start=eps_start, epsilon_end=eps_end, decay_episodes=decay)["final"]
            rows.append(final)
        exact = round(float(v_star[0]), 4)
        return {
            "label": label,
            "alpha": alpha,
            "gamma": gamma,
            "epsilon_start": eps_start,
            "epsilon_end": eps_end,
            "decay_episodes": decay,
            "exact_start": exact,
            "greedy_start_mean": round(float(np.mean([r["greedy_start"] for r in rows])), 4),
            "gap_mean": round(float(np.mean([r["gap_to_optimal"] for r in rows])), 4),
            "gap_std": round(float(np.std([r["gap_to_optimal"] for r in rows])), 4),
            "policy_match_mean": round(float(np.mean([r["policy_match"] for r in rows])), 4),
            "q_error_max_mean": round(float(np.mean([r["q_error_max"] for r in rows])), 4),
            "q_error_mean_mean": round(float(np.mean([r["q_error_mean"] for r in rows])), 4),
        }

    alpha_rows = [ablation(f"alpha {alpha}", alpha=alpha) for alpha in (0.01, 0.05, 0.1, 0.5)]
    gamma_rows = [ablation(f"gamma {gamma}", gamma=gamma) for gamma in (0.5, 0.9, 0.99)]
    exploration_rows = [
        ablation("decay 1.0 to 0.05 over 500"),
        ablation("fixed 0.1", eps_start=0.1, eps_end=0.1, decay=0),
        ablation("fixed 0.3", eps_start=0.3, eps_end=0.3, decay=0),
    ]
    print("alpha", alpha_rows)
    print("gamma", gamma_rows)
    print("exploration", exploration_rows)

    payload = {
        "settings": {"rows": 5, "cols": 5, "start": [0, 0], "goal": [4, 4], "traps": [[1, 2], [2, 2]], "step_cost": -0.04, "goal_reward": 1.0, "trap_reward": -1.0, "slip": 0.2, "gamma": 0.9},
        "reference": {"greedy_start": round(float(V_star[0]), 4), "v_grid": optimal_v_grid, "q_star": [[round(float(v), 4) for v in row] for row in Q_star], "policy": [int(v) for v in optimal_policy], "path": [list(c) for c in optimal_path], "nonterminal_states": len([s for s in range(env.n) if s not in env.terminal])},
        "main": {"seeds": len(MAIN_SEEDS), "episodes": 2000, "alpha": 0.1, "gamma": 0.9, "epsilon_start": 1.0, "epsilon_end": 0.05, "decay_episodes": 500, "max_steps": 100, "finals": finals, "summary": summary, "checkpoints": checkpoint_rows, "curve": curve},
        "seed0": seed0_detail,
        "hyper": {"seeds": len(ABLATION_SEEDS), "episodes": 1000, "alpha_rows": alpha_rows, "gamma_rows": gamma_rows, "exploration_rows": exploration_rows},
    }
    (RESULTS / "qlearning.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote qlearning.json")


if __name__ == "__main__":
    main()
