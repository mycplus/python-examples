"""SUP06: evaluate RL agents across 50 seeds, with intervals, seed budgets and paired comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import rl_core as core

SEEDS = tuple(range(50))
BOOTSTRAP = 5000
SUBSET_DRAWS = 2000
CLIFF_EPISODES = 500
FLOOR_EPISODES = 2000


def describe(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": round(float(array.mean()), 4),
        "sd": round(float(array.std(ddof=1)), 4),
        "median": round(float(np.median(array)), 4),
        "min": round(float(array.min()), 4),
        "max": round(float(array.max()), 4),
    }


def bootstrap_ci(values: list[float], seed: int = 20261224) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    draws = array[rng.integers(0, len(array), size=(BOOTSTRAP, len(array)))].mean(axis=1)
    return {"low": round(float(np.percentile(draws, 2.5)), 4), "high": round(float(np.percentile(draws, 97.5)), 4), "draws": BOOTSTRAP}


def subset_error(values: list[float], counts: tuple[int, ...] = (3, 5, 10, 20, 50), draws: int = SUBSET_DRAWS, seed: int = 20261224) -> list[dict[str, float]]:
    """How far can a mean from n seeds be from the full 50-seed mean? Random subsets, no replacement."""
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    full = float(array.mean())
    out = []
    for count in counts:
        if count == len(array):
            errors = np.zeros(1)
        else:
            picks = np.array([rng.choice(len(array), size=count, replace=False) for _ in range(draws)])
            errors = np.abs(array[picks].mean(axis=1) - full)
        out.append({"n": count, "draws": len(errors), "mean_abs_error": round(float(errors.mean()), 4), "p90_abs_error": round(float(np.percentile(errors, 90)), 4), "max_abs_error": round(float(errors.max()), 4)})
    return out


def cliff_runs(spec: dict) -> dict[str, object]:
    out: dict[str, object] = {}
    for algorithm in ("sarsa", "q_learning"):
        rows = []
        for seed in SEEDS:
            run = core.train(spec, algorithm, agents=1, episodes=CLIFF_EPISODES, alpha=0.5, gamma=1.0, epsilon=(0.1, 0.1, 0), seed=seed, max_steps=100)
            greedy = core.greedy_cliff(spec, run["q"], max_steps=100)
            rows.append({
                "seed": seed,
                "greedy_goal": int(bool(greedy["goals"][0])),
                "greedy_moves": int(greedy["moves"][0]),
                "greedy_return": round(float(greedy["returns"][0]), 4),
                "greedy_cliff_falls": int(greedy["falls"][0]),
                "training_goal": run["training"]["goal_rate_last_200"],
                "training_cliff_episode_rate": run["training"]["cliff_episode_rate_last_200"],
                "training_cliff_falls_per_episode": run["training"]["cliff_falls_per_episode_last_200"],
                "training_mean_steps": run["training"]["mean_steps_last_200"],
                "training_return": run["training"]["mean_return_last_200"],
            })
        out[algorithm] = rows
    return out


def floor_runs(spec: dict) -> list[dict[str, object]]:
    rows = []
    for seed in SEEDS:
        run = core.train(spec, "q_learning", agents=1, episodes=FLOOR_EPISODES, alpha=0.1, gamma=0.9, epsilon=(1.0, 0.05, 500), seed=seed, max_steps=100)
        summary = core.summarize_floor(spec, run["q"])
        rows.append({
            "seed": seed,
            "value": summary["value"],
            "reaches_goal": summary["reaches_goal"],
            "median_moves": summary["median_moves"],
            "best_actions": summary["best_actions"],
            "believed_start_value": summary["believed_start_value"],
            "training_goal": run["training"]["goal_rate_last_200"],
            "training_trap": run["training"]["trap_rate_last_200"],
            "training_return": run["training"]["mean_return_last_200"],
        })
    return rows


def paired_rows(left: list[dict[str, object]], right: list[dict[str, object]]) -> dict[str, object]:
    metrics = ("greedy_return", "greedy_goal", "greedy_moves", "training_return", "training_cliff_episode_rate", "training_cliff_falls_per_episode")
    out = {}
    for metric in metrics:
        a = np.array([row[metric] for row in left], dtype=float)
        b = np.array([row[metric] for row in right], dtype=float)
        diff = a - b
        out[metric] = {
            "mean_diff": round(float(diff.mean()), 4),
            "sd_diff": round(float(diff.std(ddof=1)), 4),
            "left_wins": int((diff > 0).sum()),
            "right_wins": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()),
        }
    return out


def metrics_summary(cliff: dict[str, object], floor: list[dict[str, object]]) -> dict[str, object]:
    sarsa = cliff["sarsa"]
    q = cliff["q_learning"]
    out: dict[str, object] = {"cliff": {}}
    for name, rows in (("sarsa", sarsa), ("q_learning", q)):
        goals = [row["greedy_goal"] for row in rows]
        out["cliff"][name] = {
            "greedy_goal": {"count": int(sum(goals)), "of": len(goals), "proportion": round(float(np.mean(goals)), 4), "ci": bootstrap_ci([float(v) for v in goals])},
            "greedy_return": {**describe([row["greedy_return"] for row in rows]), "ci": bootstrap_ci([row["greedy_return"] for row in rows])},
            "greedy_moves": {**describe([row["greedy_moves"] for row in rows]), "ci": bootstrap_ci([row["greedy_moves"] for row in rows])},
            "training_return": {**describe([row["training_return"] for row in rows]), "ci": bootstrap_ci([row["training_return"] for row in rows])},
            "training_cliff_falls_per_episode": {**describe([row["training_cliff_falls_per_episode"] for row in rows]), "ci": bootstrap_ci([row["training_cliff_falls_per_episode"] for row in rows])},
            "training_goal": {**describe([row["training_goal"] for row in rows]), "ci": bootstrap_ci([row["training_goal"] for row in rows])},
        }
    out["floor_q"] = {
        "value": {**describe([row["value"] for row in floor]), "ci": bootstrap_ci([row["value"] for row in floor])},
        "reaches_goal": {**describe([row["reaches_goal"] for row in floor]), "ci": bootstrap_ci([row["reaches_goal"] for row in floor])},
        "best_actions": {**describe([row["best_actions"] for row in floor]), "ci": bootstrap_ci([row["best_actions"] for row in floor])},
        "median_moves": describe([row["median_moves"] for row in floor]),
    }
    return out


def seed_budget(cliff: dict[str, object], floor: list[dict[str, object]]) -> dict[str, object]:
    sarsa = cliff["sarsa"]
    metrics = {
        "cliff_sarsa_training_return": [row["training_return"] for row in sarsa],
        "cliff_sarsa_greedy_return": [row["greedy_return"] for row in sarsa],
        "cliff_sarsa_greedy_goal": [float(row["greedy_goal"]) for row in sarsa],
        "floor_q_value": [row["value"] for row in floor],
        "floor_q_best_actions": [row["best_actions"] for row in floor],
    }
    return {name: {"full_mean": round(float(np.mean(values)), 4), "error_by_seed_count": subset_error(values)} for name, values in metrics.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/seeds.json")
    args = parser.parse_args()
    cliff_spec = core.cliff_spec()
    floor_spec = core.floor_spec()
    cliff = cliff_runs(cliff_spec)
    floor = floor_runs(floor_spec)
    exact_v, _exact_q = floor_spec["env"].optimal()
    payload = {
        "settings": {
            "seeds": len(SEEDS), "seed_first": SEEDS[0], "seed_last": SEEDS[-1],
            "cliff_episodes": CLIFF_EPISODES, "cliff_alpha": 0.5, "cliff_gamma": 1.0, "cliff_epsilon": [0.1, 0.1, 0],
            "floor_episodes": FLOOR_EPISODES, "floor_alpha": 0.1, "floor_gamma": 0.9, "floor_epsilon": [1.0, 0.05, 500],
            "max_steps": 100, "bootstrap_draws": BOOTSTRAP, "subset_draws": SUBSET_DRAWS,
            "bootstrap_seed": 20261224, "agents_per_seed": 1,
            "exact_floor_value": round(float(exact_v[0]), 4),
        },
        "cliff": cliff,
        "floor_q": floor,
        "summary": metrics_summary(cliff, floor),
        "paired_seeds": paired_rows(cliff["sarsa"], cliff["q_learning"]),
        "seed_budget": seed_budget(cliff, floor),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("cliff sarsa goals", sum(row["greedy_goal"] for row in cliff["sarsa"]), "of 50; q", sum(row["greedy_goal"] for row in cliff["q_learning"]), "of 50")
    for name in ("sarsa", "q_learning"):
        print("cliff", name, json.dumps(payload["summary"]["cliff"][name], indent=0)[:600])
    print("floor_q", json.dumps(payload["summary"]["floor_q"], indent=0)[:600])
    print("paired", json.dumps(payload["paired_seeds"], indent=1))
    print("budget", json.dumps(payload["seed_budget"], indent=1)[:1200])


if __name__ == "__main__":
    main()
