"""How far can a result from a few seeds be trusted?

Draws small groups of runs from a large pool of finished ones and counts how often the conclusion is wrong.
Reads results/pole-scores.json (pole_scores.py) and trains the cliff agents itself.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import rl_core as core

SEEDS = (1, 3, 5, 10, 20, 50)
DRAWS = 4000
SHUFFLES = 1000
STRONG, WEAK, WEAKEST = "lambda 0.95", "lambda 0.5", "lambda 0"
CLIFF = {"episodes": 500, "alpha": 0.5, "gamma": 1.0, "epsilon": (0.1, 0.1, 0), "max_steps": 100}


def wilson(successes: int, runs: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a success rate. Unlike a bootstrap it does not collapse to a point at 0 or 100%."""
    p = successes / runs
    centre = (p + z * z / (2 * runs)) / (1 + z * z / runs)
    half = z * math.sqrt(p * (1 - p) / runs + z * z / (4 * runs * runs)) / (1 + z * z / runs)
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def groups(pool: np.ndarray, n: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    return pool[rng.integers(0, len(pool), (draws, n))]


def wrong_winner(a: np.ndarray, b: np.ndarray, n: int, rng: np.random.Generator) -> dict[str, float]:
    """`a` has the better average over the whole pool. How often does a small comparison say otherwise?"""
    gap = groups(a, n, 100_000, rng).mean(axis=1) - groups(b, n, 100_000, rng).mean(axis=1)
    return {"wrong": round(float((gap < 0).mean()), 4), "tie": round(float((gap == 0).mean()), 4), "right": round(float((gap > 0).mean()), 4)}


def permutation_p(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Two-sided p-values for many comparisons at once (rows). The labels are shuffled SHUFFLES times."""
    n, both = x.shape[1], np.concatenate([x, y], axis=1)
    total, observed = both.sum(axis=1), np.abs(x.mean(axis=1) - y.mean(axis=1))
    hits = np.zeros(len(x))
    for _ in range(SHUFFLES):
        left = np.take_along_axis(both, rng.random(both.shape).argpartition(n, axis=1)[:, :n], axis=1).sum(axis=1)
        hits += np.abs(2 * left - total) / n >= observed - 1e-9
    return (hits + 1) / (SHUFFLES + 1)


def standard_error(x: np.ndarray) -> np.ndarray:
    return x.std(axis=1, ddof=1) / math.sqrt(x.shape[1])


def claims(a: np.ndarray, b: np.ndarray, n: int, rng: np.random.Generator) -> dict[str, float]:
    """Share of comparisons in which a difference is claimed, by error bars that do not touch and by a permutation test."""
    x, y = groups(a, n, DRAWS, rng), groups(b, n, DRAWS, rng)
    apart = np.abs(x.mean(axis=1) - y.mean(axis=1)) > standard_error(x) + standard_error(y)
    return {"bars": round(float(apart.mean()), 4), "permutation": round(float((permutation_p(x, y, rng) <= 0.05).mean()), 4)}


def coverage(pool: np.ndarray, n: int, rng: np.random.Generator) -> float:
    """How often does a 95% percentile bootstrap interval contain the average of the whole pool?"""
    x = groups(pool, n, DRAWS, rng)
    means = np.stack([np.take_along_axis(x, rng.integers(0, n, x.shape), axis=1).mean(axis=1) for _ in range(SHUFFLES)])
    low, high = np.percentile(means, [2.5, 97.5], axis=0)
    return round(float(((low <= pool.mean() + 1e-9) & (pool.mean() - 1e-9 <= high)).mean()), 4)


def cliff_study() -> dict[str, object]:
    """Is a batch of agents from one seed as good as separate seeds? What does a shared seed do for a comparison?"""
    spec = core.cliff_spec()

    def reached(seed: int, agents: int) -> np.ndarray:
        return core.greedy_cliff(spec, core.train(spec, "sarsa", agents=agents, seed=seed, **CLIFF)["q"])["goals"]

    batch = reached(0, 2000)
    small = [float(reached(seed, 50).mean()) for seed in range(1, 41)]
    rate = float(batch.mean())
    single = json.loads((Path(__file__).resolve().parent / "results" / "seeds-ubuntu.json").read_text(encoding="utf-8"))["cliff"]
    sarsa, q = (np.array([row["training_return"] for row in single[name]]) for name in ("sarsa", "q_learning"))
    return {
        "2000 agents, one seed": {"rate": round(rate, 4), "interval": wilson(int(batch.sum()), 2000)},
        "50 agents, one seed each": {"rate": round(float(np.mean([row["greedy_goal"] for row in single["sarsa"]])), 4), "interval": wilson(46, 50)},
        "40 batches of 50": {"mean": round(float(np.mean(small)), 4), "lowest": min(small), "highest": max(small), "sd": round(float(np.std(small, ddof=1)), 4), "sd_if_independent": round(math.sqrt(rate * (1 - rate) / 50), 4)},
        "same seed, two algorithms": {"correlation": round(float(np.corrcoef(sarsa, q)[0, 1]), 3), "sd_of_difference": round(float((sarsa - q).std(ddof=1)), 3), "sd_if_independent": round(math.sqrt(sarsa.var(ddof=1) + q.var(ddof=1)), 3)},
        "50 of 50": wilson(50, 50),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="results/pole-scores.json")
    parser.add_argument("--out", default="results/how-many-seeds.json")
    args = parser.parse_args()
    stored = json.loads(Path(args.scores).read_text(encoding="utf-8"))
    pool = {name: np.array(values) for name, values in stored["scores"].items()}
    rng = np.random.default_rng(20261226)
    out: dict[str, object] = {"runs_per_method": stored["agents"], "pool": {}}
    for name, values in pool.items():
        middle = np.sort(values)[len(values) // 4 : -(len(values) // 4)]
        out["pool"][name] = {"mean": round(float(values.mean()), 1), "median": round(float(np.median(values)), 1), "middle_half_mean": round(float(middle.mean()), 1), "sd": round(float(values.std(ddof=1)), 1), "solved": round(float((values >= 475).mean()), 4)}
    out["wrong_winner"] = {f"{STRONG} against {other}": {str(n): wrong_winner(pool[STRONG], pool[other], n, rng) for n in SEEDS} for other in (WEAK, WEAKEST)}
    out["false_alarm"] = {str(n): claims(pool[WEAK], pool[WEAK], n, rng) for n in SEEDS[1:]}
    out["found"] = {other: {str(n): claims(pool[STRONG], pool[other], n, rng) for n in SEEDS[1:]} for other in (WEAK, WEAKEST)}
    out["coverage"] = {str(n): coverage(pool[WEAK], n, rng) for n in SEEDS[1:]}
    out["best_of"] = {name: {str(n): round(float(groups(pool[name], n, 100_000, rng).max(axis=1).mean()), 1) for n in SEEDS[:4]} for name in (WEAKEST, WEAK, STRONG)}
    out["cliff"] = cliff_study()
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for key, value in out.items():
        print(key)
        for name, row in value.items() if isinstance(value, dict) else [("", value)]:
            print("  ", name, row)


if __name__ == "__main__":
    main()
