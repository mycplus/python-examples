"""F08 larger simulations: interval coverage, A/B tests that mislead, accuracy intervals and outliers.

Every rate comes from 20,000 trials, so its Monte Carlo standard error is at most 0.0035.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = Path(__file__).resolve().parent / "results"
TRIALS = 20_000
CONTROL = 0.10


def coverage_study() -> dict:
    """95 percent intervals for a mean that is known to be 1."""
    out = {}
    for population in ("normal", "exponential"):
        for size in (10, 30, 100, 300):
            rng = np.random.default_rng(size)
            data = rng.normal(1, 1, (TRIALS, size)) if population == "normal" else rng.exponential(1, (TRIALS, size))
            mean, error = data.mean(axis=1), data.std(axis=1, ddof=1) / np.sqrt(size)
            half_t = stats.t.ppf(0.975, size - 1) * error
            out[f"{population} {size}"] = {
                "z_with_sample_sd": round(float(np.mean(np.abs(mean - 1) <= 1.96 * error)), 4),
                "t": round(float(np.mean(np.abs(mean - 1) <= half_t)), 4),
                "t_interval_below_truth": round(float(np.mean(mean + half_t < 1)), 4),
                "t_interval_above_truth": round(float(np.mean(mean - half_t > 1)), 4),
            }
    return out


def two_proportion_p(a: np.ndarray, b: np.ndarray, size) -> np.ndarray:
    pooled = (a + b) / (2 * size)
    error = np.sqrt(pooled * (1 - pooled) * 2 / size)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(error > 0, (b - a) / size / error, 0.0)
    return 2 * stats.norm.sf(np.abs(z))


def power_study() -> dict:
    """A real lift from 10 to 11 percent: how often is it found, and how large does it look when it is?"""
    out = {}
    for size in (1000, 5000, 20_000):
        rng = np.random.default_rng(size)
        a, b = rng.binomial(size, CONTROL, TRIALS), rng.binomial(size, 0.11, TRIALS)
        found = two_proportion_p(a, b, size) < 0.05
        lift = (b - a) / size
        out[str(size)] = {
            "power": round(float(found.mean()), 4),
            "mean_reported_lift_when_significant": round(float(np.abs(lift[found]).mean()), 4),
            "exaggeration": round(float(np.abs(lift[found]).mean() / 0.01), 2),
            "wrong_direction_share": round(float(np.mean(lift[found] < 0)), 4),
        }
    rng = np.random.default_rng(7)
    size = planned_size(CONTROL, 0.11)
    a, b = rng.binomial(size, CONTROL, TRIALS), rng.binomial(size, 0.11, TRIALS)
    out["planned"] = {"size": size, "power": round(float(np.mean(two_proportion_p(a, b, size) < 0.05)), 4)}
    return out


def planned_size(low: float, high: float, power: float = 0.8) -> int:
    """Normal-approximation sample size per group for a two-sided 5 percent test."""
    z = stats.norm.ppf(0.975) + stats.norm.ppf(power)
    return int(np.ceil(z**2 * (low * (1 - low) + high * (1 - high)) / (high - low) ** 2))


def peeking_study() -> dict:
    """No real difference. Stop at the first look with p below 0.05; 20,000 users per group in total."""
    out = {}
    for looks in (1, 2, 5, 10, 20):
        rng = np.random.default_rng(looks)
        step = 20_000 // looks
        a = rng.binomial(step, CONTROL, (TRIALS, looks)).cumsum(axis=1)
        b = rng.binomial(step, CONTROL, (TRIALS, looks)).cumsum(axis=1)
        p = two_proportion_p(a, b, step * np.arange(1, looks + 1))
        out[str(looks)] = round(float(np.mean((p < 0.05).any(axis=1))), 4)
    return out


def many_metrics_study() -> dict:
    """No real difference in any metric: chance that at least one of k independent metrics is significant."""
    out = {}
    for metrics in (1, 5, 10, 20):
        rng = np.random.default_rng(metrics)
        a = rng.binomial(5000, CONTROL, (TRIALS, metrics))
        b = rng.binomial(5000, CONTROL, (TRIALS, metrics))
        p = two_proportion_p(a, b, 5000)
        out[str(metrics)] = {
            "any_below_0.05": round(float(np.mean((p < 0.05).any(axis=1))), 4),
            "bonferroni": round(float(np.mean((p < 0.05 / metrics).any(axis=1))), 4),
            "formula": round(1 - 0.95**metrics, 4),
        }
    return out


def wilson(successes: int, size: int) -> tuple[float, float]:
    z, share = 1.959964, successes / size
    centre = (share + z**2 / (2 * size)) / (1 + z**2 / size)
    half = z / (1 + z**2 / size) * np.sqrt(share * (1 - share) / size + z**2 / (4 * size**2))
    return round(float(centre - half), 4), round(float(centre + half), 4)


def accuracy_intervals() -> dict:
    return {str(size): {"accuracy": 0.95, "interval": wilson(round(0.95 * size), size)} for size in (100, 1000, 10_000)}


def outlier_study() -> dict:
    """1,000 datasets of 100 independent points, with and without one point moved to (10, 10)."""
    rows = {"pearson_clean": [], "pearson_outlier": [], "spearman_clean": [], "spearman_outlier": []}
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        x, y = rng.normal(size=100), rng.normal(size=100)
        rows["pearson_clean"].append(stats.pearsonr(x, y)[0])
        rows["spearman_clean"].append(stats.spearmanr(x, y)[0])
        x[0] = y[0] = 10.0
        rows["pearson_outlier"].append(stats.pearsonr(x, y)[0])
        rows["spearman_outlier"].append(stats.spearmanr(x, y)[0])
    return {name: {"median": round(float(np.median(v)), 4), "low": round(float(np.quantile(v, 0.025)), 4),
                   "high": round(float(np.quantile(v, 0.975)), 4)} for name, v in rows.items()}


def screening_updates() -> dict:
    """Posterior after one and two independent positive tests, and the likelihood ratio of a positive."""
    ratio = 0.90 / 0.05
    out = {"likelihood_ratio": round(ratio, 4)}
    for prevalence in (0.001, 0.01, 0.05, 0.10, 0.5):
        odds = prevalence / (1 - prevalence)
        out[str(prevalence)] = [round(odds * ratio**k / (1 + odds * ratio**k), 4) for k in (1, 2)]
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "coverage": coverage_study(),
        "power": power_study(),
        "planned_size": planned_size(0.10, 0.11),
        "peeking": peeking_study(),
        "many_metrics": many_metrics_study(),
        "accuracy": accuracy_intervals(),
        "outlier": outlier_study(),
        "screening_updates": screening_updates(),
    }
    for section, value in payload.items():
        if isinstance(value, dict):
            for name, row in value.items():
                print(section, name, row)
        else:
            print(section, value)
    (RESULTS / "inference.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote inference.json")


if __name__ == "__main__":
    main()
