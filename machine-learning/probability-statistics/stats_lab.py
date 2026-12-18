"""Sampling helpers and constants for the F08 experiments."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.datasets import load_diabetes

SCREEN_N = 200_000
SCREEN_SENSITIVITY = 0.90
SCREEN_SPECIFICITY = 0.95
SCREEN_PREVALENCES = [0.01, 0.05, 0.10]
SCREEN_ALT_SPECIFICITY = 0.99
SAMPLING_REPS = 2000
SAMPLING_SIZES = [10, 30, 100, 300]
AB_REPS = 2000
AB_CONTROL = 0.10
AB_SCENARIOS = [
    (1000, 0.10),
    (1000, 0.11),
    (1000, 0.12),
    (5000, 0.10),
    (5000, 0.11),
    (20000, 0.10),
    (20000, 0.11),
]


def screen(prevalence: float, rng: np.random.Generator, specificity: float = SCREEN_SPECIFICITY, n: int = SCREEN_N) -> dict:
    disease = rng.random(n) < prevalence
    positive = np.where(disease, rng.random(n) < SCREEN_SENSITIVITY, rng.random(n) < (1 - specificity))
    tp = int((disease & positive).sum())
    fp = int((~disease & positive).sum())
    fn = int((disease & ~positive).sum())
    tn = int((~disease & ~positive).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def two_proportion_test(a: int, b: int, n: int) -> dict:
    p1, p2 = a / n, b / n
    pooled = (a + b) / (2 * n)
    se = float(np.sqrt(pooled * (1 - pooled) * (2 / n)))
    z = (p2 - p1) / se
    p_value = float(2 * stats.norm.sf(abs(z)))
    return {"p1": p1, "p2": p2, "pooled": pooled, "se": se, "z": z, "p_value": p_value}


def ab_rate(n_per: int, treatment: float, seed: int = 3, reps: int = AB_REPS) -> dict:
    rng = np.random.default_rng(seed)
    significant = 0
    for _ in range(reps):
        a = int(rng.binomial(n_per, AB_CONTROL))
        b = int(rng.binomial(n_per, treatment))
        pooled = (a + b) / (2 * n_per)
        se = np.sqrt(pooled * (1 - pooled) * (2 / n_per))
        if se == 0:
            continue
        z = (b / n_per - a / n_per) / se
        if 2 * stats.norm.sf(abs(z)) < 0.05:
            significant += 1
    return {"n_per": n_per, "treatment": treatment, "rate": significant / reps, "significant": significant}


def diabetes_correlations() -> list[dict]:
    data = load_diabetes()
    rows = []
    for index, name in enumerate(data.feature_names):
        pearson = stats.pearsonr(data.data[:, index], data.target)[0]
        spearman = stats.spearmanr(data.data[:, index], data.target)[0]
        rows.append({"feature": name, "pearson": float(pearson), "spearman": float(spearman)})
    rows.sort(key=lambda row: -abs(row["pearson"]))
    return rows


def outlier_points(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=100)
    y = rng.normal(size=100)
    clean_x, clean_y = x.copy(), y.copy()
    x[0], y[0] = 10.0, 10.0
    return clean_x, clean_y, x, y
