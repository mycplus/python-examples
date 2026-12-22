"""Isolation forest helpers for UL09: shared data, path lengths and score checks."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.ensemble._iforest import _average_path_length


def make_data(rng: np.random.Generator, n_normal: int, n_anomalies: int = 10):
    """The exact SUP05 generator: two normal clusters and three anomaly types."""
    half = n_normal // 2
    normal = np.vstack([
        rng.normal(loc=(-2, 0), scale=0.8, size=(half, 2)),
        rng.normal(loc=(2, 0), scale=0.8, size=(n_normal - half, 2)),
    ])
    shifted = rng.normal(loc=(0, 6), scale=0.7, size=(n_anomalies, 2))
    gap = rng.normal(loc=(0, 0), scale=0.18, size=(n_anomalies, 2))
    cluster = rng.normal(loc=(0, -4), scale=0.2, size=(n_anomalies, 2))
    anomalies = np.vstack([shifted, gap, cluster])
    types = np.array(["normal"] * n_normal + ["shifted"] * n_anomalies + ["gap"] * n_anomalies + ["cluster"] * n_anomalies)
    X = np.vstack([normal, anomalies])
    y = np.array([0] * n_normal + [1] * (3 * n_anomalies))
    return X, y, types


def c_exact(n: int) -> float:
    """The paper's normalising constant with an exact harmonic sum."""
    return float(2.0 * np.sum(1.0 / np.arange(1, n)) - 2.0 * (n - 1) / n)


def raw_depths(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Raw path length (edges from root to leaf) per tree and point."""
    X32 = np.asarray(X, dtype=np.float32)
    rows = []
    for estimator in model.estimators_:
        path = estimator.tree_.decision_path(X32)
        rows.append(path.getnnz(axis=1) - 1)
    return np.vstack(rows)


def effective_depths(model: IsolationForest, X: np.ndarray) -> tuple[np.ndarray, float]:
    """scikit-learn's leaf-size-adjusted depth, and the score identity check."""
    X32 = np.asarray(X, dtype=np.float32)
    total = np.zeros(len(X), dtype=float)
    for index, estimator in enumerate(model.estimators_):
        leaves = estimator.tree_.apply(X32)
        total += model._decision_path_lengths[index][leaves] + model._average_path_length_per_tree[index][leaves] - 1.0
    mean_effective = total / len(model.estimators_)
    c_max = float(_average_path_length([model.max_samples_])[0])
    return mean_effective, c_max
