"""Random initialisation against k-means++ seeding, 100 seeds each, on two
datasets: the digits data, whose clusters overlap, and ten well-separated
synthetic blobs.

Every method runs the same Lloyd code from kmeans.py; only the starting
centres change. Each run uses one start, so the spread across seeds is the
spread one unlucky start can cause. "random x10" keeps the best of ten random
starts. Inertia is measured on the training rows; the adjusted Rand index
(ARI) compares the clusters of the held-out rows, assigned to the nearest
trained centre, with the true labels.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.cluster import kmeans_plusplus as sklearn_plusplus
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split

from data import FloatArray, IntArray, digits_split
from kmeans import kmeans_plusplus, lloyd, random_init, squared_distances

SEEDS = range(100)
K = 10
RESULTS = Path(__file__).resolve().parent / "results"
Seeder = Callable[[FloatArray, int], FloatArray]


def blobs_split() -> tuple[FloatArray, FloatArray, IntArray, IntArray]:
    """1,500 points in 10 dimensions around 10 centres: 1,125 train, 375 test."""
    X, y = make_blobs(1500, n_features=10, centers=K, cluster_std=1.0, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y.astype(np.int64), test_size=0.25, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def sklearn_seeds(trials: int | None) -> Seeder:
    def seed(X: FloatArray, s: int) -> FloatArray:
        centers, _ = sklearn_plusplus(X, K, random_state=s, n_local_trials=trials)
        return np.asarray(centers, dtype=np.float64)

    return seed


SEEDERS: dict[str, Seeder] = {
    "random": lambda X, s: random_init(X, K, np.random.default_rng(s)),
    "k-means++": lambda X, s: kmeans_plusplus(X, K, np.random.default_rng(s)),
    "sklearn plain": sklearn_seeds(1),
    "sklearn greedy": sklearn_seeds(None),
}


Split = tuple[FloatArray, FloatArray, IntArray, IntArray]


def one_run(
    start: FloatArray, X_train: FloatArray, X_test: FloatArray, y_test: IntArray
) -> list[float]:
    seed_cost = float(squared_distances(X_train, start).min(axis=1).sum())
    fit = lloyd(X_train, start)
    test_labels = squared_distances(X_test, fit.centers).argmin(axis=1)
    return [
        seed_cost,
        fit.inertia,
        fit.n_iter,
        float(adjusted_rand_score(y_test, test_labels)),
    ]


def experiment(name: str, data: Split) -> dict[str, object]:
    X_train, X_test, _, y_test = data
    raw: dict[str, list[list[float]]] = {}
    for method, seeder in SEEDERS.items():
        raw[method] = [
            one_run(seeder(X_train, s), X_train, X_test, y_test) for s in SEEDS
        ]
    restarts = []
    for s in SEEDS:  # best of ten random starts, chosen by training inertia
        rng = np.random.default_rng(s)
        runs = [
            one_run(random_init(X_train, K, rng), X_train, X_test, y_test)
            for _ in range(10)
        ]
        restarts.append(min(runs, key=lambda r: r[1]))
    raw["random x10"] = restarts
    best = min(r[1] for runs in raw.values() for r in runs)
    print(
        f"{name}: {len(X_train):,} training rows, k={K}, {len(SEEDS)} seeds per method"
    )
    print(f"lowest training inertia found by any run: {best:,.1f}")
    print(
        f"{'method':<16}{'seed cost':>12}{'inertia':>12}{'std':>9}{'worst':>12}"
        f"{'within 1%':>10}{'iters':>7}{'test ARI':>9}{'std':>7}{'min':>7}"
    )
    summary: dict[str, dict[str, object]] = {}
    for method, runs in raw.items():
        a = np.array(runs)
        stats = {
            "seed_cost_mean": float(a[:, 0].mean()),
            "inertia_mean": float(a[:, 1].mean()),
            "inertia_std": float(a[:, 1].std(ddof=1)),
            "inertia_max": float(a[:, 1].max()),
            "within_1pct": float(np.mean(a[:, 1] <= best * 1.01)),
            "iter_mean": float(a[:, 2].mean()),
            "ari_mean": float(a[:, 3].mean()),
            "ari_std": float(a[:, 3].std(ddof=1)),
            "ari_min": float(a[:, 3].min()),
            "runs": runs,
        }
        summary[method] = stats
        cost = "" if method == "random x10" else f"{stats['seed_cost_mean']:,.0f}"
        print(
            f"{method:<16}{cost:>12}{stats['inertia_mean']:>12,.0f}{stats['inertia_std']:>9,.0f}"
            f"{stats['inertia_max']:>12,.0f}{stats['within_1pct']:>10.0%}{stats['iter_mean']:>7.1f}"
            f"{stats['ari_mean']:>9.3f}{stats['ari_std']:>7.3f}{stats['ari_min']:>7.3f}"
        )
    print()
    return {"best_inertia": best, "methods": summary}


def main() -> None:
    out = {
        "digits": experiment("digits", digits_split()),
        "blobs": experiment("blobs", blobs_split()),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "init_experiment.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
