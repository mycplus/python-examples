"""Four views of bias and variance: complexity, regularization, trees and data size."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import decomposition

RESULTS = Path(__file__).resolve().parent / "results"
DEGREES = (1, 3, 5, 7, 9, 12)
ALPHAS = (1e-6, 1e-3, 1e-1, 1.0, 10.0, 100.0, 1000.0)
DEPTHS = tuple(range(1, 16))
SIZES = (20, 40, 80, 160, 320)


def polynomial_experiment() -> list[dict[str, float]]:
    rows = [decomposition.decomposition(degree) for degree in DEGREES]
    print("Polynomial degree, 200 samples of 30 rows, noise sd 0.3")
    print("degree   bias^2   variance   noise   total   simulated")
    for row in rows:
        print(
            f"{row['degree']:>6} {row['bias_squared']:>8.4f} {row['variance']:>10.4f} "
            f"{row['noise']:>8.4f} {row['total']:>8.4f} {row['simulated_mse']:>10.4f}"
        )
    # The total is bias^2 + variance + noise by definition; the real check is how
    # close an independent estimate, the error on fresh noise, comes to that sum.
    gap = max(abs(row["simulated_mse"] - row["total"]) for row in rows)
    print(f"largest gap, simulated against bias^2 + variance + noise: {gap:.4f}")
    return rows


def ridge_experiment() -> list[dict[str, float]]:
    rows = [decomposition.ridge_decomposition(alpha) for alpha in ALPHAS]
    print("\nRidge on degree 9, 200 samples")
    print("   alpha   bias^2   variance   total   simulated")
    for row in rows:
        print(
            f"{row['alpha']:>8.0e} {row['bias_squared']:>8.4f} {row['variance']:>10.4f} "
            f"{row['total']:>8.4f} {row['simulated_mse']:>10.4f}"
        )
    gap = max(abs(row["simulated_mse"] - row["total"]) for row in rows)
    print(f"largest gap, simulated against bias^2 + variance + noise: {gap:.4f}")
    return rows


def tree_experiment() -> list[dict[str, float]]:
    features, labels = make_moons(n_samples=400, noise=0.3, random_state=0)
    rows = []
    for depth in DEPTHS:
        train_scores, validation_scores = [], []
        for seed in range(20):
            train_x, test_x, train_y, test_y = train_test_split(
                features, labels, test_size=0.25, random_state=seed, stratify=labels
            )
            tree = DecisionTreeClassifier(max_depth=depth, random_state=seed)
            tree.fit(train_x, train_y)
            train_scores.append(accuracy_score(train_y, tree.predict(train_x)))
            validation_scores.append(accuracy_score(test_y, tree.predict(test_x)))
        rows.append(
            {
                "depth": depth,
                "train": float(np.mean(train_scores)),
                "validation": float(np.mean(validation_scores)),
                "validation_sd": float(np.std(validation_scores, ddof=1)),
            }
        )
    print("\nDecision tree depth, moons, 20 stratified splits")
    print("depth   train   validation")
    for row in rows:
        print(f"{row['depth']:>5} {row['train']:>7.4f} {row['validation']:>11.4f}")
    best = max(rows, key=lambda row: row["validation"])
    print(f"best depth by validation: {best['depth']} at {best['validation']:.4f}")
    return rows


def learning_experiment() -> list[dict[str, float]]:
    rows = []
    for degree in (1, 9):
        for size in SIZES:
            rng = np.random.default_rng(1000 + size + degree)
            train_errors, test_errors = [], []
            for _ in range(100):
                x, y = decomposition.sample(size, rng)
                fit = np.polynomial.Polynomial.fit(x, y, degree)
                train_errors.append(np.mean((y - fit(x)) ** 2))
                test_y = decomposition.true_curve(decomposition.GRID) + rng.normal(
                    0.0, decomposition.NOISE_SD, len(decomposition.GRID)
                )
                test_errors.append(np.mean((test_y - fit(decomposition.GRID)) ** 2))
            rows.append(
                {
                    "degree": degree,
                    "rows": size,
                    "train": float(np.mean(train_errors)),
                    "test": float(np.mean(test_errors)),
                }
            )
    print("\nLearning curves, 100 samples per size")
    print("degree  rows   train     test")
    for row in rows:
        print(f"{row['degree']:>6} {row['rows']:>6} {row['train']:>8.4f} {row['test']:>8.4f}")
    return rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "polynomial": polynomial_experiment(),
        "ridge": ridge_experiment(),
        "tree": tree_experiment(),
        "learning": learning_experiment(),
    }
    (RESULTS / "bias_variance.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\nwrote bias_variance.json")


if __name__ == "__main__":
    main()
