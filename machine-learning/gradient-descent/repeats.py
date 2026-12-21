"""F09 repeated measurements: do the single-run results hold for other seeds, starts and orientations?

1. Mini-batch and SGD over 20 seeds per learning rate, plus SGD with a decaying rate.
2. The stability limit of batch gradient descent on the diabetes loss, 1 / lambda_max of X'X/n.
3. Gradient descent, momentum and Adam on the 1:100 valley from 200 random starts, axis-aligned and rotated,
   each with the learning rate that suits it best.
4. A saddle point: gradient descent started exactly on, and slightly off, the ridge.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import optim

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = 20
STARTS = 200
MAX_STEPS = 1000
TARGET = 0.01
VALLEY_LRS = {
    "gd": [0.002, 0.005, 0.007, 0.008, 0.009, 0.0095, 0.0099],
    "momentum": [0.001, 0.002, 0.005, 0.01, 0.015, 0.018],
    "adam": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
}


def stochastic_finals(design, y, lr: float, size: int, decay: float = 0.0, epochs: int = optim.EPOCHS) -> np.ndarray:
    """Train SEEDS independent runs at once; return an array of RMSE with shape (epochs, SEEDS)."""
    rngs = [np.random.default_rng(seed) for seed in range(SEEDS)]
    w = np.zeros((SEEDS, design.shape[1]))
    curve = np.empty((epochs, SEEDS))
    for epoch in range(epochs):
        rate = lr / (1 + decay * epoch)
        order = np.stack([rng.permutation(len(y)) for rng in rngs])
        for start in range(0, len(y), size):
            batch = order[:, start:start + size]
            rows, target = design[batch], y[batch]
            error = np.einsum("sbf,sf->sb", rows, w) - target
            w = w - rate * 2 / batch.shape[1] * np.einsum("sbf,sb->sf", rows, error)
        curve[epoch] = np.sqrt(np.mean((design @ w.T - y[:, None]) ** 2, axis=0))
    return curve


def stochastic_study(design, y) -> dict:
    out = {}
    runs = [("mini-batch 32", 32, lr, 0.0) for lr in optim.MINIBATCH_LRS]
    runs += [("SGD", 1, lr, 0.0) for lr in optim.SGD_LRS] + [("SGD decayed", 1, 0.005, 0.1)]
    for name, size, lr, decay in runs:
        curve = stochastic_finals(design, y, lr, size, decay)
        final = curve[-1]
        below = curve < optim.TARGET_RMSE
        first = np.where(below.any(axis=0), below.argmax(axis=0) + 1, optim.EPOCHS + 1)
        out[f"{name} {lr}"] = {
            "mean": round(float(final.mean()), 4),
            "sd": round(float(final.std()), 4),
            "min": round(float(final.min()), 4),
            "max": round(float(final.max()), 4),
            "median_first_below_54": float(np.median(first)),
        }
    return out


def stability_study(design, y) -> dict:
    top = float(np.linalg.eigvalsh(design.T @ design / len(y))[-1])
    limit = 1 / top
    rows = {}
    for factor in (0.99, 1.01):
        curve, _ = optim.batch_curve(design, y, factor * limit, epochs=2000)
        rows[str(factor)] = {"lr": round(factor * limit, 4), "rmse_200": round(curve[199], 4), "rmse_2000": float(f"{curve[-1]:.6g}")}
    best, _ = optim.batch_curve(design, y, 0.2, epochs=20_000)
    optimum = optim.diabetes_data()[3]
    gap = [value - optimum for value in best]
    return {"limit": round(limit, 4), "runs": rows, "passes_to_within_0.001": next(i for i, g in enumerate(gap, 1) if g < 0.001)}


def valley_steps(method: str, lr: float, starts: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Steps after which the loss stays below TARGET, per start; MAX_STEPS + 1 when it never settles."""
    curvature = rotation @ np.diag([2.0, 200.0]) @ rotation.T
    w = starts @ rotation.T
    velocity, m, v = np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
    last_above = np.zeros(len(w), dtype=int)
    for step in range(1, MAX_STEPS + 1):
        grad = w @ curvature
        if method == "gd":
            w = w - lr * grad
        elif method == "momentum":
            velocity = 0.9 * velocity + grad
            w = w - lr * velocity
        else:
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            w = w - lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        loss = 0.5 * np.einsum("ij,ij->i", w @ curvature, w)
        last_above[~(loss < TARGET)] = step
    return last_above + 1


def valley_study() -> dict:
    angles = np.random.default_rng(0).uniform(0, 2 * np.pi, STARTS)
    random_starts = np.column_stack([np.cos(angles), np.sin(angles)]) * np.sqrt(2)
    corner = np.array([[1.0, 1.0]])
    quarter = np.pi / 4
    turned = np.array([[np.cos(quarter), -np.sin(quarter)], [np.sin(quarter), np.cos(quarter)]])
    out = {}
    for method, rates in VALLEY_LRS.items():
        row = {}
        for label, rotation in (("aligned", np.eye(2)), ("rotated", turned)):
            medians = {lr: float(np.median(valley_steps(method, lr, random_starts, rotation))) for lr in rates}
            best = min(medians, key=medians.get)
            steps = valley_steps(method, best, random_starts, rotation)
            row[label] = {"best_lr": best, "median": medians[best], "min": int(steps.min()), "max": int(steps.max()),
                          "by_lr": {str(k): v for k, v in medians.items()}}
        row["corner"] = {str(lr): int(valley_steps(method, lr, corner, np.eye(2))[0]) for lr in rates}
        out[method] = row
    return out


def saddle_study() -> dict:
    """f(x, y) = x^2 + y^4 / 4 - y^2 / 2: a saddle at (0, 0) with f = 0, minima at (0, -1) and (0, 1) with f = -0.25."""
    out = {}
    for offset in (0.0, 1e-6, 1e-3, -1e-3):
        x, y = 1.0, offset
        path = []
        for _ in range(500):
            x, y = x - 0.1 * 2 * x, y - 0.1 * (y**3 - y)
            path.append(x**2 + y**4 / 4 - y**2 / 2)
        settled = next((i for i, f in enumerate(path, 1) if f < -0.249), None)
        flat = sum(1 for f in path if abs(f) < 0.001)
        out[repr(offset)] = {"end": [round(x, 4), round(y, 4)], "loss": round(path[-1], 4), "steps_to_minimum": settled,
                             "steps_near_saddle": flat}
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    design, y, _, optimum = optim.diabetes_data()
    payload = {
        "seeds": SEEDS,
        "optimal_rmse": round(optimum, 4),
        "stochastic": stochastic_study(design, y),
        "stability": stability_study(design, y),
        "valley": valley_study(),
        "saddle": saddle_study(),
    }
    for section in ("stochastic", "valley", "saddle"):
        for name, row in payload[section].items():
            print(section, name, row)
    print("stability", payload["stability"])
    (RESULTS / "repeats.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote repeats.json")


if __name__ == "__main__":
    main()
