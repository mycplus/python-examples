"""F09 measurements: learning rates, optimizers and least-squares learning curves."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

import optim

RESULTS = Path(__file__).resolve().parent / "results"


def clean_curve(curve: list[float]):
    if not all(np.isfinite(value) for value in curve):
        index = next(i for i, value in enumerate(curve) if not np.isfinite(value))
        return curve[:index], True
    if curve[-1] > 1000:
        return curve, True
    return curve, False


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    w2_rows = []
    for lr in optim.W_LRS:
        trajectory = optim.w2_trajectory(lr)
        row = {
            "lr": lr,
            "loss25": round(trajectory[-1]["loss"], 6),
            "steps_to_0.01": optim.w2_steps_to_target(lr),
        }
        w2_rows.append(row)
        print("w2", row)

    quadratic_rows = []
    for method, lr in (("gd", 0.005), ("gd", 0.009), ("gd", 0.01), ("momentum", 0.01), ("adam", 0.1)):
        result = optim.run_quadratic(method, lr)
        row = {"method": method, "lr": lr, "steps": result["steps"], "loss200": round(result["loss"], 6)}
        quadratic_rows.append(row)
        print("quadratic", row)

    design, y, _w_star, optimal_rmse = optim.diabetes_data()
    print("diabetes optimal rmse", round(optimal_rmse, 4), "rows", len(y), "intercept+features", design.shape[1])
    gram_eigen = np.linalg.eigvalsh(design.T @ design / len(y))
    print("gram eigen min max", round(float(gram_eigen[0]), 4), round(float(gram_eigen[-1]), 4))

    grids = {"batch": [], "minibatch": [], "sgd": []}

    for lr in optim.BATCH_LRS:
        curve, updates = optim.batch_curve(design, y, lr)
        finite, diverged = clean_curve(curve)
        row = {
            "lr": lr,
            "diverged": diverged,
            "first_below": optim.first_below(finite),
            "final": None if diverged else round(finite[-1], 4),
            "updates": updates,
        }
        grids["batch"].append(row)
        print("batch", row)

    for lr in optim.MINIBATCH_LRS:
        curve, updates = optim.minibatch_curve(design, y, lr)
        row = {
            "lr": lr,
            "diverged": False,
            "first_below": optim.first_below(curve),
            "final": round(curve[-1], 4),
            "updates": updates,
        }
        grids["minibatch"].append(row)
        print("minibatch", row)

    for lr in optim.SGD_LRS:
        curve, updates = optim.sgd_curve(design, y, lr)
        row = {
            "lr": lr,
            "diverged": False,
            "first_below": optim.first_below(curve),
            "final": round(curve[-1], 4),
            "updates": updates,
        }
        grids["sgd"].append(row)
        print("sgd", row)

    chosen = {"batch": 0.2, "minibatch": 0.02, "sgd": 0.0005}
    curves = {}
    for method, lr in chosen.items():
        if method == "batch":
            curve, updates = optim.batch_curve(design, y, lr)
        elif method == "minibatch":
            curve, updates = optim.minibatch_curve(design, y, lr)
        else:
            curve, updates = optim.sgd_curve(design, y, lr)
        value = {
            "lr": lr,
            "updates": updates,
            "first_below": optim.first_below(curve),
            "final": round(curve[-1], 4),
            "curve": [round(float(item), 4) for item in curve],
        }
        curves[method] = value
        print("chosen", method, {key: item for key, item in value.items() if key != "curve"})

    payload = {
        "w2": {"start": 1.0, "steps": optim.W_STEPS, "rows": w2_rows},
        "quadratic": {"start": [1.0, 1.0], "steps": optim.QUADRATIC_STEPS, "rows": quadratic_rows},
        "diabetes": {
            "rows": len(y),
            "features": int(design.shape[1] - 1),
            "optimal_rmse": round(optimal_rmse, 4),
            "gram_eigen_min": round(float(gram_eigen[0]), 4),
            "gram_eigen_max": round(float(gram_eigen[-1]), 4),
            "epochs": optim.EPOCHS,
            "minibatch_size": optim.MINIBATCH_SIZE,
            "grids": grids,
            "curves": curves,
        },
    }
    (RESULTS / "gradient_descent.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote gradient_descent.json")


if __name__ == "__main__":
    main()
