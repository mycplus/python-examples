"""Regression metric helpers and the three SUP02 datasets."""

from __future__ import annotations

import numpy as np


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = y - pred
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    sse = float(np.sum(err**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - sse / sst if sst > 0 else float("nan")
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2, "sse": sse, "sst": sst}


def ols(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return coef


def delivery_data(seed: int = 0) -> dict:
    """A synthetic delivery-time set: 150 train, 50 test rows; one test target can be corrupted."""
    rng = np.random.default_rng(seed)
    n = 200
    x = rng.uniform(0, 10, n)
    noise = rng.normal(0, 2, n)
    y = 15 + 2.5 * x + noise
    order = rng.permutation(n)
    train, test = order[:150], order[150:]
    design = np.column_stack([np.ones(n), x])
    coef = ols(design[train], y[train])
    pred = design[test] @ coef
    y_test = y[test]
    outlier_index = int(np.argmin(np.abs(y_test - y_test.mean())))
    return {
        "x": x,
        "y": y,
        "train": train,
        "test": test,
        "coef": coef,
        "pred": pred,
        "y_test": y_test,
        "train_mean": float(y[train].mean()),
        "train_median": float(np.median(y[train])),
        "test_mean": float(y_test.mean()),
        "test_median": float(np.median(y_test)),
        "test_sd": float(y_test.std()),
        "outlier_index": outlier_index,
    }


def r2_scale_data(seed: int = 1) -> list[dict]:
    """Same error vector against targets with SD 10 and SD 20."""
    rng = np.random.default_rng(seed)
    n = 100
    z = rng.normal(size=n)
    z = (z - z.mean()) / z.std() * 10
    err = rng.normal(size=n)
    err = (err - err.mean()) / err.std() * 5
    rows = []
    for name, scale in (("sd10", 1.0), ("sd20", 2.0)):
        y = 50 + scale * z
        pred = y - err
        rows.append({"name": name, "target_sd": 10.0 * scale, **metrics(y, pred)})
    return rows


def adjusted_data(seed: int = 8) -> dict:
    """Two real features plus 0, 5, 10 or 20 noise features; 80 train and 40 test rows."""
    rng = np.random.default_rng(seed)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 3 * x1 + 2 * x2 + rng.normal(0, 2.0, n)
    noise_features = rng.normal(size=(n, 20))
    split = rng.permutation(n)
    train, test = split[:80], split[80:]
    rows = []
    for k in (0, 5, 10, 20):
        columns = [np.ones(n), x1, x2] + [noise_features[:, j] for j in range(k)]
        design = np.column_stack(columns)
        predictors = 2 + k
        coef = ols(design[train], y[train])
        r2_train = metrics(y[train], design[train] @ coef)["r2"]
        adjusted = 1 - (1 - r2_train) * (len(train) - 1) / (len(train) - predictors - 1)
        test_metrics = metrics(y[test], design[test] @ coef)
        rows.append(
            {
                "noise_features": k,
                "parameters": predictors + 1,
                "r2_train": r2_train,
                "adjusted_r2_train": adjusted,
                "rmse_test": test_metrics["rmse"],
                "r2_test": test_metrics["r2"],
            }
        )
    return {"n": n, "train_rows": len(train), "test_rows": len(test), "seed": seed, "rows": rows}
