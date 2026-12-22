"""SUP02 follow-up: what each regression metric rewards, checked over many datasets instead of one seed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

import regression_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"
DATASETS = 2000


def adjusted_over_many_datasets() -> dict:
    """The noise-feature experiment of regression_lab with 2,000 seeds instead of the one that was picked."""
    runs = [lab.adjusted_data(seed)["rows"] for seed in range(DATASETS)]
    table = {}
    for index, k in enumerate((0, 5, 10, 20)):
        table[str(k)] = {name: round(float(np.mean([run[index][name] for run in runs])), 4)
                         for name in ("r2_train", "adjusted_r2_train", "r2_test", "rmse_test")}
    adjusted = np.array([[row["adjusted_r2_train"] for row in run] for run in runs])
    train = np.array([[row["r2_train"] for row in run] for run in runs])
    return {
        "datasets": DATASETS,
        "means": table,
        "true_share_explained": round(13 / 17, 4),
        "training_r2_never_falls": round(float(np.mean(np.all(np.diff(train, axis=1) >= -1e-12, axis=1))), 4),
        "adjusted_falls_at_every_step": round(float(np.mean(np.all(np.diff(adjusted, axis=1) < 0, axis=1))), 4),
        "adjusted_higher_with_20_noise_features": round(float(np.mean(adjusted[:, 3] > adjusted[:, 0])), 4),
    }


def same_model_different_range(rows: int = 20_000) -> dict:
    """One fitted delivery model scored on long, medium and narrow ranges of distance."""
    coef = lab.delivery_data()["coef"]
    rng = np.random.default_rng(5)
    out = {}
    for low, high in ((0, 10), (3, 7), (4.5, 5.5)):
        x = rng.uniform(low, high, rows)
        y = 15 + 2.5 * x + rng.normal(0, 2, rows)
        scores = lab.metrics(y, coef[0] + coef[1] * x)
        out[f"{low} to {high}"] = {"target_sd": round(float(y.std()), 4), **{k: round(scores[k], 4) for k in ("mae", "rmse", "r2")}}
    return out


def late_deliveries(rows: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Most deliveries are close to schedule; a few are very late (exponential delay with mean 8)."""
    x = rng.uniform(0, 10, rows)
    return x.reshape(-1, 1), 15 + 2.5 * x + rng.exponential(8, rows)


def mean_or_median_model() -> dict:
    rng = np.random.default_rng(6)
    x, y = late_deliveries(2000, rng)
    x_test, y_test = late_deliveries(20_000, rng)
    models = {
        "mean": LinearRegression(),
        "median": QuantileRegressor(quantile=0.5, alpha=0, solver="highs"),
        "ninetieth": QuantileRegressor(quantile=0.9, alpha=0, solver="highs"),
    }
    out = {}
    for name, model in models.items():
        guess = model.fit(x, y).predict(x_test)
        out[name] = {
            "mae": round(mean_absolute_error(y_test, guess), 4),
            "rmse": round(root_mean_squared_error(y_test, guess), 4),
            "r2": round(r2_score(y_test, guess), 4),
            "mean_error": round(float(np.mean(y_test - guess)), 4),
            "total_against_actual": round(float(guess.sum() / y_test.sum()), 4),
            "arrive_later_than_predicted": round(float(np.mean(y_test > guess)), 4),
        }
    return out


def best_constants(rows: int = 20_000) -> dict:
    """Which single number wins under each metric, for skewed sales figures?"""
    sales = np.random.default_rng(7).lognormal(3, 0.8, rows)
    grid = np.arange(1, 80, 0.05)
    errors = np.abs(sales[:, None] - grid[None, :])
    wins = {
        "mse": float(grid[np.argmin((errors**2).mean(axis=0))]),
        "mae": float(grid[np.argmin(errors.mean(axis=0))]),
        "mape": float(grid[np.argmin((errors / sales[:, None]).mean(axis=0))]),
    }
    return {
        "mean": round(float(sales.mean()), 2),
        "median": round(float(np.median(sales)), 2),
        "best_constant": {name: round(value, 2) for name, value in wins.items()},
        "total_forecast_if_mape_wins": round(wins["mape"] / float(sales.mean()), 4),
    }


def how_sure_is_a_score(draws: int = 5000) -> dict:
    """The same model scored on many fresh test sets."""
    coef = lab.delivery_data()["coef"]
    rng = np.random.default_rng(8)
    out = {}
    for size in (50, 500, 5000):
        x = rng.uniform(0, 10, (draws, size))
        y = 15 + 2.5 * x + rng.normal(0, 2, (draws, size))
        error = y - (coef[0] + coef[1] * x)
        rmse = np.sqrt((error**2).mean(axis=1))
        r2 = 1 - (error**2).sum(axis=1) / ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        out[str(size)] = {
            "rmse_low": round(float(np.quantile(rmse, 0.025)), 4), "rmse_high": round(float(np.quantile(rmse, 0.975)), 4),
            "r2_low": round(float(np.quantile(r2, 0.025)), 4), "r2_high": round(float(np.quantile(r2, 0.975)), 4),
        }
    return out


def library_traps() -> dict:
    y, guess = [1, 2, 3, 4], [2.0, 2.2, 2.8, 3.0]
    try:
        mean_squared_error(y, guess, squared=False)
        squared = "accepted"
    except TypeError as error:
        squared = type(error).__name__
    return {
        "r2_right_order": round(r2_score(y, guess), 4),
        "r2_arguments_swapped": round(r2_score(guess, y), 4),
        "mae_either_order": [round(mean_absolute_error(y, guess), 4), round(mean_absolute_error(guess, y), 4)],
        "squared_false": squared,
        "mape_is_a_fraction": round(mean_absolute_percentage_error([100, 200], [110, 180]), 4),
        "mape_with_one_zero": float(mean_absolute_percentage_error([0, 200], [1, 200])),
        "r2_constant_target": float(r2_score([5, 5, 5], [5, 5, 6])),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "adjusted": adjusted_over_many_datasets(),
        "range": same_model_different_range(),
        "mean_or_median": mean_or_median_model(),
        "constants": best_constants(),
        "certainty": how_sure_is_a_score(),
        "library": library_traps(),
    }
    for part, section in payload.items():
        for name, row in section.items():
            print(part, name, row)
    (RESULTS / "metric_studies.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("wrote metric_studies.json")


if __name__ == "__main__":
    main()
