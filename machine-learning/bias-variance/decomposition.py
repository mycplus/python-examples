"""Bias-variance decomposition over repeated samples from a known curve."""

from __future__ import annotations

import numpy as np

NOISE_SD = 0.3
GRID = np.linspace(0.05, 0.95, 200)


def true_curve(x: np.ndarray) -> np.ndarray:
    return 2.0 * np.sin(2.0 * np.pi * x)


def sample(rows: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    # A fixed design across replicates: the decomposition conditions on x, so
    # only the noise varies from sample to sample.
    x = np.linspace(0.05, 0.95, rows)
    y = true_curve(x) + rng.normal(0.0, NOISE_SD, rows)
    return x, y


def fit_polynomial(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    # Polynomial.fit uses a scaled basis, so degree 12 is a statistical question
    # rather than a floating-point failure.
    return np.polynomial.Polynomial.fit(x, y, degree)(GRID)


def decomposition(degree: int, replicates: int = 200, rows: int = 30, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    predictions = np.empty((replicates, len(GRID)))
    errors = np.empty(replicates)
    truth = true_curve(GRID)
    for index in range(replicates):
        x, y = sample(rows, rng)
        predictions[index] = fit_polynomial(x, y, degree)
        test_y = truth + rng.normal(0.0, NOISE_SD, len(GRID))
        errors[index] = np.mean((test_y - predictions[index]) ** 2)
    mean_prediction = predictions.mean(axis=0)
    bias_squared = np.mean((mean_prediction - truth) ** 2)
    variance = np.mean(predictions.var(axis=0, ddof=1))
    noise = NOISE_SD**2
    return {
        "degree": degree,
        "bias_squared": float(bias_squared),
        "variance": float(variance),
        "noise": float(noise),
        "total": float(bias_squared + variance + noise),
        "simulated_mse": float(errors.mean()),
        "simulated_sd": float(errors.std(ddof=1)),
    }


def ridge_decomposition(alpha: float, replicates: int = 200, rows: int = 30, seed: int = 0) -> dict[str, float]:
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    rng = np.random.default_rng(seed)
    truth = true_curve(GRID)
    grid_features = GRID.reshape(-1, 1)
    predictions = np.empty((replicates, len(GRID)))
    errors = np.empty(replicates)
    for index in range(replicates):
        x, y = sample(rows, rng)
        model = make_pipeline(PolynomialFeatures(9), StandardScaler(), Ridge(alpha=alpha))
        model.fit(x.reshape(-1, 1), y)
        predictions[index] = model.predict(grid_features)
        test_y = truth + rng.normal(0.0, NOISE_SD, len(GRID))
        errors[index] = np.mean((test_y - predictions[index]) ** 2)
    mean_prediction = predictions.mean(axis=0)
    bias_squared = np.mean((mean_prediction - truth) ** 2)
    variance = np.mean(predictions.var(axis=0, ddof=1))
    return {
        "alpha": float(alpha),
        "bias_squared": float(bias_squared),
        "variance": float(variance),
        "total": float(bias_squared + variance + NOISE_SD**2),
        "simulated_mse": float(errors.mean()),
    }
