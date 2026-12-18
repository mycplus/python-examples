"""Datasets and linear-algebra helpers for F07."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.preprocessing import StandardScaler


def cancer_data():
    data = load_breast_cancer()
    x = data.data
    y = data.target
    x_standard = StandardScaler().fit_transform(x)
    return x, y, x_standard


def diabetes_standardized():
    data = load_diabetes()
    x = StandardScaler().fit_transform(data.data)
    y = data.target
    design = np.column_stack([np.ones(len(x)), x])
    return x, y, design


def cosine_to(x: np.ndarray, index: int) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1) * np.linalg.norm(x[index])
    return (x @ x[index]) / norms


def normal_equation(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.solve(design.T @ design, design.T @ y)


def with_duplicate(x: np.ndarray, noise: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    column = x[:, 0] + rng.normal(0, noise, len(x))
    return np.column_stack([np.ones(len(x)), x, column])


def reconstruction_error(x: np.ndarray, k: int) -> tuple[float, np.ndarray]:
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    reconstructed = (u[:, :k] * s[:k]) @ vt[:k]
    return float(np.linalg.norm(x - reconstructed) / np.linalg.norm(x))
