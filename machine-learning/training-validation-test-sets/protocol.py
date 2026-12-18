"""Splits, models and the random-label dataset used in F05."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 100
N_SELECTION_SPLITS = 50
K_CANDIDATES = list(range(1, 31))
NOISE_FEATURES = 500
NOISE_SEED = 0
LABEL_SEED = 1
K_FEATURES = 10


def load_cancer():
    data = load_breast_cancer()
    return np.asarray(data.data), np.asarray(data.target)


def split_three(x: np.ndarray, y: np.ndarray, seed: int):
    """Stratified 60/20/20 split: train, validation, test."""
    x_train, x_rest, y_train, y_rest = train_test_split(x, y, test_size=0.40, random_state=seed, stratify=y)
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.50, random_state=seed, stratify=y_rest
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def knn_model(k: int):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


def balanced_labels() -> np.ndarray:
    return np.array([0] * 284 + [1] * 285)


def noise_matrix(rows: int, seed: int = NOISE_SEED, columns: int = NOISE_FEATURES) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, columns))
