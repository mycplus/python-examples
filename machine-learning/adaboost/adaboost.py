"""Breast-cancer split and a from-scratch discrete AdaBoost with decision stumps."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

SEED = 0
TINY_X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]])
TINY_Y = np.array([0, 0, 1, 0, 1, 0, 1, 1])


def load_split():
    data = load_breast_cancer()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.30, random_state=SEED, stratify=data.target
    )
    return np.asarray(x_train), np.asarray(x_test), np.asarray(y_train), np.asarray(y_test)


def train_adaboost(
    features: np.ndarray,
    labels: np.ndarray,
    n_estimators: int = 200,
    learning_rate: float = 1.0,
    seed: int = SEED,
) -> dict:
    """Discrete AdaBoost (SAMME with two classes): reweight misclassified rows."""
    rows = features.shape[0]
    weights = np.full(rows, 1.0 / rows)
    stumps = []
    errors = []
    alphas = []
    weight_history = []
    for _ in range(n_estimators):
        stump = DecisionTreeClassifier(max_depth=1, random_state=seed)
        stump.fit(features, labels, sample_weight=weights)
        predicted = stump.predict(features)
        error = float(weights[predicted != labels].sum() / weights.sum())
        error = float(np.clip(error, 1e-10, 1.0 - 1e-10))
        alpha = learning_rate * float(np.log((1.0 - error) / error))
        weights = weights * np.exp(alpha * (predicted != labels))
        weights = weights / weights.sum()
        stumps.append(stump)
        errors.append(error)
        alphas.append(alpha)
        weight_history.append(weights.copy())
    return {
        "stumps": stumps,
        "errors": errors,
        "alphas": alphas,
        "weights": weight_history,
        "first_weights": weight_history[0],
    }


def vote(model: dict, features: np.ndarray) -> np.ndarray:
    """Weighted vote of the stumps; this is how SAMME predicts."""
    scores = np.zeros(features.shape[0])
    for stump, alpha in zip(model["stumps"], model["alphas"]):
        scores += alpha * stump.predict(features)
    return (scores > 0.5 * sum(model["alphas"])).astype(int)
