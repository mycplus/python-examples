"""Breast-cancer data, kernels and a from-scratch hinge-loss linear SVM."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 0

TINY_X = np.array([[2.0, 2.0], [2.0, 3.0], [3.0, 2.0], [1.0, 1.0]])
TINY_Y = np.array([0, 0, 0, 1])


def load_split():
    data = load_breast_cancer()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.30, random_state=SEED, stratify=data.target
    )
    scaler = StandardScaler().fit(x_train)
    return (
        scaler.transform(x_train),
        scaler.transform(x_test),
        np.asarray(x_train),
        np.asarray(x_test),
        y_train,
        y_test,
        list(data.feature_names),
    )


def rbf_kernel_manual(first: np.ndarray, second: np.ndarray, gamma: float) -> np.ndarray:
    first = np.atleast_2d(first)
    second = np.atleast_2d(second)
    squared = (
        (first ** 2).sum(axis=1)[:, None]
        + (second ** 2).sum(axis=1)[None, :]
        - 2 * first @ second.T
    )
    return np.exp(-gamma * squared)


def train_pegasos(
    features: np.ndarray,
    labels: np.ndarray,
    epochs: int = 30,
    lam: float = 1e-3,
    seed: int = SEED,
) -> tuple[np.ndarray, float]:
    """Pegasos: stochastic sub-gradient descent on the hinge loss plus L2."""
    rng = np.random.default_rng(seed)
    signed = np.where(labels == 1, 1.0, -1.0)
    weights = np.zeros(features.shape[1])
    bias = 0.0
    step = 0
    for _ in range(epochs):
        for index in rng.permutation(features.shape[0]):
            step += 1
            rate = 1.0 / (lam * step)
            margin = signed[index] * (features[index] @ weights + bias)
            weights = (1.0 - rate * lam) * weights
            if margin < 1.0:
                weights = weights + rate * signed[index] * features[index]
                bias = bias + rate * signed[index]
    return weights, bias


def hinge_loss(features: np.ndarray, labels: np.ndarray, weights: np.ndarray, bias: float) -> float:
    signed = np.where(labels == 1, 1.0, -1.0)
    margins = signed * (features @ weights + bias)
    return float(np.mean(np.maximum(0.0, 1.0 - margins)))
