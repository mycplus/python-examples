"""Trustworthiness and continuity for dimensionality-reduction embeddings."""

from __future__ import annotations

import numpy as np


def pairwise_distances(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    squared = np.sum(X * X, axis=1)
    d2 = squared[:, None] + squared[None, :] - 2 * X @ X.T
    np.maximum(d2, 0, out=d2)
    return np.sqrt(d2)


def _orders(distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    D = np.array(distances, dtype=float, copy=True)
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, D.shape[0] + 1), axis=1)
    return order, ranks


def trustworthiness_scores(distances_original: np.ndarray, distances_embedded: np.ndarray, ks: list[int]) -> list[float]:
    """Trustworthiness for several neighbourhood sizes, reusing the two distance matrices."""
    n = distances_original.shape[0]
    order_original, ranks_original = _orders(distances_original)
    order_embedded, _ = _orders(distances_embedded)
    scores = []
    for k in ks:
        penalty = 0
        for i in range(n):
            false = np.setdiff1d(order_embedded[i, :k], order_original[i, :k], assume_unique=True)
            if false.size:
                penalty += int(np.sum(ranks_original[i, false] - k))
        denominator = n * k * (2 * n - 3 * k - 1)
        scores.append(1.0 - 2.0 * penalty / denominator)
    return scores


def trustworthiness(X: np.ndarray, embedding: np.ndarray, k: int) -> float:
    D_original = pairwise_distances(X)
    D_embedded = pairwise_distances(embedding)
    return trustworthiness_scores(D_original, D_embedded, [k])[0]


def continuity_scores(distances_original: np.ndarray, distances_embedded: np.ndarray, ks: list[int]) -> list[float]:
    return trustworthiness_scores(distances_embedded, distances_original, ks)


def continuity(X: np.ndarray, embedding: np.ndarray, k: int) -> float:
    return trustworthiness(embedding, X, k)
