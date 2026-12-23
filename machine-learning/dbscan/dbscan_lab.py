"""DBSCAN from scratch, k-distance knee, and helpers for UL04."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_circles, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

DATA = {"moons": lambda seed: make_moons(n_samples=300, noise=0.05, random_state=seed), "circles": lambda seed: make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=seed)}
HAND_POINTS = np.array([[0.0], [0.1], [0.2], [0.35], [1.0], [1.1], [1.2], [2.0]])
HAND_EPS = 0.2
HAND_MIN_SAMPLES = 3


def dbscan(X: np.ndarray, eps: float, min_samples: int) -> dict:
    """Classic DBSCAN: core points expand clusters; border points join a core; the rest is noise."""
    X = np.asarray(X, dtype=float)
    n = len(X)
    diff = X[:, None, :] - X[None, :, :]
    distances = np.sqrt((diff**2).sum(axis=2))
    neighbors = [np.flatnonzero(distances[i] <= eps) for i in range(n)]
    core = np.array([len(neighbors[i]) >= min_samples for i in range(n)])
    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cluster = 0
    for start in range(n):
        if visited[start] or not core[start]:
            continue
        visited[start] = True
        labels[start] = cluster
        queue = [start]
        while queue:
            point = queue.pop()
            if not core[point]:
                continue
            for neighbor in neighbors[point]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    labels[neighbor] = cluster
                    if core[neighbor]:
                        queue.append(neighbor)
        cluster += 1
    border = (labels >= 0) & (~core)
    return {
        "labels": labels,
        "core": core,
        "border": border,
        "noise": labels == -1,
        "clusters": cluster,
        "core_count": int(core.sum()),
        "border_count": int(border.sum()),
        "noise_count": int((labels == -1).sum()),
    }


def k_distance(X: np.ndarray, k: int) -> dict:
    """Sorted k-th neighbour distance, counting each point as its own first neighbour, as DBSCAN's min_samples does.

    With k equal to min_samples, the value for a point is the smallest eps that makes it a core point.
    The returned eps is the value farthest from the straight line between the ends of the sorted curve.
    """
    distances, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    sorted_distances = np.sort(distances[:, -1])
    x = np.linspace(0.0, 1.0, len(sorted_distances))
    y = (sorted_distances - sorted_distances[0]) / (sorted_distances[-1] - sorted_distances[0])
    chord_distance = np.abs(y - x) / np.sqrt(2.0)
    knee_index = int(np.argmax(chord_distance))
    return {
        "k": k,
        "eps": float(sorted_distances[knee_index]),
        "knee_index": knee_index,
        "sorted_distances": [round(float(v), 4) for v in sorted_distances],
    }


def summarize(labels: np.ndarray, y: np.ndarray) -> dict:
    return {
        "ari": round(float(adjusted_rand_score(y, labels)), 4),
        "clusters": len(set(labels.tolist()) - {-1}),
        "noise": int(np.sum(labels == -1)),
    }
