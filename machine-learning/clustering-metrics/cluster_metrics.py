"""Clustering metrics from scratch: silhouette, Davies-Bouldin, ARI and NMI."""

from __future__ import annotations

import numpy as np


def pairwise_distances(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    squared = np.sum(X * X, axis=1)
    d2 = squared[:, None] + squared[None, :] - 2 * X @ X.T
    np.maximum(d2, 0, out=d2)
    return np.sqrt(d2)


def silhouette(X: np.ndarray, labels: np.ndarray, distances: np.ndarray | None = None) -> float:
    """Mean silhouette coefficient; requires between 2 and n-1 clusters."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2 or len(classes) >= len(labels):
        raise ValueError("silhouette needs at least two clusters and at least one non-singleton")
    D = pairwise_distances(X) if distances is None else distances
    n = len(labels)
    a = np.zeros(n)
    b = np.full(n, np.inf)
    for cluster in classes:
        mask = labels == cluster
        size = int(mask.sum())
        if size > 1:
            a[mask] = D[np.ix_(mask, mask)].sum(axis=1) / (size - 1)
        other = ~mask
        if other.any():
            mean_to_cluster = D[:, mask].sum(axis=1) / size
            b[other] = np.minimum(b[other], mean_to_cluster[other])
    s = np.zeros(n)
    denom = np.maximum(a, b)
    valid = denom > 0
    s[valid] = (b[valid] - a[valid]) / denom[valid]
    for cluster in classes:
        mask = labels == cluster
        if int(mask.sum()) == 1:
            s[mask] = 0.0
    return float(np.mean(s))


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Davies-Bouldin index: lower is better, zero is the minimum."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    centroids = np.array([X[labels == cluster].mean(axis=0) for cluster in classes])
    scatter = np.array([np.mean(np.linalg.norm(X[labels == cluster] - centroids[index], axis=1)) for index, cluster in enumerate(classes)])
    centroid_distances = pairwise_distances(centroids)
    ratios = np.zeros((len(classes), len(classes)))
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i == j:
                continue
            if centroid_distances[i, j] == 0:
                ratios[i, j] = np.inf
            else:
                ratios[i, j] = (scatter[i] + scatter[j]) / centroid_distances[i, j]
    return float(np.mean(np.max(ratios, axis=1)))


def contingency(labels_true: np.ndarray, labels_pred: np.ndarray) -> np.ndarray:
    true = np.unique(labels_true, return_inverse=True)[1]
    pred = np.unique(labels_pred, return_inverse=True)[1]
    table = np.zeros((true.max() + 1, pred.max() + 1), dtype=int)
    np.add.at(table, (true, pred), 1)
    return table


def _choose2(values: np.ndarray) -> np.ndarray:
    return values * (values - 1) / 2


def adjusted_rand(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Hubert-Arabie adjusted Rand index."""
    table = contingency(np.asarray(labels_true), np.asarray(labels_pred))
    rows = table.sum(axis=1)
    cols = table.sum(axis=0)
    index = float(_choose2(table).sum())
    sum_rows = float(_choose2(rows).sum())
    sum_cols = float(_choose2(cols).sum())
    total = float(_choose2(np.array([table.sum()]))[0])
    expected = sum_rows * sum_cols / total
    maximum = 0.5 * (sum_rows + sum_cols)
    if maximum == expected:
        return 1.0 if index == maximum else 0.0
    return float((index - expected) / (maximum - expected))


def _entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log(p)))


def normalized_mutual_info(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """NMI with arithmetic normalisation, matching scikit-learn's default."""
    table = contingency(np.asarray(labels_true), np.asarray(labels_pred))
    total = table.sum()
    rows = table.sum(axis=1)
    cols = table.sum(axis=0)
    h_true = _entropy(rows)
    h_pred = _entropy(cols)
    if h_true + h_pred == 0:
        return 0.0
    p = table / total
    pr = rows / total
    pc = cols / total
    mask = table > 0
    mutual = float(np.sum(p[mask] * np.log(p[mask] / (pr[:, None] * pc[None, :])[mask])))
    return float(2 * mutual / (h_true + h_pred))
