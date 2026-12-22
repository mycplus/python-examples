"""t-SNE helpers for UL07: digits, trust, label checks and distortion measures."""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.neighbors import NearestNeighbors


def digits():
    X, y = load_digits(return_X_y=True)
    return X, y


def fit_tsne(X, perplexity=30, seed=0, init="pca"):
    """The SUP04 t-SNE configuration: 2D, PCA init, auto learning rate, Barnes-Hut."""
    model = TSNE(n_components=2, random_state=seed, init=init, learning_rate="auto", perplexity=perplexity, method="barnes_hut")
    Z = model.fit_transform(X)
    return Z, float(model.kl_divergence_)


def knn_loo(Z, y, k):
    """Leave-one-out k-nearest-neighbour label accuracy in the map."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    idx = nn.kneighbors(Z, return_distance=False)[:, 1:]
    pred = np.array([np.bincount(y[row]).argmax() for row in idx])
    return float((pred == y).mean())


def map_scores(Z, X, y):
    return {
        "trust": float(trustworthiness(X, Z, n_neighbors=10)),
        "continuity": float(trustworthiness(Z, X, n_neighbors=10)),
        "one_nn": knn_loo(Z, y, 1),
        "five_nn": knn_loo(Z, y, 5),
        "silhouette": float(silhouette_score(Z, y)),
    }


def class_geometry(Z, y):
    """Convex-hull area, mean distance to the class centroid and count per digit."""
    rows = []
    for digit in range(10):
        points = Z[y == digit]
        rows.append({
            "digit": digit,
            "count": len(points),
            "spread2": float(np.mean(np.linalg.norm(points - points.mean(axis=0), axis=1))),
            "area2": float(ConvexHull(points).volume),
        })
    return rows


def centroid_distances(Z, y):
    cents = np.vstack([Z[y == digit].mean(axis=0) for digit in range(10)])
    return pairwise_distances(cents)


def global_rank_correlation(D_high, D_low):
    tri = np.triu_indices(len(D_high), 1)
    return float(spearmanr(D_high[tri], D_low[tri]).statistic)
