"""Hierarchical clustering helpers for UL03: SUP03 data, linkages, cuts and tree fit."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_circles, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score

METHODS = ("single", "complete", "average", "ward")


def data(name: str, seed: int = 0):
    """The SUP03 shape generator: 300 points, noise 0.05, seed 0 for the main run."""
    if name == "moons":
        return make_moons(n_samples=300, noise=0.05, random_state=seed)
    return make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=seed)


def tree(X, method: str):
    return linkage(X, method=method, metric="euclidean")


def cut_labels(Z, k: int = 2):
    return fcluster(Z, k, criterion="maxclust")


def summary(Z, X, y, labels):
    D = pdist(X)
    h2 = float(Z[-2, 2])
    root = float(Z[-1, 2])
    cut = (h2 + root) / 2.0
    cut_lab = fcluster(Z, cut, criterion="distance")
    sizes = sorted([int(v) for v in np.bincount(labels) if v > 0], reverse=True)
    return {
        "ari": round(float(adjusted_rand_score(y, labels)), 4),
        "silhouette": round(float(silhouette_score(X, labels)), 4),
        "cophenetic": round(float(cophenet(Z, D)[0]), 4),
        "sizes": sizes,
        "h2": round(h2, 4),
        "root": round(root, 4),
        "cut": round(cut, 4),
        "cut_ari": round(float(adjusted_rand_score(y, cut_lab)), 4),
        "cut_sizes": sorted([int(v) for v in np.bincount(cut_lab) if v > 0], reverse=True),
    }


def sklearn_labels(X, method: str, k: int = 2):
    return AgglomerativeClustering(n_clusters=k, linkage=method).fit_predict(X)
