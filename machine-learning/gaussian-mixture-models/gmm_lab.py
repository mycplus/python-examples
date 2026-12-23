"""Gaussian mixture helpers for UL05: blobs, BIC, EM responsibilities and k-means."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


def blobs(name: str):
    """Two 300-point, three-class sets: the SUP03 set and a variable-variance set."""
    if name == "sup03":
        return make_blobs(n_samples=300, centers=[[-6, 0], [0, 0], [6, 0]], cluster_std=0.8, random_state=0)
    return make_blobs(n_samples=300, centers=[[-3, 0], [0, 0], [3, 0]], cluster_std=[0.5, 1.2, 0.5], random_state=0)


def n_params(k: int, d: int = 2) -> int:
    """Full-covariance GMM parameter count: weights, means and symmetric covariances."""
    return (k - 1) + k * d + k * d * (d + 1) // 2


def fit_gmm(X, k: int, seed: int = 0, n_init: int = 5):
    return GaussianMixture(n_components=k, covariance_type="full", random_state=seed, n_init=n_init).fit(X)


def kmeans_labels(X, k: int, seed: int = 0):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


def bic_table(X, y, ks=range(1, 7)):
    rows = []
    n = len(X)
    for k in ks:
        model = fit_gmm(X, k, seed=0)
        bic = float(model.bic(X))
        params = n_params(k, X.shape[1])
        repaired = -2.0 * float(model.score(X)) * n + params * np.log(n)
        rows.append({
            "k": k,
            "bic": round(bic, 1),
            "params": params,
            "ari": round(float(adjusted_rand_score(y, model.predict(X))), 4),
            "bic_from_score": round(repaired, 1),
        })
    return rows


def assignment_stats(model, X, y, km):
    proba = model.predict_proba(X)
    hard = model.predict(X)
    maxp = proba.max(axis=1)
    uncertain = maxp < 0.9
    disagree = hard != km
    worst = int(np.argmin(maxp))
    return {
        "hard_sizes": [int(v) for v in np.bincount(hard)],
        "kmeans_sizes": [int(v) for v in np.bincount(km)],
        "soft_expected_sizes": [round(float(v), 2) for v in proba.sum(axis=0)],
        "uncertain_090": int(uncertain.sum()),
        "uncertain_095": int((maxp < 0.95).sum()),
        "mean_max_prob": round(float(maxp.mean()), 4),
        "min_max_prob": round(float(maxp.min()), 4),
        "hard_kmeans_agreement": int((hard == km).sum()),
        "disagree_count": int(disagree.sum()),
        "disagree_max_probs": [round(float(v), 3) for v in maxp[disagree]],
        "disagree_hard": [int(v) for v in hard[disagree]],
        "disagree_kmeans": [int(v) for v in km[disagree]],
        "worst_point": [round(float(v), 3) for v in X[worst]],
        "worst_responsibilities": [round(float(v), 4) for v in proba[worst]],
        "worst_hard": int(hard[worst]),
        "worst_kmeans": int(km[worst]),
    }
