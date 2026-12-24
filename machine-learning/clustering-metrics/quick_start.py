"""The snippet from the article: score a clustering, and compare it with data that has no groups."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def baseline(X, k, draws=20):
    """Best silhouette that k-means reaches on evenly scattered points, in a box along the PCA axes."""
    P = PCA().fit_transform(X)
    rng = np.random.default_rng(0)
    scores = []
    for _ in range(draws):
        fake = rng.uniform(P.min(axis=0), P.max(axis=0), size=P.shape)
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(fake)
        scores.append(silhouette_score(fake, labels))
    return max(scores)


def main() -> None:
    X = StandardScaler().fit_transform(load_wine().data)
    for k in (2, 3, 4, 5):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
        print(f"k {k}  silhouette {silhouette_score(X, labels):.3f}  no groups {baseline(X, k):.3f}  "
              f"Davies-Bouldin {davies_bouldin_score(X, labels):.2f}  sizes {np.bincount(labels)}")


if __name__ == "__main__":
    main()
