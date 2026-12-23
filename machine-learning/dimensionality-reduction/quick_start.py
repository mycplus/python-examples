"""The snippet from the article: a short report on any two-dimensional map."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors


def neighbours_kept(X, Z, k=10):
    before = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(return_distance=False)
    after = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors(return_distance=False)
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(before, after)])


def main() -> None:
    X, _ = load_digits(return_X_y=True)
    maps = {
        "PCA": PCA(n_components=2).fit_transform(X),
        "t-SNE": TSNE(init="pca", random_state=0).fit_transform(X),
        "random": np.random.default_rng(0).normal(size=(len(X), 2)),
    }
    for name, Z in maps.items():
        trust = trustworthiness(X, Z, n_neighbors=10)
        continuity = trustworthiness(Z, X, n_neighbors=10)   # same function, arguments swapped
        print(f"{name:7} trust {trust:.2f}  continuity {continuity:.2f}  neighbours kept {neighbours_kept(X, Z):.0%}")


if __name__ == "__main__":
    main()
