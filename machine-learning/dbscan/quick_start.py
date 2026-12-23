"""The two snippets from the article: choosing eps without labels, and labelling new points."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.datasets import make_moons
from sklearn.neighbors import NearestNeighbors


def knee_eps(X, min_samples):
    # kneighbors(X) counts each point as its own first neighbour, and so does DBSCAN
    distance, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    curve = np.sort(distance[:, -1])
    height = (curve - curve[0]) / (curve[-1] - curve[0])
    return curve[np.argmax(np.linspace(0, 1, len(curve)) - height)]


def label_new(model, X_new):
    core_labels = model.labels_[model.core_sample_indices_]
    distance, index = NearestNeighbors(n_neighbors=1).fit(model.components_).kneighbors(X_new)
    return np.where(distance[:, 0] <= model.eps, core_labels[index[:, 0]], -1)


def main(seed: int = 5) -> None:
    X, _ = make_moons(300, noise=0.05, random_state=seed)

    start = knee_eps(X, min_samples=8)
    for factor in (1, 1.1, 1.25, 1.5, 2, 3):
        labels = DBSCAN(eps=factor * start, min_samples=8).fit_predict(X)
        print(f"eps {factor * start:.3f}  clusters {labels.max() + 1}  noise {np.sum(labels == -1)}")

    labels = HDBSCAN(min_cluster_size=20, copy=True).fit_predict(X)
    print("HDBSCAN  clusters", labels.max() + 1, " noise", np.sum(labels == -1))

    model = DBSCAN(eps=1.25 * start, min_samples=8).fit(X)
    print(label_new(model, [[0.0, 1.0], [1.0, -0.5], [3.0, 3.0]]))


if __name__ == "__main__":
    main()
