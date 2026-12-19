"""SUP03 measurements: blobs, moons and circles, digits and random labels."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.datasets import load_digits, make_blobs, make_circles, make_moons
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

import cluster_metrics as cm

RESULTS = Path(__file__).resolve().parent / "results"
warnings.filterwarnings("ignore", message="Graph is not fully connected.*")


def evaluate(X: np.ndarray, labels: np.ndarray, true: np.ndarray, distances: np.ndarray | None = None) -> dict:
    own = {
        "silhouette": cm.silhouette(X, labels, distances),
        "davies_bouldin": cm.davies_bouldin(X, labels),
        "ari": cm.adjusted_rand(true, labels),
        "nmi": cm.normalized_mutual_info(true, labels),
    }
    reference = {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "ari": float(adjusted_rand_score(true, labels)),
        "nmi": float(normalized_mutual_info_score(true, labels)),
    }
    for key, value in own.items():
        if abs(value - reference[key]) > 1e-8:
            raise AssertionError(f"{key}: {value} vs {reference[key]}")
    return {key: round(value, 4) for key, value in own.items()}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    # 1. Three compact, separated blobs.
    X_blobs, y_blobs = make_blobs(n_samples=300, centers=[[-6, 0], [0, 0], [6, 0]], cluster_std=0.8, random_state=0)
    blobs_rows = []
    for k in (2, 3, 4, 5, 6):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X_blobs)
        row = {"k": k, **evaluate(X_blobs, labels, y_blobs)}
        blobs_rows.append(row)
        print("blobs", row)

    # 2. Two moons and two concentric circles, with compact and non-convex clusterers.
    shape_rows = []
    moons_scatter = None
    for name, X, y in (
        ("moons", *make_moons(n_samples=300, noise=0.05, random_state=0)),
        ("circles", *make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=0)),
    ):
        D = cm.pairwise_distances(X)
        models = {
            "KMeans k=2": KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X),
            "Spectral, 10 neighbours": SpectralClustering(
                n_clusters=2, affinity="nearest_neighbors", n_neighbors=10, assign_labels="kmeans", random_state=0
            ).fit_predict(X),
            "Agglomerative, single linkage": AgglomerativeClustering(n_clusters=2, linkage="single").fit_predict(X),
        }
        for method, labels in models.items():
            row = {"dataset": name, "method": method, **evaluate(X, labels, y, D)}
            shape_rows.append(row)
            print("shape", row)
        if name == "moons":
            moons_scatter = {
                "points": np.round(X, 4).tolist(),
                "true": y.tolist(),
                "kmeans": models["KMeans k=2"].tolist(),
                "single": models["Agglomerative, single linkage"].tolist(),
            }

    # 3. Digits, 1797 rows, 64 features, 10 known classes; k from 6 to 16.
    X_digits, y_digits = load_digits(return_X_y=True)
    D_digits = cm.pairwise_distances(X_digits)
    digits_rows = []
    for k in range(6, 17):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X_digits)
        row = {"k": k, **evaluate(X_digits, labels, y_digits, D_digits)}
        digits_rows.append(row)
        print("digits", row)
    best = {
        "silhouette": max(digits_rows, key=lambda row: row["silhouette"])["k"],
        "davies_bouldin": min(digits_rows, key=lambda row: row["davies_bouldin"])["k"],
        "ari": max(digits_rows, key=lambda row: row["ari"])["k"],
        "nmi": max(digits_rows, key=lambda row: row["nmi"])["k"],
    }
    print("digits best k by metric", best)

    # 4. Random label vectors against two true blobs: chance correction.
    _X_rand, y_rand = make_blobs(n_samples=100, centers=[[-2, 0], [2, 0]], cluster_std=0.8, random_state=1)
    rng = np.random.default_rng(0)
    chance_rows = []
    for k in (2, 5, 10, 20):
        aris, nmis = [], []
        for _ in range(500):
            pred = rng.integers(0, k, size=len(y_rand))
            aris.append(cm.adjusted_rand(y_rand, pred))
            nmis.append(cm.normalized_mutual_info(y_rand, pred))
        row = {
            "k": k,
            "ari_mean": round(float(np.mean(aris)), 4),
            "nmi_mean": round(float(np.mean(nmis)), 4),
        }
        chance_rows.append(row)
        print("chance", row)

    payload = {
        "blobs": {"rows": blobs_rows},
        "shapes": {"rows": shape_rows, "moons": moons_scatter},
        "digits": {"rows": digits_rows, "best": best, "rows_total": len(y_digits), "features": int(X_digits.shape[1])},
        "chance": {"trials": 500, "rows": chance_rows},
    }
    (RESULTS / "clustering_metrics.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote clustering_metrics.json")


if __name__ == "__main__":
    main()
