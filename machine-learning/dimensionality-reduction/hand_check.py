"""Hand check: explained variance for four points and trustworthiness for six."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.manifold import trustworthiness as sklearn_trustworthiness

import embedding_metrics as em

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    # 1. Explained variance and reconstruction with two features, four rows.
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 0.0], [3.0, 1.0]])
    mean = X.mean(axis=0)
    centered = X - mean
    covariance = centered.T @ centered / len(X)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    evr = eigenvalues / eigenvalues.sum()
    score = centered @ eigenvectors[:, 0]
    reconstruction = np.outer(score, eigenvectors[:, 0])
    mse_one = float(np.mean((centered - reconstruction) ** 2))
    print("mean", mean, "covariance", covariance.tolist())
    print("eigenvalues", [round(float(v), 4) for v in eigenvalues], "evr", [round(float(v), 4) for v in evr], "mse1", round(mse_one, 4), "total variance", round(float(eigenvalues.sum()), 4))

    # 2. Trustworthiness and continuity for six points on a line, two of them swapped.
    original = np.array([[0.0], [1.0], [3.0], [6.0], [10.0], [15.0]])
    embedded = np.array([[0.0], [1.0], [3.0], [2.0], [4.0], [5.0]])
    D_original = em.pairwise_distances(original)
    D_embedded = em.pairwise_distances(embedded)
    trust = em.trustworthiness_scores(D_original, D_embedded, [1])[0]
    reference_trust = float(sklearn_trustworthiness(original, embedded, n_neighbors=1))
    print("trust own/sklearn", round(trust, 6), round(reference_trust, 6))

    order_original, ranks_original = em._orders(D_original)
    order_embedded, _ = em._orders(D_embedded)
    excess = []
    for i in range(6):
        false = np.setdiff1d(order_embedded[i, :1], order_original[i, :1], assume_unique=True)
        for j in false:
            excess.append({"point": i, "false_neighbour": int(j), "rank": int(ranks_original[i, j]), "excess": int(ranks_original[i, j] - 1)})
    print("excess", excess)
    payload = {
        "pca": {
            "data": X.tolist(),
            "covariance": covariance.tolist(),
            "eigenvalues": [round(float(v), 4) for v in eigenvalues],
            "evr": [round(float(v), 4) for v in evr],
            "mse_one_component": round(mse_one, 4),
            "total_variance": round(float(eigenvalues.sum()), 4),
        },
        "trust": {
            "original": original.ravel().tolist(),
            "embedded": embedded.ravel().tolist(),
            "k": 1,
            "excess": excess,
            "penalty": int(sum(item["excess"] for item in excess)),
            "denominator": 48,
            "trustworthiness": round(float(trust), 4),
        },
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
