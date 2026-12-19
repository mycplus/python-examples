"""Hand check: four points, three partitions, all four metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

import cluster_metrics as cm

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    X = np.array([[0.0, 0.0], [2.0, 0.0], [8.0, 0.0], [10.0, 0.0]])
    true = np.array([0, 0, 1, 1])
    partitions = {
        "true pairs": [0, 0, 1, 1],
        "one point moved": [0, 0, 0, 1],
        "alternating": [0, 1, 0, 1],
    }
    payload = {"points": X.tolist(), "true": true.tolist(), "rows": []}
    for name, pred in partitions.items():
        pred_array = np.array(pred)
        own = {
            "silhouette": cm.silhouette(X, pred_array),
            "davies_bouldin": cm.davies_bouldin(X, pred_array),
            "ari": cm.adjusted_rand(true, pred_array),
            "nmi": cm.normalized_mutual_info(true, pred_array),
        }
        sklearn_values = {
            "silhouette": float(silhouette_score(X, pred_array)),
            "davies_bouldin": float(davies_bouldin_score(X, pred_array)),
            "ari": float(adjusted_rand_score(true, pred_array)),
            "nmi": float(normalized_mutual_info_score(true, pred_array)),
        }
        for key, value in own.items():
            if abs(value - sklearn_values[key]) > 1e-9:
                raise AssertionError(f"{name} {key}: {value} vs {sklearn_values[key]}")
        row = {"name": name, "pred": pred, **{key: round(value, 4) for key, value in own.items()}}
        payload["rows"].append(row)
        print("hand", row)
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
