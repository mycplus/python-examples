"""Hand check: eight points on a line, eps 0.2 and min_samples 3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN

import dbscan_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    X = lab.HAND_POINTS
    result = lab.dbscan(X, lab.HAND_EPS, lab.HAND_MIN_SAMPLES)
    sklearn_labels = DBSCAN(eps=lab.HAND_EPS, min_samples=lab.HAND_MIN_SAMPLES).fit_predict(X)
    payload = {
        "points": [float(v) for v in X[:, 0]],
        "eps": lab.HAND_EPS,
        "min_samples": lab.HAND_MIN_SAMPLES,
        "labels": [int(v) for v in result["labels"]],
        "sklearn_labels": [int(v) for v in sklearn_labels],
        "core_points": [float(v) for v in X[result["core"], 0]],
        "border_points": [float(v) for v in X[result["border"], 0]],
        "noise_points": [float(v) for v in X[result["noise"], 0]],
        "clusters": result["clusters"],
        "core_count": result["core_count"],
        "border_count": result["border_count"],
        "noise_count": result["noise_count"],
        "labels_equal": bool(np.array_equal(result["labels"], sklearn_labels)),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
