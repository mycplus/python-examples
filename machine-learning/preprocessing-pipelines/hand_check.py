"""Hand check for SUP08: tiny imputation, scaling and one-hot calculations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    train = np.array([[1.0], [np.nan], [3.0], [100.0]])
    median_imputer = SimpleImputer(strategy="median", add_indicator=True).fit(train)
    mean_imputer = SimpleImputer(strategy="mean").fit(train)
    scaler = StandardScaler().fit(np.array([[1.0], [2.0], [3.0]]))
    scaled = scaler.transform(np.array([[1.0], [2.0], [4.0]]))[:, 0]
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(np.array([["small"], ["medium"], ["large"]]))
    encoded = onehot.transform(np.array([["large"], ["unseen"]])).astype(int).tolist()
    payload = {
        "impute": {
            "train": [1.0, None, 3.0, 100.0],
            "median": round(float(median_imputer.statistics_[0]), 4),
            "mean": round(float(mean_imputer.statistics_[0]), 4),
            "median_transform": median_imputer.transform(train).astype(float).tolist(),
            "indicator_column": "second column is 1 only for the missing row",
        },
        "scale": {
            "train": [1.0, 2.0, 3.0],
            "mean": round(float(scaler.mean_[0]), 4),
            "scale": round(float(scaler.scale_[0]), 4),
            "transform_input": [1.0, 2.0, 4.0],
            "transformed": [round(float(v), 4) for v in scaled],
        },
        "onehot": {
            "categories": [str(v) for v in onehot.categories_[0]],
            "large": encoded[0],
            "unseen": encoded[1],
        },
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
