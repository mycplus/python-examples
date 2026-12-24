"""The snippet from the article: rank a mixed table and review the most unusual rows."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import IsolationForest


def main() -> None:
    data = load_breast_cancer()
    benign, malignant = np.flatnonzero(data.target == 1), np.flatnonzero(data.target == 0)
    rows = np.concatenate([benign, malignant[:20]])      # 357 usual rows, 20 unusual ones
    X, unusual = data.data[rows], data.target[rows] == 0

    model = IsolationForest(n_estimators=300, random_state=0).fit(X)
    score = -model.score_samples(X)                      # higher means more unusual

    print("flagged by predict():", np.sum(model.predict(X) == -1), "of", len(X))
    for budget in (10, 20, 40):
        review = np.argsort(-score)[:budget]
        print(f"review the top {budget}: {unusual[review].sum()} of 20 found")


if __name__ == "__main__":
    main()
