"""Model comparison, tree-count and max-features sweeps, and importances."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

import forest

RESULTS = Path(__file__).resolve().parent / "results"


def score(model, x_train, y_train, x_test, y_test) -> dict:
    predicted = model.predict(x_test)
    row = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "f1": float(f1_score(y_test, predicted, average="macro")),
        "train_accuracy": float(accuracy_score(y_train, model.predict(x_train))),
    }
    if hasattr(model, "oob_score_"):
        row["oob"] = float(model.oob_score_)
    return row


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    x_train, x_test, y_train, y_test, _images = forest.load_split()
    print("split", x_train.shape, x_test.shape)

    models = {
        "DecisionTree": DecisionTreeClassifier(random_state=0),
        "Bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=0),
            n_estimators=100,
            random_state=0,
            oob_score=True,
        ),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=0, oob_score=True),
    }
    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        row = {"name": name, **score(model, x_train, y_train, x_test, y_test)}
        rows.append(row)
        print(name, row)

    tree_counts = []
    for count in (1, 2, 5, 10, 25, 50, 100, 200, 400):
        model = RandomForestClassifier(n_estimators=count, random_state=0, oob_score=True).fit(x_train, y_train)
        row = {"trees": count, **score(model, x_train, y_train, x_test, y_test)}
        tree_counts.append(row)
        print("trees", row)

    print("trees rounded", [(row["trees"], f"{row['accuracy']:.4f}", f"{row['oob']:.4f}") for row in tree_counts])
    print("models rounded", [(row["name"], f"{row['accuracy']:.4f}", f"{row['f1']:.4f}") for row in rows])

    max_features = []
    for value in ("sqrt", 0.3, 0.5, 0.8, 1.0):
        model = RandomForestClassifier(n_estimators=100, max_features=value, random_state=0).fit(x_train, y_train)
        row = {"max_features": str(value), **score(model, x_train, y_train, x_test, y_test)}
        max_features.append(row)
        print("max_features", row)

    forest_model = RandomForestClassifier(n_estimators=100, random_state=0, oob_score=True).fit(x_train, y_train)
    mdi = forest_model.feature_importances_
    permutation = permutation_importance(forest_model, x_test, y_test, n_repeats=10, random_state=0)
    perm = permutation.importances_mean
    mdi_top = [int(index) for index in np.argsort(mdi)[::-1][:10]]
    perm_top = [int(index) for index in np.argsort(perm)[::-1][:10]]
    print("mdi top", [(index, round(float(mdi[index]), 4)) for index in mdi_top])
    print("perm top", [(index, round(float(perm[index]), 4)) for index in perm_top])

    payload = {
        "train_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "features": int(x_train.shape[1]),
        "models": rows,
        "tree_counts": tree_counts,
        "max_features": max_features,
        "importance": {
            "mdi_top": mdi_top,
            "mdi_values": [float(mdi[index]) for index in mdi_top],
            "perm_top": perm_top,
            "perm_values": [float(perm[index]) for index in perm_top],
        },
    }
    (RESULTS / "random_forest.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote random_forest.json")


if __name__ == "__main__":
    main()
