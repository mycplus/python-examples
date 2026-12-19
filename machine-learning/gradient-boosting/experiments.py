"""Gradient boosting on diabetes and breast cancer, with learning-rate sweeps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, f1_score, root_mean_squared_error
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import boosting

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    x_train, x_test, y_train, y_test = boosting.load_diabetes_split()
    print("diabetes", x_train.shape, x_test.shape, "target std", round(float(np.std(y_train)), 2))

    tree = DecisionTreeRegressor(random_state=0).fit(x_train, y_train)
    forest = RandomForestRegressor(n_estimators=100, random_state=0).fit(x_train, y_train)
    baselines = {
        "mean_rmse": float(root_mean_squared_error(y_test, np.full(len(y_test), y_train.mean()))),
        "tree_rmse": float(root_mean_squared_error(y_test, tree.predict(x_test))),
        "forest_rmse": float(root_mean_squared_error(y_test, forest.predict(x_test))),
    }
    print("baselines", baselines)

    counts = []
    for n in (1, 10, 50, 100, 200, 400):
        model = GradientBoostingRegressor(n_estimators=n, learning_rate=0.05, random_state=0).fit(x_train, y_train)
        rmse = float(root_mean_squared_error(y_test, model.predict(x_test)))
        counts.append({"trees": n, "rmse": rmse})
        print("gbr", n, round(rmse, 4))

    learning = []
    for trees in (50, 100, 200):
        for rate in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
            model = GradientBoostingRegressor(
                n_estimators=trees, learning_rate=rate, random_state=0
            ).fit(x_train, y_train)
            rmse = float(root_mean_squared_error(y_test, model.predict(x_test)))
            learning.append({"trees": trees, "rate": rate, "rmse": rmse})
            print("lr", trees, rate, round(rmse, 4))

    xb_train, xb_test, yb_train, yb_test = boosting.load_breast_split()
    print("breast", xb_train.shape, xb_test.shape)
    breast = []
    for n in (1, 5, 10, 25, 50, 100, 200, 300):
        model = GradientBoostingClassifier(n_estimators=n, learning_rate=0.1, random_state=0).fit(xb_train, yb_train)
        predicted = model.predict(xb_test)
        row = {
            "trees": n,
            "accuracy": float(accuracy_score(yb_test, predicted)),
            "f1": float(f1_score(yb_test, predicted, average="macro")),
        }
        breast.append(row)
        print("gbc", row)

    ada = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=200, random_state=0
    ).fit(xb_train, yb_train)
    forest_clf = RandomForestClassifier(n_estimators=100, random_state=0).fit(xb_train, yb_train)
    breast_baselines = {
        "adaboost_accuracy": float(accuracy_score(yb_test, ada.predict(xb_test))),
        "adaboost_f1": float(f1_score(yb_test, ada.predict(xb_test), average="macro")),
        "forest_accuracy": float(accuracy_score(yb_test, forest_clf.predict(xb_test))),
        "forest_f1": float(f1_score(yb_test, forest_clf.predict(xb_test), average="macro")),
    }
    print("breast baselines", {key: round(value, 4) for key, value in breast_baselines.items()})

    print("counts rounded", [(row["trees"], f"{row['rmse']:.2f}") for row in counts])
    print("learning rounded", [(row["trees"], row["rate"], f"{row['rmse']:.2f}") for row in learning])
    print("breast rounded", [(row["trees"], f"{row['accuracy']:.4f}", f"{row['f1']:.4f}") for row in breast])

    payload = {
        "diabetes": {
            "train_rows": int(x_train.shape[0]),
            "test_rows": int(x_test.shape[0]),
            "target_std": float(np.std(y_train)),
            "baselines": baselines,
            "counts": counts,
            "learning": learning,
        },
        "breast": {
            "train_rows": int(xb_train.shape[0]),
            "test_rows": int(xb_test.shape[0]),
            "counts": breast,
            "baselines": breast_baselines,
        },
    }
    (RESULTS / "gradient_boosting.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote gradient_boosting.json")


if __name__ == "__main__":
    main()
