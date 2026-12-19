"""XGBoost against the sklearn baselines, with counts, depth and early stopping."""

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
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

import data

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    import xgboost
    print("xgboost", xgboost.__version__, "learning rates 0.05 and 0.1, depths 1 to 6, 200 and 400 trees")
    x_train, x_test, y_train, y_test = data.load_diabetes_split()
    print("diabetes", x_train.shape, x_test.shape)

    tree = DecisionTreeRegressor(random_state=0).fit(x_train, y_train)
    forest = RandomForestRegressor(n_estimators=100, random_state=0).fit(x_train, y_train)
    sklearn_gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=0).fit(x_train, y_train)
    xgb_200 = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=0, n_jobs=1).fit(x_train, y_train)
    baselines = {
        "mean": float(root_mean_squared_error(y_test, np.full(len(y_test), y_train.mean()))),
        "tree": float(root_mean_squared_error(y_test, tree.predict(x_test))),
        "forest": float(root_mean_squared_error(y_test, forest.predict(x_test))),
        "sklearn_boosting_200": float(root_mean_squared_error(y_test, sklearn_gb.predict(x_test))),
        "xgboost_200": float(root_mean_squared_error(y_test, xgb_200.predict(x_test))),
    }
    print("baselines", baselines)

    counts = []
    for n in (1, 10, 50, 100, 200, 400):
        model = XGBRegressor(n_estimators=n, learning_rate=0.05, max_depth=3, random_state=0, n_jobs=1).fit(x_train, y_train)
        rmse = float(root_mean_squared_error(y_test, model.predict(x_test)))
        reference = GradientBoostingRegressor(n_estimators=n, learning_rate=0.05, max_depth=3, random_state=0)
        reference.fit(x_train, y_train)
        sklearn_rmse = float(root_mean_squared_error(y_test, reference.predict(x_test)))
        counts.append({"trees": n, "rmse": rmse, "sklearn_rmse": sklearn_rmse})
        print("trees", n, round(rmse, 4), "sklearn", round(sklearn_rmse, 4))

    depths = []
    for depth in (1, 2, 3, 4, 6):
        model = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=depth, random_state=0, n_jobs=1).fit(x_train, y_train)
        rmse = float(root_mean_squared_error(y_test, model.predict(x_test)))
        depths.append({"depth": depth, "rmse": rmse})
        print("depth", depth, round(rmse, 4))

    xtr, xval, ytr, yval = train_test_split(x_train, y_train, test_size=0.2, random_state=1)
    early = []
    for depth in (1, 2, 3):
        model = XGBRegressor(
            n_estimators=2000, learning_rate=0.05, max_depth=depth, random_state=0, n_jobs=1,
            early_stopping_rounds=20, eval_metric="rmse",
        ).fit(xtr, ytr, eval_set=[(xval, yval)], verbose=False)
        rmse = float(root_mean_squared_error(y_test, model.predict(x_test)))
        kept = int(model.best_iteration) + 1
        manual = model.predict(x_test, iteration_range=(0, kept))
        early.append({
            "depth": depth,
            "best_iteration": int(model.best_iteration),
            "trees_kept": kept,
            "trees_built": int(model.get_booster().num_boosted_rounds()),
            "validation_rmse": float(model.best_score),
            "rmse": rmse,
            "predict_uses_best": bool(np.array_equal(manual, model.predict(x_test))),
        })
        print("early", depth, early[-1])

    xb_train, xb_test, yb_train, yb_test = data.load_breast_split()
    print("breast", xb_train.shape, xb_test.shape)
    classifiers = {
        "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=0, n_jobs=1),
        "sklearn boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=0),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=200, random_state=0
        ),
        "random forest": RandomForestClassifier(n_estimators=100, random_state=0),
    }
    majority = float(max(yb_test.mean(), 1 - yb_test.mean()))
    print("breast majority class rate", round(majority, 4), "benign", int(yb_test.sum()), "of", len(yb_test))
    breast = []
    for name, model in classifiers.items():
        model.fit(xb_train, yb_train)
        predicted = model.predict(xb_test)
        row = {
            "name": name,
            "accuracy": float(accuracy_score(yb_test, predicted)),
            "f1": float(f1_score(yb_test, predicted, average="macro")),
        }
        breast.append(row)
        print("breast", row)

    print("baselines rounded", {key: f"{value:.2f}" for key, value in baselines.items()})
    print("counts rounded", [(row["trees"], f"{row['rmse']:.2f}") for row in counts])
    print("sklearn counts rounded", [(row["trees"], f"{row['sklearn_rmse']:.2f}") for row in counts])
    print("depths rounded", [(row["depth"], f"{row['rmse']:.2f}") for row in depths])
    print("early rounded", [(row["depth"], row["best_iteration"], f"{row['rmse']:.2f}") for row in early])
    print("early kept", [(row["depth"], row["trees_kept"], row["trees_built"], f"{row['validation_rmse']:.2f}",
                          row["predict_uses_best"]) for row in early])
    print("breast rounded", [(row["name"], f"{row['accuracy']:.4f}", f"{row['f1']:.4f}") for row in breast])

    payload = {
        "diabetes": {
            "train_rows": int(x_train.shape[0]),
            "test_rows": int(x_test.shape[0]),
            "baselines": baselines,
            "counts": counts,
            "depths": depths,
            "early": early,
            "early_train_rows": len(xtr),
            "early_validation_rows": len(xval),
        },
        "breast": {
            "train_rows": int(xb_train.shape[0]),
            "test_rows": int(xb_test.shape[0]),
            "majority": majority,
            "models": breast,
        },
    }
    (RESULTS / "xgboost.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote xgboost.json")


if __name__ == "__main__":
    main()
