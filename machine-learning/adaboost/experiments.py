"""AdaBoost from stumps: model comparison, tree counts and label noise."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

import adaboost

RESULTS = Path(__file__).resolve().parent / "results"


def score(model, x_test, y_test) -> dict:
    predicted = model.predict(x_test)
    return {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "f1": float(f1_score(y_test, predicted, average="macro")),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    x_train, x_test, y_train, y_test = adaboost.load_split()
    print("split", x_train.shape, x_test.shape)

    stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(x_train, y_train)
    stump_row = {"name": "Decision stump", **score(stump, x_test, y_test)}
    print("stump", stump_row)

    counts = []
    for n in (1, 5, 10, 25, 50, 100, 200):
        model = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=n, random_state=0
        ).fit(x_train, y_train)
        row = {"stumps": n, **score(model, x_test, y_test)}
        counts.append(row)
        print("ada", row)

    forest = RandomForestClassifier(n_estimators=100, random_state=0).fit(x_train, y_train)
    forest_row = {"name": "Random forest", **score(forest, x_test, y_test)}
    print("forest", forest_row)

    full = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=200, random_state=0
    ).fit(x_train, y_train)
    first = {
        "errors": [float(value) for value in full.estimator_errors_[:10]],
        "alphas": [float(value) for value in full.estimator_weights_[:10]],
    }
    print("first errors", np.round(first["errors"], 4))
    print("first alphas", np.round(first["alphas"], 4))

    scratch = adaboost.train_adaboost(x_train, y_train, n_estimators=200)
    scratch_check = {
        "error_difference": float(np.max(np.abs(np.array(scratch["errors"]) - full.estimator_errors_))),
        "alpha_difference": float(np.max(np.abs(np.array(scratch["alphas"]) - full.estimator_weights_))),
        "scratch_accuracy": float(accuracy_score(y_test, adaboost.vote(scratch, x_test))),
        "library_accuracy": float(accuracy_score(y_test, full.predict(x_test))),
        "agreement": float(np.mean(adaboost.vote(scratch, x_test) == full.predict(x_test))),
    }
    print("scratch check", scratch_check)

    print("counts rounded", [(row["stumps"], f"{row['accuracy']:.4f}", f"{row['f1']:.4f}") for row in counts])
    print("models rounded", f"stump {stump_row['accuracy']:.4f}", f"forest {forest_row['accuracy']:.4f}")
    print("first rounded", [round(value, 4) for value in first["errors"]], [round(value, 4) for value in first["alphas"]])
    print(f"scratch rounded error {scratch_check['error_difference']:.3e} alpha {scratch_check['alpha_difference']:.3e}")

    rng = np.random.default_rng(0)
    noise = []
    for rate in (0.0, 0.05, 0.10, 0.20):
        labels = y_train.copy()
        if rate > 0:
            flip = rng.choice(len(labels), size=int(rate * len(labels)), replace=False)
            labels[flip] = 1 - labels[flip]
        ada = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=200, random_state=0
        ).fit(x_train, labels)
        rf = RandomForestClassifier(n_estimators=100, random_state=0).fit(x_train, labels)
        row = {
            "noise": rate,
            "adaboost": float(accuracy_score(y_test, ada.predict(x_test))),
            "random_forest": float(accuracy_score(y_test, rf.predict(x_test))),
        }
        noise.append(row)
        print("noise", row)

    print("noise rounded", [(row["noise"], f"{row['adaboost']:.4f}", f"{row['random_forest']:.4f}") for row in noise])

    # One flip draw is noisy, so repeat each noise level with ten independent draws.
    repeats = []
    for rate in (0.05, 0.10, 0.20):
        ada_scores, rf_scores = [], []
        for draw in range(10):
            labels = y_train.copy()
            flip = np.random.default_rng(100 + draw).choice(len(labels), size=int(rate * len(labels)), replace=False)
            labels[flip] = 1 - labels[flip]
            ada = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=200, random_state=0
            ).fit(x_train, labels)
            rf = RandomForestClassifier(n_estimators=100, random_state=0).fit(x_train, labels)
            ada_scores.append(float(accuracy_score(y_test, ada.predict(x_test))))
            rf_scores.append(float(accuracy_score(y_test, rf.predict(x_test))))
        row = {
            "noise": rate,
            "draws": 10,
            "adaboost": ada_scores,
            "random_forest": rf_scores,
            "adaboost_mean": float(np.mean(ada_scores)),
            "random_forest_mean": float(np.mean(rf_scores)),
            "adaboost_below": int(sum(a < r for a, r in zip(ada_scores, rf_scores))),
        }
        repeats.append(row)
        print(
            "noise repeats",
            rate,
            f"adaboost mean {row['adaboost_mean']:.4f} range {min(ada_scores):.4f} to {max(ada_scores):.4f}",
            f"forest mean {row['random_forest_mean']:.4f} range {min(rf_scores):.4f} to {max(rf_scores):.4f}",
            f"adaboost below forest in {row['adaboost_below']} of 10",
        )

    payload = {
        "train_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "stump": stump_row,
        "counts": counts,
        "forest": forest_row,
        "first": first,
        "scratch_check": scratch_check,
        "noise": noise,
        "noise_repeats": repeats,
    }
    (RESULTS / "adaboost.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote adaboost.json")


if __name__ == "__main__":
    main()
