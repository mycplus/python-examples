"""The tiny AdaBoost weights and votes, checked against scikit-learn."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

import adaboost

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    scratch = adaboost.train_adaboost(adaboost.TINY_X, adaboost.TINY_Y, n_estimators=3)
    library = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=3, random_state=0
    ).fit(adaboost.TINY_X, adaboost.TINY_Y)
    print("errors", np.round(scratch["errors"], 6))
    print("library errors", np.round(library.estimator_errors_, 6))
    print("alphas", np.round(scratch["alphas"], 6))
    print("library alphas", np.round(library.estimator_weights_, 6))
    print("weights after round 1", np.round(scratch["first_weights"], 6))
    print("votes", adaboost.vote(scratch, adaboost.TINY_X), "library", library.predict(adaboost.TINY_X))

    x_train, x_test, y_train, _y_test = adaboost.load_split()
    model = adaboost.train_adaboost(x_train, y_train, n_estimators=200)
    sklearn_model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=200, random_state=0
    ).fit(x_train, y_train)
    print("breast errors difference", f"{float(np.max(np.abs(np.array(model['errors']) - sklearn_model.estimator_errors_))):.3e}")
    print("breast alphas difference", f"{float(np.max(np.abs(np.array(model['alphas']) - sklearn_model.estimator_weights_))):.3e}")
    print("breast votes agreement", float(np.mean(adaboost.vote(model, x_test) == sklearn_model.predict(x_test))))

    payload = {
        "tiny": {
            "errors": scratch["errors"],
            "alphas": scratch["alphas"],
            "weights_after_round_1": scratch["first_weights"].tolist(),
            "votes": adaboost.vote(scratch, adaboost.TINY_X).tolist(),
            "library_votes": library.predict(adaboost.TINY_X).tolist(),
            "error_difference": float(np.max(np.abs(np.array(scratch["errors"]) - library.estimator_errors_))),
            "alpha_difference": float(np.max(np.abs(np.array(scratch["alphas"]) - library.estimator_weights_))),
        },
        "breast": {
            "error_difference": float(np.max(np.abs(np.array(model["errors"]) - sklearn_model.estimator_errors_))),
            "alpha_difference": float(np.max(np.abs(np.array(model["alphas"]) - sklearn_model.estimator_weights_))),
            "agreement": float(np.mean(adaboost.vote(model, x_test) == sklearn_model.predict(x_test))),
        },
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
