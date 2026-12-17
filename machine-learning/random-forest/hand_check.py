"""The three-tree vote and the out-of-bag score, checked by hand."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import forest

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    x_train, x_test, y_train, _y_test, _images = forest.load_split()
    model = RandomForestClassifier(n_estimators=3, max_features="sqrt", random_state=0, oob_score=True).fit(x_train, y_train)

    trees = np.stack([tree.predict_proba(x_test[:5]) for tree in model.estimators_])
    mean = trees.mean(axis=0)
    print("tree probabilities for first test sample")
    for index in range(3):
        print(f"  tree {index}:", np.round(trees[index, 0], 4))
    print("mean", np.round(mean[0], 4))
    print("forest", np.round(model.predict_proba(x_test[:5])[0], 4))
    print("probability difference", float(np.max(np.abs(mean - model.predict_proba(x_test[:5])))))
    vote = forest.tree_vote(model, x_test[:5])
    print("majority vote", vote, "forest predict", model.predict(x_test[:5]))

    oob_three_manual = forest.manual_oob(model, x_train, y_train)
    print("three-tree OOB manual", round(oob_three_manual, 6), "sklearn", round(model.oob_score_, 6))

    full = RandomForestClassifier(n_estimators=100, max_features="sqrt", random_state=0, oob_score=True).fit(x_train, y_train)
    oob_manual = forest.manual_oob(full, x_train, y_train)
    print("manual OOB", round(oob_manual, 6), "sklearn OOB", round(full.oob_score_, 6))
    print("OOB difference", abs(oob_manual - full.oob_score_))

    payload = {
        "n_trees": 3,
        "oob_trees": 100,
        "three_tree_oob_manual": oob_three_manual,
        "three_tree_oob_sklearn": float(model.oob_score_),
        "first_sample_tree_probabilities": trees[:, 0].tolist(),
        "first_sample_mean": mean[0].tolist(),
        "first_sample_forest": model.predict_proba(x_test[:5])[0].tolist(),
        "probability_difference": float(np.max(np.abs(mean - model.predict_proba(x_test[:5])))),
        "vote": vote.tolist(),
        "forest_predict": model.predict(x_test[:5]).tolist(),
        "manual_oob": oob_manual,
        "sklearn_oob": float(full.oob_score_),
        "oob_difference": abs(oob_manual - full.oob_score_),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
