"""The tiny residual-fitting check: init, first residuals and the additive reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

import boosting

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    model = GradientBoostingRegressor(
        n_estimators=3, learning_rate=0.5, max_depth=1, random_state=0
    ).fit(boosting.TINY_X, boosting.TINY_Y)
    initial = float(model.init_.constant_[0][0])
    residuals = boosting.TINY_Y - initial
    trees = [tree[0].predict(boosting.TINY_X) for tree in model.estimators_]
    staged = list(model.staged_predict(boosting.TINY_X))
    first_manual = initial + 0.5 * trees[0]
    final_manual = initial + 0.5 * sum(trees)

    print("init", initial, "mean", float(boosting.TINY_Y.mean()))
    print("residuals after init", np.round(residuals, 4))
    print("first tree predictions", np.round(trees[0], 4))
    print("staged after 1", np.round(staged[0], 4))
    print("manual after 1", np.round(first_manual, 4))
    print("first difference", float(np.max(np.abs(staged[0] - first_manual))))
    print("staged final", np.round(staged[-1], 4))
    print("manual final", np.round(final_manual, 4))
    print(f"final difference {float(np.max(np.abs(staged[-1] - final_manual))):.3e}")

    payload = {
        "init": initial,
        "mean": float(boosting.TINY_Y.mean()),
        "residuals": residuals.tolist(),
        "first_tree": trees[0].tolist(),
        "staged_first": staged[0].tolist(),
        "manual_first": first_manual.tolist(),
        "first_difference": float(np.max(np.abs(staged[0] - first_manual))),
        "staged_final": staged[-1].tolist(),
        "manual_final": final_manual.tolist(),
        "final_difference": float(np.max(np.abs(staged[-1] - final_manual))),
        "predict_difference": float(np.max(np.abs(model.predict(boosting.TINY_X) - final_manual))),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
