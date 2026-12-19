"""Verify that XGBoost's prediction is the base score plus the sum of its leaves."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from xgboost import XGBRegressor

import data

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    model = XGBRegressor(
        n_estimators=3, learning_rate=0.5, max_depth=1, random_state=0, n_jobs=1
    ).fit(data.TINY_X, data.TINY_Y)
    booster = model.get_booster()
    matrix = xgb.DMatrix(data.TINY_X)
    margin = booster.predict(matrix, output_margin=True)
    contributions = booster.predict(matrix, pred_contribs=True)
    leaves = booster.predict(matrix, pred_leaf=True).astype(int)

    config = json.loads(booster.save_config())
    base_score = float(config["learner"]["learner_model_param"]["base_score"].strip("[]"))

    frame = booster.trees_to_dataframe()
    leaf_rows = frame[frame["Feature"] == "Leaf"]
    leaf_value = {(int(row["Tree"]), int(row["Node"])): float(row["Gain"]) for _, row in leaf_rows.iterrows()}

    manual = np.array(
        [base_score + sum(leaf_value[(tree_index, int(leaves[row, tree_index]))] for tree_index in range(leaves.shape[1]))
         for row in range(leaves.shape[0])]
    )
    print("base score", base_score)
    print("first sample leaves", leaves[0].tolist())
    print("first sample leaf values", [round(leaf_value[(tree, int(leaves[0, tree]))], 6) for tree in range(3)])
    print("first sample manual", round(float(manual[0]), 6), "margin", round(float(margin[0]), 6))
    print("first leaf sum", round(float(sum(leaf_value[(tree, int(leaves[0, tree]))] for tree in range(3))), 6))
    print(f"manual against margin {float(np.max(np.abs(manual - margin))):.3e}")
    print(f"contributions against margin {float(np.max(np.abs(contributions.sum(axis=1) - margin))):.3e}")
    print(f"predict against margin {float(np.max(np.abs(model.predict(data.TINY_X) - margin))):.3e}")
    first_split = frame[(frame["Tree"] == 0) & (frame["Feature"] != "Leaf")].iloc[0]
    print("first tree split", "x <", float(first_split["Split"]), "gain", round(float(first_split["Gain"]), 6),
          "left cover", int(frame[(frame["Tree"] == 0) & (frame["Node"] == 1)]["Cover"].iloc[0]))
    print("contribution bias column", round(float(contributions[0, -1]), 6),
          "mean margin", round(float(margin.mean()), 6))

    # First-round split gains by hand: g = base - y, h = 1, gain = GL^2/(HL+lam) + GR^2/(HR+lam) - G^2/(H+lam).
    gradient = base_score - data.TINY_Y
    gains = {}
    for lam in (1.0, 0.0):
        row = []
        for cut in range(1, len(gradient)):
            left, right = gradient[:cut], gradient[cut:]
            gain = left.sum() ** 2 / (cut + lam) + right.sum() ** 2 / (len(gradient) - cut + lam)
            gain -= gradient.sum() ** 2 / (len(gradient) + lam)
            row.append(round(float(gain), 4))
        gains[lam] = row
        best = int(np.argmax(row)) + 1
        print(f"lambda {lam:g} gains by left size", row, "best left size", best)
    no_lambda = XGBRegressor(
        n_estimators=1, learning_rate=0.5, max_depth=1, reg_lambda=0.0, random_state=0, n_jobs=1
    ).fit(data.TINY_X, data.TINY_Y)
    no_lambda_frame = no_lambda.get_booster().trees_to_dataframe()
    no_lambda_split = float(no_lambda_frame[no_lambda_frame["Feature"] != "Leaf"]["Split"].iloc[0])
    no_lambda_leaves = [round(float(v), 6) for v in no_lambda_frame[no_lambda_frame["Feature"] == "Leaf"]["Gain"]]
    print("reg_lambda 0 first split x <", no_lambda_split, "leaves", no_lambda_leaves)

    payload = {
        "base_score": base_score,
        "first_leaves": leaves[0].tolist(),
        "first_leaf_values": [leaf_value[(tree, int(leaves[0, tree]))] for tree in range(3)],
        "margin": margin.tolist(),
        "manual": manual.tolist(),
        "manual_difference": float(np.max(np.abs(manual - margin))),
        "contribution_difference": float(np.max(np.abs(contributions.sum(axis=1) - margin))),
        "predict_difference": float(np.max(np.abs(model.predict(data.TINY_X) - margin))),
        "first_split": float(first_split["Split"]),
        "first_split_gain": float(first_split["Gain"]),
        "contribution_bias": float(contributions[0, -1]),
        "mean_margin": float(margin.mean()),
        "gains_lambda_1": gains[1.0],
        "gains_lambda_0": gains[0.0],
        "no_lambda_split": no_lambda_split,
        "no_lambda_leaves": no_lambda_leaves,
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
