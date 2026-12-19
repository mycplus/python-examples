"""SUP02 measurements: baselines, one outlier, R-squared scale and adjusted R-squared."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import regression_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"


def rounded(metrics: dict) -> dict:
    return {
        "mae": round(metrics["mae"], 4),
        "mse": round(metrics["mse"], 4),
        "rmse": round(metrics["rmse"], 4),
        "r2": round(metrics["r2"], 4),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    delivery = lab.delivery_data()
    y_test = delivery["y_test"]
    pred = delivery["pred"]
    idx = delivery["outlier_index"]
    print(
        "delivery rows", len(delivery["y"]), "train", len(delivery["train"]), "test", len(delivery["test"]),
        "ols coef", round(float(delivery["coef"][0]), 4), round(float(delivery["coef"][1]), 4),
    )
    print(
        "train mean/median", round(delivery["train_mean"], 4), round(delivery["train_median"], 4),
        "test mean/median/sd", round(delivery["test_mean"], 4), round(delivery["test_median"], 4), round(delivery["test_sd"], 4),
    )
    print("outlier index", idx, "target", round(float(y_test[idx]), 4), "pred", round(float(pred[idx]), 4))

    clean = rounded(lab.metrics(y_test, pred))
    print("clean OLS", clean)

    baselines = []
    for label, constant in (
        ("training mean", delivery["train_mean"]),
        ("training median", delivery["train_median"]),
        ("test mean", delivery["test_mean"]),
        ("test median", delivery["test_median"]),
    ):
        m = rounded(lab.metrics(y_test, np.full(len(y_test), constant)))
        row = {"label": label, "constant": round(constant, 4), **m}
        baselines.append(row)
        print("baseline", row)

    outlier_rows = []
    outlier_constants = []
    for added in (0, 20, 40, 60):
        corrupted = y_test.copy()
        corrupted[idx] += added
        m = rounded(lab.metrics(corrupted, pred))
        row = {"added": added, "target": round(float(corrupted[idx]), 4), **m}
        outlier_rows.append(row)
        print("outlier", row)
        if added == 40:
            for label, constant in (("test mean", float(corrupted.mean())), ("test median", float(np.median(corrupted)))):
                bm = rounded(lab.metrics(corrupted, np.full(len(corrupted), constant)))
                c_row = {"label": label, "constant": round(constant, 4), **bm}
                outlier_constants.append(c_row)
                print("outlier constant", c_row)

    delta_mae = outlier_rows[2]["mae"] - outlier_rows[0]["mae"]
    delta_rmse = outlier_rows[2]["rmse"] - outlier_rows[0]["rmse"]
    delta_r2 = outlier_rows[0]["r2"] - outlier_rows[2]["r2"]
    print("deltas at +40: mae", round(delta_mae, 4), "rmse", round(delta_rmse, 4), "r2", round(delta_r2, 4), "ratio", round(delta_rmse / delta_mae, 2))

    scale_rows = []
    for row in lab.r2_scale_data():
        item = {"name": row["name"], "target_sd": round(row["target_sd"], 4), **rounded(row)}
        scale_rows.append(item)
        print("scale", item)

    adjusted = lab.adjusted_data()
    print("adjusted design n", adjusted["n"], "train", adjusted["train_rows"], "test", adjusted["test_rows"])
    adjusted_rows = []
    for row in adjusted["rows"]:
        item = {
            "noise_features": row["noise_features"],
            "parameters": row["parameters"],
            "r2_train": round(row["r2_train"], 4),
            "adjusted_r2_train": round(row["adjusted_r2_train"], 4),
            "rmse_test": round(row["rmse_test"], 4),
            "r2_test": round(row["r2_test"], 4),
        }
        adjusted_rows.append(item)
        print("adjusted", item)

    payload = {
        "delivery": {
            "rows": len(delivery["y"]),
            "train_rows": len(delivery["train"]),
            "test_rows": len(delivery["test"]),
            "ols_intercept": round(float(delivery["coef"][0]), 4),
            "ols_slope": round(float(delivery["coef"][1]), 4),
            "train_mean": round(delivery["train_mean"], 4),
            "train_median": round(delivery["train_median"], 4),
            "test_mean": round(delivery["test_mean"], 4),
            "test_median": round(delivery["test_median"], 4),
            "test_sd": round(delivery["test_sd"], 4),
            "outlier_index": idx,
            "outlier_target": round(float(y_test[idx]), 4),
            "outlier_prediction": round(float(pred[idx]), 4),
            "clean": clean,
            "baselines": baselines,
            "outlier_rows": outlier_rows,
            "outlier_constants": outlier_constants,
            "delta_mae": round(delta_mae, 4),
            "delta_rmse": round(delta_rmse, 4),
            "delta_r2": round(delta_r2, 4),
            "rmse_over_mae_delta": round(delta_rmse / delta_mae, 2),
            "points": [
                {"pred": round(float(p), 4), "target": round(float(t), 4), "outlier": index == idx}
                for index, (p, t) in enumerate(zip(pred, y_test))
            ],
        },
        "r2_scale": {"rows": scale_rows},
        "adjusted": {
            "n": adjusted["n"],
            "train_rows": adjusted["train_rows"],
            "test_rows": adjusted["test_rows"],
            "seed": adjusted["seed"],
            "rows": adjusted_rows,
        },
    }
    (RESULTS / "regression_metrics.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote regression_metrics.json")


if __name__ == "__main__":
    main()
