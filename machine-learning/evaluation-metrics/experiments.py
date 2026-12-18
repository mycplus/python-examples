"""F06 measurements: classification, thresholds, cost, probability and regression metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

import metrics_lab

RESULTS = Path(__file__).resolve().parent / "results"
SWEEP = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def classification_metrics(y_true, prob) -> dict:
    pred = (prob >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, prob)), 4),
        "log_loss": round(float(log_loss(y_true, prob, labels=[0, 1])), 4),
        "brier": round(float(brier_score_loss(y_true, prob)), 4),
    }


def confusion(y_true, pred):
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    return tp, fp, fn, tn


def threshold_row(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    tp, fp, fn, _tn = confusion(y_true, pred)
    cost = (metrics_lab.FINANCE_FN_COST * fn + metrics_lab.FINANCE_FP_COST * fp) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "cost": round(float(cost), 4),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    x_train, x_test, y_train, y_test = metrics_lab.classification_data()
    print("classification rows", x_train.shape[0], x_test.shape[0], "positives", int(y_test.sum()))
    fitted = {name: model.fit(x_train, y_train) for name, model in metrics_lab.classifier_models().items()}
    classification = {}
    for name, model in fitted.items():
        prob = model.predict_proba(x_test)[:, 1]
        classification[name] = classification_metrics(y_test, prob)
        print("model", name, classification[name])

    prob = fitted["logistic"].predict_proba(x_test)[:, 1]
    sweep = [threshold_row(y_test, prob, threshold) for threshold in SWEEP]
    for row in sweep:
        print("sweep", row)

    grid = [threshold_row(y_test, prob, round(float(threshold), 2)) for threshold in np.arange(0.01, 0.991, 0.01)]
    best_f1 = max(grid, key=lambda row: (row["f1"], row["threshold"]))
    best_cost = min(grid, key=lambda row: (row["cost"], -row["threshold"]))
    at_half = next(row for row in grid if row["threshold"] == 0.5)
    print("best f1", best_f1)
    print("best cost", best_cost)
    print("cost at 0.5", at_half["cost"])

    regression = {}
    for name, loader, models in (
        ("outliers", metrics_lab.regression_outlier_data, metrics_lab.outlier_models),
        ("diabetes", metrics_lab.diabetes_data, metrics_lab.diabetes_models),
    ):
        xr_train, xr_test, yr_train, yr_test = loader()
        rows = []
        for model_name, model in models().items():
            model.fit(xr_train, yr_train)
            predicted = model.predict(xr_test)
            row = {
                "name": model_name,
                "mae": round(float(mean_absolute_error(yr_test, predicted)), 4),
                "rmse": round(float(root_mean_squared_error(yr_test, predicted)), 4),
                "r2": round(float(r2_score(yr_test, predicted)), 4),
            }
            rows.append(row)
            print(name, row)
        regression[name] = {
            "train_rows": int(xr_train.shape[0]),
            "test_rows": int(xr_test.shape[0]),
            "models": rows,
        }

    print("outliers rounded", [(row["name"], f"{row['mae']:.4f}", f"{row['rmse']:.4f}", f"{row['r2']:.4f}") for row in regression["outliers"]["models"]])
    print("diabetes rounded", [(row["name"], f"{row['mae']:.2f}", f"{row['rmse']:.2f}", f"{row['r2']:.2f}") for row in regression["diabetes"]["models"]])

    payload = {
        "classification": {
            "train_rows": int(x_train.shape[0]),
            "test_rows": int(x_test.shape[0]),
            "test_positives": int(y_test.sum()),
            "prevalence": round(float(y_test.mean()), 4),
            "models": classification,
        },
        "thresholds": {
            "fn_cost": metrics_lab.FINANCE_FN_COST,
            "fp_cost": metrics_lab.FINANCE_FP_COST,
            "sweep": sweep,
            "best_f1": best_f1,
            "best_cost": best_cost,
            "cost_at_half": at_half["cost"],
        },
        "regression": regression,
    }
    (RESULTS / "evaluation.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote evaluation.json")


if __name__ == "__main__":
    main()
