"""Hand arithmetic: one confusion matrix and one small regression error vector."""

from __future__ import annotations

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"

TP, FP, FN, TN = 8, 2, 4, 86
ACTUAL = [10.0, 20.0, 30.0, 40.0]
PREDICTED = [12.0, 18.0, 33.0, 37.0]


def main() -> None:
    total = TP + FP + FN + TN
    positives = TP + FN
    negatives = TN + FP
    accuracy = (TP + TN) / total
    precision = TP / (TP + FP)
    recall = TP / positives
    specificity = TN / negatives
    f1 = 2 * precision * recall / (precision + recall)
    balanced = (recall + specificity) / 2
    print("accuracy", round(accuracy, 4))
    print("precision", round(precision, 4), "recall", round(recall, 4), "specificity", round(specificity, 4))
    print("f1", round(f1, 4), "balanced", round(balanced, 4))

    errors = [predicted - actual for predicted, actual in zip(PREDICTED, ACTUAL)]
    mae = sum(abs(error) for error in errors) / len(errors)
    mse = sum(error * error for error in errors) / len(errors)
    rmse = math.sqrt(mse)
    mean_actual = sum(ACTUAL) / len(ACTUAL)
    ss_res = sum(error * error for error in errors)
    ss_tot = sum((actual - mean_actual) ** 2 for actual in ACTUAL)
    r2 = 1 - ss_res / ss_tot
    print("errors", errors)
    print("mae", mae, "mse", mse, "rmse", round(rmse, 4), "r2", round(r2, 4), "ss", ss_res, ss_tot)

    payload = {
        "confusion": {"tp": TP, "fp": FP, "fn": FN, "tn": TN},
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(balanced, 4),
        "errors": errors,
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
