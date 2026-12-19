"""SUP05 measurements: five unsupervised anomaly scores on an imbalanced test set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

import anomaly_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"
KS = (10, 20, 30, 50, 100)
TYPE_NAMES = ("shifted", "gap", "cluster")


def downsample(values: np.ndarray, size: int = 180) -> list[float]:
    indices = np.linspace(0, len(values) - 1, size).astype(int)
    return [round(float(values[index]), 4) for index in indices]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    X_train_all, y_train, _ = lab.make_data(rng, 5000, 10)
    X_train = X_train_all[y_train == 0]
    X_test, y_test, types = lab.make_data(rng, 3000, 10)
    print("train rows", len(X_train), "test rows", len(X_test), "test anomalies", int(y_test.sum()), "prevalence", round(float(y_test.mean()), 4))

    test_scores, train_scores = lab.detector_scores(X_train, X_test)

    ranking = []
    type_rows = []
    threshold_rows = []
    curves = {}
    for name, scores in test_scores.items():
        entry = {
            "detector": name,
            "roc_auc": round(float(roc_auc_score(y_test, scores)), 4),
            "average_precision": round(float(average_precision_score(y_test, scores)), 4),
        }
        for k in KS:
            precision, recall = lab.precision_recall_at_k(y_test, scores, k)
            entry[f"p{k}"] = round(float(precision), 4)
            entry[f"r{k}"] = round(float(recall), 4)
        ranking.append(entry)
        print("ranking", entry)

        order = np.argsort(-scores)
        top_types = types[order[:30]]
        type_row = {"detector": name, **{kind: int((top_types == kind).sum()) for kind in TYPE_NAMES}}
        type_row["total"] = sum(type_row[kind] for kind in TYPE_NAMES)
        type_rows.append(type_row)
        print("types top30", type_row)

        threshold = float(np.quantile(train_scores[name], 0.99))
        row = {
            "detector": name,
            "threshold": round(threshold, 4),
            "train_alert_rate": 0.01,
            **lab.confusion(y_test, scores > threshold),
        }
        threshold_rows.append(row)
        print("threshold", row)

        fpr, tpr, _ = roc_curve(y_test, scores)
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, scores)
        curves[name] = {
            "fpr": downsample(fpr),
            "tpr": downsample(tpr),
            "precision": downsample(precision_curve),
            "recall": downsample(recall_curve),
        }

    iso_threshold = float(np.quantile(train_scores["Isolation forest"], 0.99))
    normal_idx = np.where(y_test == 0)[0]
    anomaly_idx = np.where(y_test == 1)[0]
    prevalence_rows = []
    for n_negative in (3000, 570, 270, 120):
        chosen = np.random.default_rng(1).choice(normal_idx, size=n_negative, replace=False)
        idx = np.concatenate([chosen, anomaly_idx])
        y_sub = y_test[idx]
        scores_sub = test_scores["Isolation forest"][idx]
        confusion = lab.confusion(y_sub, scores_sub > iso_threshold)
        row = {
            "prevalence": round(float(y_sub.mean()), 4),
            "negatives": n_negative,
            "anomalies": int(y_sub.sum()),
            "roc_auc": round(float(roc_auc_score(y_sub, scores_sub)), 4),
            "average_precision": round(float(average_precision_score(y_sub, scores_sub)), 4),
            "precision": confusion["precision"],
            "recall": confusion["recall"],
            "fpr": confusion["fpr"],
            "accuracy": confusion["accuracy"],
        }
        prevalence_rows.append(row)
        print("prevalence", row)

    type_codes = {"normal": 0, "shifted": 1, "gap": 2, "cluster": 3}
    points = [[round(float(a), 3), round(float(b), 3), type_codes[t]] for (a, b), t in zip(X_test, types)]
    payload = {
        "data": {
            "train_rows": len(X_train),
            "train_normal_rows": 5000,
            "test_rows": len(X_test),
            "test_normal_rows": 3000,
            "test_anomalies": int(y_test.sum()),
            "prevalence": round(float(y_test.mean()), 4),
            "types": list(TYPE_NAMES),
            "rows_per_type": 10,
            "train_per_cluster": 2500,
            "normal_centres": [[-2, 0], [2, 0]],
            "normal_sd": 0.8,
            "shifted_centre_sd": [[0, 6], 0.7],
            "gap_centre_sd": [[0, 0], 0.18],
            "cluster_centre_sd": [[0, -4], 0.2],
        },
        "ranking": ranking,
        "types": type_rows,
        "threshold": {"percentile": 0.99, "rows": threshold_rows},
        "prevalence": {"detector": "Isolation forest", "threshold": round(iso_threshold, 4), "rows": prevalence_rows},
        "curves": curves,
        "points": points,
    }
    (RESULTS / "anomaly.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote anomaly.json")


if __name__ == "__main__":
    main()
