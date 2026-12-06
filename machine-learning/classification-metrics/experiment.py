"""Measure six metrics, three datasets and the thresholds between them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import metrics

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 0
RARE_ROWS = 20000
RARE_PREVALENCE = 0.02


def classifier_split():
    bunch = load_breast_cancer()
    train_x, test_x, train_y, test_y = train_test_split(
        bunch.data, bunch.target, test_size=0.25, random_state=SEED, stratify=bunch.target
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(train_x, train_y)
    # Refit once on scikit-learn's labels, then read the malignant probability as 1 - p(benign).
    return bunch, model, test_x, 1 - test_y


def rare_event_data():
    """A synthetic rare event: 2 percent positives, two overlapping features."""
    rng = np.random.default_rng(7)
    positive = rng.random(RARE_ROWS) < RARE_PREVALENCE
    features = rng.normal(0.0, 1.0, size=(RARE_ROWS, 2))
    features[positive] += np.array([2.0, 1.4])
    return features, positive.astype(int)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {}

    _bunch, model, test_x, test_y = classifier_split()
    scores = 1 - model.predict_proba(test_x)[:, 1]  # probability of malignant
    counts = metrics.confusion_counts(test_y, scores, 0.5)
    derived = metrics.rates(counts)
    fpr, tpr = metrics.roc_points(test_y, scores)
    roc_area = metrics.auc(fpr, tpr)
    ap = metrics.average_precision(test_y, scores)

    print("Breast cancer, 143 held-out rows, logistic regression")
    print(f"counts            tp {counts['tp']}  fp {counts['fp']}  fn {counts['fn']}  tn {counts['tn']}")
    for name, value in derived.items():
        print(f"{name:<17} {value:.4f}")
    print(f"{'roc auc':<17} {roc_area:.4f}")
    print(f"{'average precision':<17} {ap:.4f}")

    predicted = (scores >= 0.5).astype(int)
    checks = {
        "accuracy": accuracy_score(test_y, predicted),
        "precision": precision_score(test_y, predicted, zero_division=0),
        "recall": recall_score(test_y, predicted, zero_division=0),
        "f1": f1_score(test_y, predicted, zero_division=0),
        "mcc": matthews_corrcoef(test_y, predicted),
        "roc_auc": roc_auc_score(test_y, scores),
        "average_precision": average_precision_score(test_y, scores),
    }
    print("\nscikit-learn check")
    for name, value in checks.items():
        ours = derived.get(name, roc_area if name == "roc_auc" else ap)
        print(f"{name:<17} ours {ours:.12f}  sklearn {value:.12f}  gap {abs(ours - value):.2e}")
    print("confusion matrix")
    print(confusion_matrix(test_y, predicted))

    payload["breast_cancer"] = {
        "counts": counts,
        "metrics": derived,
        "roc_auc": roc_area,
        "average_precision": ap,
        "rows": len(test_y),
    }

    thresholds = np.round(np.arange(0.05, 1.0, 0.05), 2)
    sweep = []
    for threshold in thresholds:
        table = metrics.rates(metrics.confusion_counts(test_y, scores, float(threshold)))
        sweep.append({"threshold": float(threshold), **table})
    best_f1 = max(sweep, key=lambda row: row["f1"])
    cost_weights = (1.0, 5.0)  # false positive, false negative
    for row, threshold in zip(sweep, thresholds):
        table = metrics.confusion_counts(test_y, scores, float(threshold))
        row["cost"] = cost_weights[0] * table["fp"] + cost_weights[1] * table["fn"]
    cheapest = min(sweep, key=lambda row: row["cost"])

    print("\nthreshold sweep (selected rows)")
    selected = (0.05, 0.25, 0.45, 0.60, 0.75, 0.85)
    for row in sweep:
        if round(row["threshold"], 2) not in selected:
            continue
        print(
            f"  {row['threshold']:.2f}  precision {row['precision']:.4f}  "
            f"recall {row['recall']:.4f}  f1 {row['f1']:.4f}  cost {row['cost']:.0f}"
        )
    print(f"best f1           threshold {best_f1['threshold']:.2f}, f1 {best_f1['f1']:.4f}, "
          f"precision {best_f1['precision']:.4f}, recall {best_f1['recall']:.4f}")
    print(f"cheapest          threshold {cheapest['threshold']:.2f}, cost {cheapest['cost']:.0f}, "
          f"precision {cheapest['precision']:.4f}, recall {cheapest['recall']:.4f}")
    payload["thresholds"] = sweep
    payload["best_f1"] = best_f1
    payload["cheapest"] = cheapest

    rng = np.random.default_rng(11)
    boot = []
    for _ in range(2000):
        index = rng.integers(0, len(test_y), len(test_y))
        if len(np.unique(test_y[index])) < 2:
            continue
        boot.append(roc_auc_score(test_y[index], scores[index]))
    lower, upper = np.percentile(boot, [2.5, 97.5])
    print(f"\nbootstrap auc     95 percent interval {lower:.4f} to {upper:.4f} over {len(boot)} resamples")
    perfect = int(sum(value >= 1.0 - 1e-12 for value in boot))
    print(f"perfect rankings  {perfect} of {len(boot)} resamples have auc 1.0000")
    payload["auc_interval"] = {"lower": float(lower), "upper": float(upper), "resamples": len(boot)}

    rare_x, rare_y = rare_event_data()
    train_x, test_x_r, train_y, test_y_r = train_test_split(
        rare_x, rare_y, test_size=0.3, random_state=SEED, stratify=rare_y
    )
    rare_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    rare_model.fit(train_x, train_y)
    rare_scores = rare_model.predict_proba(test_x_r)[:, 1]
    rare_counts = metrics.confusion_counts(test_y_r, rare_scores, 0.5)
    rare_rates = metrics.rates(rare_counts)
    rare_auc = roc_auc_score(test_y_r, rare_scores)
    rare_ap = average_precision_score(test_y_r, rare_scores)
    prevalence = float(test_y_r.mean())
    majority = max(prevalence, 1 - prevalence)

    print("\nRare event, synthetic, 2 percent positives")
    print(f"test rows         {len(test_y_r)}, positives {int(test_y_r.sum())}, prevalence {prevalence:.4f}")
    print(f"accuracy          {rare_rates['accuracy']:.4f}")
    print(f"majority baseline {majority:.4f}")
    print(f"roc auc           {rare_auc:.4f}")
    print(f"average precision {rare_ap:.4f}")
    print(f"random ap         {prevalence:.4f}")
    rare_precision, rare_recall = metrics.pr_points(test_y_r, rare_scores)
    for target in (0.7, 0.8):
        first = int(np.argmax(rare_recall >= target))
        print(f"precision at recall {target:.1f}: {rare_precision[first]:.4f} "
              f"(first threshold reaching recall {rare_recall[first]:.4f})")
    payload["rare"] = {
        "rows": len(test_y_r),
        "positives": int(test_y_r.sum()),
        "prevalence": prevalence,
        "accuracy": rare_rates["accuracy"],
        "majority_baseline": majority,
        "roc_auc": float(rare_auc),
        "average_precision": float(rare_ap),
        "counts": rare_counts,
        "scores": [float(value) for value in rare_scores],
        "truth": [int(value) for value in test_y_r],
    }

    iris = load_iris()
    train_x, test_x_i, train_y, test_y_i = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=SEED, stratify=iris.target
    )
    iris_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    iris_model.fit(train_x, train_y)
    iris_pred = iris_model.predict(test_x_i)
    labels = np.unique(iris.target)
    macro = metrics.macro_scores(test_y_i, iris_pred, labels)
    micro = metrics.micro_scores(test_y_i, iris_pred, labels)
    weighted = metrics.weighted_scores(test_y_i, iris_pred, labels)
    print("\nIris, three classes, one-vs-rest averaging")
    for name, table in (("macro", macro), ("micro", micro), ("weighted", weighted)):
        print(f"{name:<8} precision {table['precision']:.4f}  recall {table['recall']:.4f}  f1 {table['f1']:.4f}")
    print(f"micro f1 equals accuracy: {micro['f1']:.12f} vs {accuracy_score(test_y_i, iris_pred):.12f}")
    payload["iris"] = {
        "macro": macro,
        "micro": micro,
        "weighted": weighted,
        "accuracy": float(accuracy_score(test_y_i, iris_pred)),
        "confusion": confusion_matrix(test_y_i, iris_pred).tolist(),
        "labels": [str(name) for name in iris.target_names],
    }

    (RESULTS / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\nwrote metrics.json")


if __name__ == "__main__":
    main()
