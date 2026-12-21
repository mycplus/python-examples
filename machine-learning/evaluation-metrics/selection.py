"""F06 repeated-split measurements: does the choice of metric change the model or threshold you ship?

Every choice here is made on validation rows and scored on test rows, over 50 seeded 60/20/20 splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import HuberRegressor, LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

import metrics_lab

RESULTS = Path(__file__).resolve().parent / "results"
SPLITS = 50
GRID = np.round(np.arange(0.01, 0.991, 0.01), 2)
RATIOS = (1, 2, 5, 10, 20, 50)

# Each scorer takes labels and positive-class probabilities; higher is better.
SCORERS = {
    "accuracy": lambda y, p: accuracy_score(y, p >= 0.5),
    "balanced accuracy": lambda y, p: balanced_accuracy_score(y, p >= 0.5),
    "F1": lambda y, p: f1_score(y, p >= 0.5, zero_division=0),
    "ROC-AUC": roc_auc_score,
    "PR-AUC": average_precision_score,
    "log loss": lambda y, p: -log_loss(y, p, labels=[0, 1]),
    "Brier": lambda y, p: -brier_score_loss(y, p),
}


def candidate_models(seed: int) -> dict:
    return {
        "logistic": LogisticRegression(max_iter=1000),
        "logistic balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "naive Bayes": GaussianNB(),
        "forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
    }


def three_way(seed: int):
    """Stratified 60/20/20 split of the same 4,000 rows used by experiments.py."""
    x_a, x_b, y_a, y_b = metrics_lab.classification_data()
    x, y = np.vstack([x_a, x_b]), np.concatenate([y_a, y_b])
    x_train, x_rest, y_train, y_rest = train_test_split(x, y, test_size=0.4, random_state=seed, stratify=y)
    x_val, x_test, y_val, y_test = train_test_split(x_rest, y_rest, test_size=0.5, random_state=seed, stratify=y_rest)
    return x_train, x_val, x_test, y_train, y_val, y_test


def cost_per_row(y, prob, threshold: float, ratio: float) -> float:
    pred = prob >= threshold
    false_negatives = int((~pred & (y == 1)).sum())
    false_positives = int((pred & (y == 0)).sum())
    return (ratio * false_negatives + false_positives) / len(y)


def cheapest_threshold(y, prob, ratio: float) -> float:
    costs = [cost_per_row(y, prob, t, ratio) for t in GRID]
    return float(GRID[int(np.argmin(costs))])


def summary(values) -> dict:
    return {"mean": round(float(np.mean(values)), 4), "sd": round(float(np.std(values)), 4)}


def classification_study() -> tuple[dict, dict, dict]:
    winners = {name: {} for name in SCORERS}
    test_scores = {name: {} for name in SCORERS}
    thresholds = {"f1": [], "cost10": []}
    f1_test = {"default": [], "validation": []}
    costs = {ratio: {"default": [], "formula": [], "validation": [], "test best": [], "never": []} for ratio in RATIOS}
    distinct = []
    forest_zero = []
    forest_floor = []
    baselines = {"zero_log_loss": [], "prior_log_loss": [], "zero_brier": [], "prior_brier": []}
    for seed in range(SPLITS):
        x_train, x_val, x_test, y_train, y_val, y_test = three_way(seed)
        probs = {}
        for name, model in candidate_models(seed).items():
            model.fit(x_train, y_train)
            probs[name] = (model.predict_proba(x_val)[:, 1], model.predict_proba(x_test)[:, 1])
        chosen = set()
        for metric, scorer in SCORERS.items():
            best = max(probs, key=lambda name: scorer(y_val, probs[name][0]))
            chosen.add(best)
            winners[metric][best] = winners[metric].get(best, 0) + 1
            for name, (_, prob_test) in probs.items():
                test_scores[metric].setdefault(name, []).append(abs(float(scorer(y_test, prob_test))))
        distinct.append(len(chosen))
        forest_test = probs["forest"][1]
        forest_zero.append(int(((forest_test == 0) & (y_test == 1)).sum()))
        forest_floor.append(log_loss(y_test, np.clip(forest_test, 0.005, 0.995), labels=[0, 1]))

        prob_val, prob_test = probs["logistic"]
        f1_values = [f1_score(y_val, prob_val >= t, zero_division=0) for t in GRID]
        f1_threshold = float(GRID[int(np.argmax(f1_values))])
        thresholds["f1"].append(f1_threshold)
        f1_test["default"].append(f1_score(y_test, prob_test >= 0.5, zero_division=0))
        f1_test["validation"].append(f1_score(y_test, prob_test >= f1_threshold, zero_division=0))
        for ratio in RATIOS:
            picked = cheapest_threshold(y_val, prob_val, ratio)
            if ratio == 10:
                thresholds["cost10"].append(picked)
            costs[ratio]["default"].append(cost_per_row(y_test, prob_test, 0.5, ratio))
            costs[ratio]["formula"].append(cost_per_row(y_test, prob_test, 1 / (1 + ratio), ratio))
            costs[ratio]["validation"].append(cost_per_row(y_test, prob_test, picked, ratio))
            costs[ratio]["test best"].append(min(cost_per_row(y_test, prob_test, t, ratio) for t in GRID))
            costs[ratio]["never"].append(ratio * float(y_test.mean()))

        prior = np.full(len(y_test), y_train.mean())
        zero = np.zeros(len(y_test))
        baselines["zero_log_loss"].append(log_loss(y_test, zero, labels=[0, 1]))
        baselines["prior_log_loss"].append(log_loss(y_test, prior, labels=[0, 1]))
        baselines["zero_brier"].append(brier_score_loss(y_test, zero))
        baselines["prior_brier"].append(brier_score_loss(y_test, prior))

    model_choice = {
        "winners": {metric: dict(sorted(row.items(), key=lambda item: -item[1])) for metric, row in winners.items()},
        "test_means": {metric: {name: round(float(np.mean(v)), 4) for name, v in row.items()} for metric, row in test_scores.items()},
        "distinct_winners": {str(k): distinct.count(k) for k in sorted(set(distinct))},
        "forest_zero_positives": {
            "mean": round(float(np.mean(forest_zero)), 2),
            "max": max(forest_zero),
            "splits_with_any": sum(count > 0 for count in forest_zero),
            "test_positives": int(y_test.sum()),
        },
        "forest_log_loss_floor_0.005": round(float(np.mean(forest_floor)), 4),
    }
    ten = costs[10]
    threshold_choice = {
        "f1_threshold": {**summary(thresholds["f1"]), "min": min(thresholds["f1"]), "max": max(thresholds["f1"])},
        "cost10_threshold": {**summary(thresholds["cost10"]), "min": min(thresholds["cost10"]), "max": max(thresholds["cost10"])},
        "f1_default": summary(f1_test["default"]),
        "f1_validation": summary(f1_test["validation"]),
        "f1_validation_better": int(sum(a > b for a, b in zip(f1_test["validation"], f1_test["default"]))),
        "cost_by_ratio": {str(ratio): {rule: round(float(np.mean(v)), 4) for rule, v in row.items()} for ratio, row in costs.items()},
        "formula_threshold": {str(ratio): round(1 / (1 + ratio), 4) for ratio in RATIOS},
        "validation_beats_default_10": int(sum(a < b for a, b in zip(ten["validation"], ten["default"]))),
        "formula_beats_default_10": int(sum(a < b for a, b in zip(ten["formula"], ten["default"]))),
        "formula_beats_validation_10": int(sum(a < b for a, b in zip(ten["formula"], ten["validation"]))),
        "formula_ties_validation_10": int(sum(a == b for a, b in zip(ten["formula"], ten["validation"]))),
    }
    return model_choice, threshold_choice, {name: summary(v) for name, v in baselines.items()}


def regression_study() -> dict:
    """Redraw the outlier dataset 100 times and count which model each metric prefers."""
    counts = {"huber_mae": 0, "ols_rmse": 0, "disagree": 0, "huber_both": 0, "ols_both": 0}
    clean = {"OLS": [], "Huber": []}
    shifted_test = []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 10, 600)
        y = 3 * x + rng.normal(0, 1.5, 600)
        outliers = rng.choice(600, size=30, replace=False)
        shifted = np.zeros(600, dtype=bool)
        shifted[outliers] = True
        y[outliers] += rng.normal(25, 8, 30)
        x_train, x_test, y_train, y_test, _, s_test = train_test_split(
            x.reshape(-1, 1), y, shifted, test_size=0.30, random_state=seed
        )
        shifted_test.append(int(s_test.sum()))
        score = {}
        for name, model in (("OLS", LinearRegression()), ("Huber", HuberRegressor(max_iter=1000))):
            predicted = model.fit(x_train, y_train).predict(x_test)
            score[name] = (mean_absolute_error(y_test, predicted), root_mean_squared_error(y_test, predicted))
            clean[name].append(mean_absolute_error(y_test[~s_test], predicted[~s_test]))
        huber_mae = score["Huber"][0] < score["OLS"][0]
        ols_rmse = score["OLS"][1] < score["Huber"][1]
        counts["huber_mae"] += huber_mae
        counts["ols_rmse"] += ols_rmse
        counts["disagree"] += huber_mae and ols_rmse
        counts["huber_both"] += huber_mae and not ols_rmse
        counts["ols_both"] += (not huber_mae) and ols_rmse
    return {**{key: int(value) for key, value in counts.items()}, "shifted_test_seed0": shifted_test[0],
            "clean_mae": {k: summary(v) for k, v in clean.items()}}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    model_choice, threshold_choice, baselines = classification_study()
    regression = regression_study()
    for metric, row in model_choice["winners"].items():
        print("winner by", metric, row, "test means", model_choice["test_means"][metric])
    print("distinct winners per split", model_choice["distinct_winners"])
    print("forest zero-probability positives", model_choice["forest_zero_positives"])
    print("forest log loss with a 0.005 floor", model_choice["forest_log_loss_floor_0.005"])
    print("probability baselines", baselines)
    for key, value in threshold_choice.items():
        print(key, value)
    print("regression redraws", regression)
    payload = {
        "splits": SPLITS,
        "model_choice": model_choice,
        "threshold_choice": threshold_choice,
        "baselines": baselines,
        "regression_redraws": regression,
    }
    (RESULTS / "selection.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote selection.json")


if __name__ == "__main__":
    main()
