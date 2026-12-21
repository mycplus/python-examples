"""F05 measurements: split variance, model selection, leakage and cross-validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

import protocol

RESULTS = Path(__file__).resolve().parent / "results"
OPTIMISM_COUNTS = (1, 3, 10, 30)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    x, y = protocol.load_cancer()

    x_train, x_val, x_test, y_train, y_val, y_test = protocol.split_three(x, y, 0)
    print("split sizes", x_train.shape[0], x_val.shape[0], x_test.shape[0])

    holdout = []
    for seed in range(protocol.N_SPLITS):
        x_train, x_val, x_test, y_train, y_val, y_test = protocol.split_three(x, y, seed)
        model = protocol.logistic().fit(x_train, y_train)
        train_accuracy = float(accuracy_score(y_train, model.predict(x_train)))
        val_accuracy = float(accuracy_score(y_val, model.predict(x_val)))
        test_accuracy = float(accuracy_score(y_test, model.predict(x_test)))
        cv_mean = float(cross_val_score(protocol.logistic(), x_train, y_train, cv=5, scoring="accuracy").mean())
        majority_label = int(np.bincount(y_train).argmax())
        holdout.append(
            {
                "seed": seed,
                "train": train_accuracy,
                "val": val_accuracy,
                "test": test_accuracy,
                "gap": val_accuracy - test_accuracy,
                "cv": cv_mean,
                "majority_test": float(np.mean(y_test == majority_label)),
            }
        )
    train_scores = np.array([row["train"] for row in holdout])
    val_scores = np.array([row["val"] for row in holdout])
    test_scores = np.array([row["test"] for row in holdout])
    gaps = np.array([row["gap"] for row in holdout])
    holdout_summary = {
        "train_mean": round(float(train_scores.mean()), 4),
        "train_sd": round(float(train_scores.std()), 4),
        "val_mean": round(float(val_scores.mean()), 4),
        "val_sd": round(float(val_scores.std()), 4),
        "val_min": round(float(val_scores.min()), 4),
        "val_max": round(float(val_scores.max()), 4),
        "test_mean": round(float(test_scores.mean()), 4),
        "test_sd": round(float(test_scores.std()), 4),
        "test_min": round(float(test_scores.min()), 4),
        "test_max": round(float(test_scores.max()), 4),
        "gap_mean": round(float(gaps.mean()), 4),
        "gap_sd": round(float(gaps.std()), 4),
        "gap_min": round(float(gaps.min()), 4),
        "gap_max": round(float(gaps.max()), 4),
        "val_above": int((gaps > 0).sum()),
        "val_below": int((gaps < 0).sum()),
        "val_equal": int((gaps == 0).sum()),
        "majority_test_mean": round(float(np.mean([row["majority_test"] for row in holdout])), 4),
        "cv_mean": round(float(np.mean([row["cv"] for row in holdout])), 4),
        "cv_sd": round(float(np.std([row["cv"] for row in holdout])), 4),
        "abs_val_minus_test": round(float(np.mean([abs(row["val"] - row["test"]) for row in holdout])), 4),
        "abs_cv_minus_test": round(float(np.mean([abs(row["cv"] - row["test"]) for row in holdout])), 4),
        "cv_closer": int(sum(abs(row["cv"] - row["test"]) < abs(row["val"] - row["test"]) for row in holdout)),
        "val_closer": int(sum(abs(row["cv"] - row["test"]) > abs(row["val"] - row["test"]) for row in holdout)),
    }
    print("holdout", holdout_summary)

    selection = []
    for seed in range(protocol.N_SELECTION_SPLITS):
        x_train, x_val, x_test, y_train, y_val, y_test = protocol.split_three(x, y, seed)
        candidates = []
        for k in protocol.K_CANDIDATES:
            model = protocol.knn_model(k).fit(x_train, y_train)
            candidates.append(
                (k, float(accuracy_score(y_val, model.predict(x_val))), float(accuracy_score(y_test, model.predict(x_test))))
            )
        best_val = max(candidates, key=lambda row: (row[1], -row[0]))
        best_test = max(candidates, key=lambda row: row[2])
        by_count = {}
        for count in OPTIMISM_COUNTS:
            subset = candidates[:count]
            chosen = max(subset, key=lambda row: (row[1], -row[0]))
            by_count[count] = max(row[2] for row in subset) - chosen[2]
        selection.append(
            {
                "seed": seed,
                "optimism_by_count": by_count,
                "k": best_val[0],
                "val": best_val[1],
                "test": best_val[2],
                "best_test": best_test[2],
                "best_test_k": best_test[0],
            }
        )
    selection_summary = {
        "val_best_mean": round(float(np.mean([row["val"] for row in selection])), 4),
        "test_at_val_best_mean": round(float(np.mean([row["test"] for row in selection])), 4),
        "best_test_mean": round(float(np.mean([row["best_test"] for row in selection])), 4),
        "optimism": round(
            float(np.mean([row["best_test"] - row["test"] for row in selection])), 4
        ),
        "val_gap": round(float(np.mean([row["val"] - row["test"] for row in selection])), 4),
        "optimism_by_candidates": {
            str(count): round(float(np.mean([row["optimism_by_count"][count] for row in selection])), 4)
            for count in OPTIMISM_COUNTS
        },
        "chosen_k": {str(key): int(value) for key, value in zip(*np.unique([row["k"] for row in selection], return_counts=True))},
    }
    print("selection", selection_summary)

    rows = x.shape[0]
    noise = protocol.noise_matrix(rows)
    x_all = np.hstack([x, noise])
    balanced = protocol.balanced_labels()

    def leak_test(x_train, x_val, x_test, y_train, y_val, y_test, full_labels):
        leaky_chosen = SelectKBest(f_classif, k=protocol.K_FEATURES).fit(x_all, full_labels).get_support()
        scaler = StandardScaler().fit(x_train)
        leaky_model = LogisticRegression(max_iter=1000).fit(
            scaler.transform(x_train)[:, leaky_chosen], y_train
        )
        leaky_accuracy = float(accuracy_score(y_test, leaky_model.predict(scaler.transform(x_test)[:, leaky_chosen])))
        proper_chosen = SelectKBest(f_classif, k=protocol.K_FEATURES).fit(x_train, y_train).get_support()
        proper_model = LogisticRegression(max_iter=1000).fit(
            scaler.transform(x_train)[:, proper_chosen], y_train
        )
        proper_accuracy = float(accuracy_score(y_test, proper_model.predict(scaler.transform(x_test)[:, proper_chosen])))
        return leaky_accuracy, proper_accuracy

    rng = np.random.default_rng(protocol.LABEL_SEED)
    random_leaky, random_proper = [], []
    for trial in range(50):
        y_random = rng.permutation(balanced)
        x_train, x_val, x_test, y_train, y_val, y_test = protocol.split_three(x_all, y_random, trial)
        leaky, proper = leak_test(x_train, x_val, x_test, y_train, y_val, y_test, y_random)
        random_leaky.append(leaky)
        random_proper.append(proper)

    real_leaky, real_proper = [], []
    for trial in range(50):
        seed = trial + 1000
        x_train, x_val, x_test, y_train, y_val, y_test = protocol.split_three(x_all, y, seed)
        leaky, proper = leak_test(x_train, x_val, x_test, y_train, y_val, y_test, y)
        real_leaky.append(leaky)
        real_proper.append(proper)

    leakage = {
        "k_features": protocol.K_FEATURES,
        "noise_features": protocol.NOISE_FEATURES,
        "random": {
            "leaky": round(float(np.mean(random_leaky)), 4),
            "proper": round(float(np.mean(random_proper)), 4),
            "gain": round(float(np.mean(random_leaky) - np.mean(random_proper)), 4),
            "leaky_sd": round(float(np.std(random_leaky)), 4),
            "leaky_min": round(float(np.min(random_leaky)), 4),
            "leaky_max": round(float(np.max(random_leaky)), 4),
        },
        "real": {
            "leaky": round(float(np.mean(real_leaky)), 4),
            "proper": round(float(np.mean(real_proper)), 4),
        },
    }
    print("leakage", leakage)

    x_train, x_val, x_test, y_train, y_val, y_test = protocol.split_three(x, y, 0)
    model = protocol.logistic().fit(x_train, y_train)
    cv_scores = cross_val_score(protocol.logistic(), x_train, y_train, cv=5, scoring="accuracy")
    cross_validation = {
        "seed": 0,
        "train_rows": int(x_train.shape[0]),
        "val_rows": int(x_val.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "train": round(float(accuracy_score(y_train, model.predict(x_train))), 4),
        "val": round(float(accuracy_score(y_val, model.predict(x_val))), 4),
        "test": round(float(accuracy_score(y_test, model.predict(x_test))), 4),
        "folds": [round(float(score), 4) for score in cv_scores],
        "mean": round(float(cv_scores.mean()), 4),
        "sd": round(float(cv_scores.std()), 4),
    }
    print("cross_validation", cross_validation)

    print("leakage rounded", f"{leakage['random']['leaky']:.4f}", f"{leakage['random']['proper']:.4f}", f"{leakage['real']['leaky']:.4f}", f"{leakage['real']['proper']:.4f}")
    print("holdout rounded", f"{holdout_summary['test_min']:.4f}", f"{holdout_summary['test_max']:.4f}", f"{holdout_summary['gap_sd']:.4f}", f"{holdout_summary['gap_mean']:.4f}")

    payload = {
        "split_sizes": [int(x_train.shape[0]), int(x_val.shape[0]), int(x_test.shape[0])],
        "holdout": {"summary": holdout_summary, "rows": holdout},
        "selection": {"summary": selection_summary, "rows": selection},
        "leakage": leakage,
        "cross_validation": cross_validation,
    }
    (RESULTS / "f05.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote f05.json")


if __name__ == "__main__":
    main()
