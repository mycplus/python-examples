"""SUP07 fair benchmarking: equal 12-candidate budgets, paired splits, spread and timing."""

from __future__ import annotations

import argparse
import json
import timeit
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEEDS = tuple(range(20))
MODEL_NAMES = ("logistic", "knn", "tree")
CANDIDATES = 12
REPEAT = 7
GRIDS: dict[str, list[dict[str, object]]] = {
    "logistic": [
        {"model__C": c, "model__class_weight": weight}
        for c in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
        for weight in (None, "balanced")
    ],
    "knn": [
        {"model__n_neighbors": k, "model__weights": weight}
        for k in (1, 3, 5, 7, 9, 11)
        for weight in ("uniform", "distance")
    ],
    "tree": [
        {"model__max_depth": depth, "model__min_samples_leaf": leaf}
        for depth in (2, 3, 4, 5, 6, None)
        for leaf in (1, 5)
    ],
}


def load_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    data = load_wine()
    return data.data, data.target, [str(name) for name in data.target_names]


def make_splits(y: np.ndarray, seeds: tuple[int, ...] = SEEDS) -> list[dict[str, object]]:
    """Stratified 60/20/20 splits; validation and test are disjoint from train."""
    out = []
    for seed in seeds:
        indices = np.arange(len(y))
        train, rest = train_test_split(indices, test_size=0.40, random_state=seed, stratify=y)
        val, test = train_test_split(rest, test_size=0.50, random_state=seed, stratify=y[rest])
        out.append({"seed": seed, "train": train.tolist(), "val": val.tolist(), "test": test.tolist()})
    return out


def build_estimator(name: str) -> Pipeline:
    if name == "logistic":
        model = LogisticRegression(max_iter=5000)
    elif name == "knn":
        model = KNeighborsClassifier()
    elif name == "tree":
        model = DecisionTreeClassifier(random_state=0)
    else:
        raise ValueError(f"unknown model: {name}")
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def select_best(scores: list[float]) -> int:
    """Index of the highest validation accuracy; ties keep the first candidate."""
    return max(range(len(scores)), key=lambda index: (scores[index], -index))


def clean_params(params: dict[str, object]) -> dict[str, object]:
    return {key.removeprefix("model__"): value for key, value in params.items()}


def tune_and_test(name: str, split: dict[str, object], X: np.ndarray, y: np.ndarray) -> dict[str, object]:
    train, val, test = split["train"], split["val"], split["test"]  # type: ignore[assignment]
    grid = GRIDS[name]
    scores = []
    for params in grid:
        estimator = build_estimator(name).set_params(**params)
        estimator.fit(X[train], y[train])
        scores.append(float(accuracy_score(y[val], estimator.predict(X[val]))))
    index = select_best(scores)
    chosen = build_estimator(name).set_params(**grid[index]).fit(X[train], y[train])
    predicted = chosen.predict(X[test])
    return {
        "candidate": index + 1,
        "params": clean_params(grid[index]),
        "validation_accuracy": round(scores[index], 4),
        "test_correct": int((predicted == y[test]).sum()),
        "test_rows": len(test),
        "test_accuracy": round(float(accuracy_score(y[test], predicted)), 4),
        "test_macro_f1": round(float(f1_score(y[test], predicted, average="macro")), 4),
    }


def run_all(X: np.ndarray, y: np.ndarray, splits: list[dict[str, object]], names: tuple[str, ...] = MODEL_NAMES) -> list[dict[str, object]]:
    rows = []
    for split in splits:
        train, _val, test = split["train"], split["val"], split["test"]  # type: ignore[assignment]
        majority = int(np.bincount(y[train]).argmax())
        baseline = [majority] * len(test)
        row: dict[str, object] = {
            "seed": split["seed"],
            "majority_class": majority,
            "majority_correct": int((np.array(baseline) == y[test]).sum()),
            "majority_accuracy": round(float(accuracy_score(y[test], baseline)), 4),
            "majority_macro_f1": round(float(f1_score(y[test], baseline, average="macro")), 4),
            "models": {},
        }
        for name in names:
            row["models"][name] = tune_and_test(name, split, X, y)  # type: ignore[index]
        rows.append(row)
    return rows


def _stats(values: list[float]) -> dict[str, float]:
    array = np.array(values, dtype=float)
    return {
        "mean": round(float(array.mean()), 4),
        "sd": round(float(array.std(ddof=1)), 4),
        "min": round(float(array.min()), 4),
        "max": round(float(array.max()), 4),
    }


def summarize(rows: list[dict[str, object]], names: tuple[str, ...] = MODEL_NAMES) -> dict[str, object]:
    models = {}
    for name in names:
        accuracy = [float(row["models"][name]["test_accuracy"]) for row in rows]  # type: ignore[index]
        f1 = [float(row["models"][name]["test_macro_f1"]) for row in rows]  # type: ignore[index]
        models[name] = {"accuracy": _stats(accuracy), "macro_f1": _stats(f1)}
    pairs = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            diffs = [float(row["models"][left]["test_accuracy"]) - float(row["models"][right]["test_accuracy"]) for row in rows]  # type: ignore[index]
            f1_diffs = [float(row["models"][left]["test_macro_f1"]) - float(row["models"][right]["test_macro_f1"]) for row in rows]  # type: ignore[index]
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "mean_accuracy_diff": round(float(np.mean(diffs)), 4),
                    "sd_accuracy_diff": round(float(np.std(diffs, ddof=1)), 4),
                    "left_wins": int(sum(value > 0 for value in diffs)),
                    "right_wins": int(sum(value < 0 for value in diffs)),
                    "ties": int(sum(value == 0 for value in diffs)),
                    "mean_macro_f1_diff": round(float(np.mean(f1_diffs)), 4),
                }
            )
    return {
        "models": models,
        "pairs": pairs,
        "majority": {
            "accuracy": _stats([float(row["majority_accuracy"]) for row in rows]),
            "macro_f1": _stats([float(row["majority_macro_f1"]) for row in rows]),
        },
    }


def time_models(X: np.ndarray, y: np.ndarray, splits: list[dict[str, object]], repeat: int = REPEAT) -> dict[str, object]:
    timing = {}
    for name in MODEL_NAMES:
        def batch(model_name: str = name) -> None:
            for split in splits:
                tune_and_test(model_name, split, X, y)

        times = timeit.repeat(batch, repeat=repeat, number=1)
        timing[name] = {"seconds": round(min(times), 6), "times": [round(value, 6) for value in times]}
    return timing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/benchmark.json")
    parser.add_argument("--repeat", type=int, default=REPEAT)
    args = parser.parse_args()
    X, y, classes = load_data()
    splits = make_splits(y)
    rows = run_all(X, y, splits)
    timing = time_models(X, y, splits, repeat=args.repeat)
    payload = {
        "dataset": {"name": "wine", "rows": int(X.shape[0]), "features": int(X.shape[1]), "classes": classes, "counts": [int((y == i).sum()) for i in range(len(classes))], "majority_overall": round(float((y == np.bincount(y).argmax()).mean()), 4)},
        "budget": {"splits": len(splits), "candidates_per_model": CANDIDATES, "candidate_fit_per_model": CANDIDATES * len(splits), "refits_per_model": len(splits), "fits_per_model": (CANDIDATES + 1) * len(splits), "total_fits": (CANDIDATES + 1) * len(splits) * len(MODEL_NAMES), "test_rows_per_split": len(splits[0]["test"]), "train_rows_per_split": len(splits[0]["train"]), "validation_rows_per_split": len(splits[0]["val"]), "selection": "accuracy on validation", "tie_break": "first candidate in grid order", "candidate_grid_sizes": {name: len(GRIDS[name]) for name in MODEL_NAMES}, "grids": GRIDS},
        "split_sizes": {"train": len(splits[0]["train"]), "validation": len(splits[0]["val"]), "test": len(splits[0]["test"])},
        "per_split": rows,
        "summary": summarize(rows),
        "timing": {"repeat": args.repeat, "number": 1, "timer": "timeit default timer, fastest of repeat runs of the complete 20-split tuning batch per model", "by_model": timing},
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("dataset", payload["dataset"])
    print("budget", {k: v for k, v in payload["budget"].items() if k not in ("grids",)})
    for name in MODEL_NAMES:
        print(name, payload["summary"]["models"][name])
    print("pairs")
    for pair in payload["summary"]["pairs"]:
        print(pair)
    print("majority", payload["summary"]["majority"])
    print("timing", {name: timing[name]["seconds"] for name in MODEL_NAMES})
    print("first split", rows[0])


if __name__ == "__main__":
    main()
