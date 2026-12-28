"""How often does a model comparison name the wrong winner? Five checks, most of them on data where the truth is known."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, loguniform, norm, randint, t
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROWS, SPLITS = 200, 20


def corrected_p_value(differences: np.ndarray, train_rows: int, test_rows: int) -> float:
    """Paired t-test for repeated splits of one table (Nadeau and Bengio, 2003)."""
    d = np.asarray(differences, dtype=float)
    if d.std(ddof=1) == 0:
        return 1.0 if d.mean() == 0 else 0.0
    error = np.sqrt((1 / len(d) + test_rows / train_rows) * d.var(ddof=1))
    return float(2 * t.sf(abs(d.mean()) / error, len(d) - 1))


def simple_p_value(differences: np.ndarray) -> float:
    """The usual paired t-test, which treats the splits as independent."""
    return corrected_p_value(differences, 1, 0)


def two_views(rows: int, rng: np.random.Generator, extra: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two tables with five clues each for the same answer. With extra=0 both are equally useful."""
    y = np.repeat([0, 1], rows // 2)
    side = 2 * y[:, None] - 1
    return 0.35 * side + rng.normal(size=(rows, 5)), (0.35 + extra) * side + rng.normal(size=(rows, 5)), y


def split_scores(a: np.ndarray, b: np.ndarray, y: np.ndarray, seed: int, splits: int = SPLITS) -> np.ndarray:
    """Accuracy of model A and model B on the same test rows, one line per split."""
    out = []
    for train, test in StratifiedShuffleSplit(splits, test_size=0.2, random_state=seed).split(a, y):
        out.append([LogisticRegression().fit(x[train], y[train]).score(x[test], y[test]) for x in (a, b)])
    return np.array(out)


def true_accuracy(model: LogisticRegression, clue: float) -> float:
    """Share of correct answers on endless new rows. The noise is normal, so a formula gives it."""
    w, b = model.coef_[0], model.intercept_[0]
    return float((norm.cdf((clue * w.sum() + b) / np.linalg.norm(w)) + norm.cdf((clue * w.sum() - b) / np.linalg.norm(w))) / 2)


def false_winners(tables: int, extra: float = 0.0, rows: int = ROWS, splits: int = SPLITS) -> dict[str, float]:
    """Compare model A and B on many tables. Count how often each rule names a winner."""
    train, test = int(rows * 0.8), int(rows * 0.2)
    names = {"higher average": [], "simple t-test": [], "wins and losses": [], "corrected t-test": []}
    ahead = []
    for i in range(tables):
        a, b, y = two_views(rows, np.random.default_rng([1, i]), extra)
        s = split_scores(a, b, y, i, splits)
        d = s[:, 1] - s[:, 0]
        wins, losses = int((d > 0).sum()), int((d < 0).sum())
        names["higher average"].append(d.mean() != 0)
        names["simple t-test"].append(simple_p_value(d) < 0.05)
        names["wins and losses"].append(wins + losses > 0 and binomtest(wins, wins + losses).pvalue < 0.05)
        names["corrected t-test"].append(corrected_p_value(d, train, test) < 0.05)
        ahead.append([np.sign(d[0]), np.sign(d.mean())])
    ahead = np.array(ahead)
    out = {name: round(float(np.mean(v)), 3) for name, v in names.items()}
    out |= {"one split: B ahead": round(float((ahead[:, 0] > 0).mean()), 3), "one split: tie": round(float((ahead[:, 0] == 0).mean()), 3), "one split: A ahead": round(float((ahead[:, 0] < 0).mean()), 3), "all splits: B ahead": round(float((ahead[:, 1] > 0).mean()), 3)}
    exact = []
    for i in range(2000):
        a, b, y = two_views(train, np.random.default_rng([2, i]), extra)
        exact.append([true_accuracy(LogisticRegression().fit(a, y), 0.35), true_accuracy(LogisticRegression().fit(b, y), 0.35 + extra)])
    out |= {"true accuracy A": round(float(np.mean(exact, axis=0)[0]), 4), "true accuracy B": round(float(np.mean(exact, axis=0)[1]), 4)}
    return out


def curved(rows: int, seed: int, noise: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Ten columns, five of them useful, with curves and one interaction."""
    rng = np.random.default_rng(seed)
    x = rng.random((rows, 10))
    signal = 10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4]
    return x, (signal + rng.normal(0, noise, rows) > 14.4).astype(int)


def tuning_effort(runs: int, candidates: int = 30) -> dict[str, float]:
    """Support vector machine against gradient boosting, each with default settings and after the same search."""
    models = {
        "svm": (make_pipeline(StandardScaler(), SVC()), {"svc__C": loguniform(0.1, 1000), "svc__gamma": loguniform(0.001, 1)}),
        "boosting": (HistGradientBoostingClassifier(random_state=0), {"learning_rate": loguniform(0.03, 0.3), "max_iter": randint(30, 200), "max_leaf_nodes": randint(3, 16), "min_samples_leaf": randint(5, 50)}),
    }
    scores: dict[str, list[float]] = {}
    for run in range(runs):
        x, y = curved(500, run, noise=0.5)
        x_new, y_new = curved(20_000, 1000 + run, noise=0.5)
        for name, (model, options) in models.items():
            scores.setdefault(f"{name}, default", []).append(model.fit(x, y).score(x_new, y_new))
            search = RandomizedSearchCV(model, options, n_iter=candidates, cv=5, random_state=run, n_jobs=2).fit(x, y)
            scores.setdefault(f"{name}, tuned", []).append(search.score(x_new, y_new))
    out: dict[str, float] = {k: round(float(np.mean(v)), 4) for k, v in scores.items()}
    for a in ("default", "tuned"):
        for b in ("default", "tuned"):
            out[f"svm {a} beats boosting {b}"] = int(sum(p > q for p, q in zip(scores[f"svm, {a}"], scores[f"boosting, {b}"], strict=True)))
    return out | {"runs": runs, "candidates": candidates}


def five_models() -> dict[str, object]:
    return {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "k-nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "decision tree": DecisionTreeClassifier(random_state=0),
        "random forest": RandomForestClassifier(200, random_state=0, n_jobs=2),
        "gradient boosting": HistGradientBoostingClassifier(random_state=0),
    }


def several_tables() -> dict[str, dict[str, float]]:
    tables = {"wine": load_wine(return_X_y=True), "breast cancer": load_breast_cancer(return_X_y=True), "digits": load_digits(return_X_y=True), "curved": curved(1000, 0)}
    out: dict[str, dict[str, float]] = {}
    for table, (x, y) in tables.items():
        folds = list(StratifiedShuffleSplit(10, test_size=0.2, random_state=0).split(x, y))
        scores = {name: np.array([model.fit(x[a], y[a]).score(x[b], y[b]) for a, b in folds]) for name, model in five_models().items()}
        out[table] = {"rows": len(y)} | {name: round(float(v.mean()), 4) for name, v in scores.items()}
        best, second = sorted(scores, key=lambda name: -scores[name].mean())[:2]
        out[table]["p value, best against second"] = round(corrected_p_value(scores[best] - scores[second], len(folds[0][0]), len(folds[0][1])), 3)
    return out


def same_rows() -> dict[str, float]:
    """Two models on the breast cancer table: how much the difference jumps with shared and with separate test rows."""
    x, y = load_breast_cancer(return_X_y=True)
    logistic, forest = five_models()["logistic regression"], five_models()["random forest"]
    def score(model: object, seed: int) -> float:
        train, test = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=seed).split(x, y))
        return model.fit(x[train], y[train]).score(x[test], y[test])

    one = np.array([score(logistic, i) for i in range(200)])
    two = np.array([score(forest, i) for i in range(200)])
    return {"logistic regression": round(float(one.mean()), 4), "random forest": round(float(two.mean()), 4), "spread, same rows": round(float((one - two).std(ddof=1)), 4), "spread, separate rows": round(float((one[:100] - two[100:]).std(ddof=1)), 4)}


def seconds(repeat: int = 3) -> dict[str, dict[str, dict[str, float]]]:
    """Milliseconds to train on n rows and to predict 1,000 rows. The fastest of three runs counts."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    x_new, _ = curved(1000, 99)
    for rows in (1_000, 10_000, 100_000):
        x, y = curved(rows, 1)
        for name, model in five_models().items():
            fit, predict = [], []
            for _ in range(repeat):
                start = time.perf_counter()
                model.fit(x, y)
                middle = time.perf_counter()
                model.predict(x_new)
                fit.append(middle - start)
                predict.append(time.perf_counter() - middle)
            out.setdefault(name, {})[str(rows)] = {"train": round(1000 * min(fit), 2), "predict": round(1000 * min(predict), 2)}
    return out


def wine_again() -> dict[str, object]:
    """The published benchmark: 20 splits of 178 wines with 106 training and 36 test rows, judged by both tests."""
    data = json.loads((Path(__file__).resolve().parent / "results" / "benchmark-ubuntu.json").read_text(encoding="utf-8"))["per_split"]
    out: dict[str, object] = {}
    for a, b in (("logistic", "knn"), ("logistic", "tree"), ("knn", "tree")):
        d = np.array([(r["models"][a]["test_correct"] - r["models"][b]["test_correct"]) / 36 for r in data])
        out[f"{a} - {b}"] = {"difference": round(float(d.mean()), 4), "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "simple p": round(simple_p_value(d), 4), "corrected p": round(corrected_p_value(d, 106, 36), 3), "corrected p, 142 rows": round(corrected_p_value(d, 142, 36), 3)}
    return out


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/compare-models.json")
    parser.add_argument("--tables", type=int, default=2000)
    parser.add_argument("--only", help="run one part and keep the other results in the output file")
    args = parser.parse_args()
    parts = {
        "wine": wine_again,
        "equal models": lambda: false_winners(args.tables),
        "B is better": lambda: false_winners(args.tables, extra=0.1),
        "equal models, 100 splits": lambda: false_winners(args.tables // 4, splits=100),
        "B is better, 100 splits": lambda: false_winners(args.tables // 4, extra=0.1, splits=100),
        "B is better, 1000 rows": lambda: false_winners(args.tables // 4, extra=0.1, rows=1000),
        "tuning": lambda: tuning_effort(20),
        "same rows": same_rows,
        "tables": several_tables,
        "milliseconds": seconds,
    }
    out = Path(args.out)
    data: dict[str, object] = json.loads(out.read_text(encoding="utf-8")) if args.only and out.exists() else {}
    data |= {"settings": {"rows": ROWS, "splits": SPLITS, "tables": args.tables}}
    for name, part in parts.items():
        if args.only not in (None, name):
            continue
        data[name] = part()
        print(name, data[name], flush=True)
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
