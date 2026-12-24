"""How isolation forest behaves in use: exact depths, the default threshold, empty corners, far points, clumps and real data.

Labels are used only to judge finished scores.
"""

from __future__ import annotations

import json
import time
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import iso_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"


def forest(X: np.ndarray, seed: int = 0, trees: int = 300, **options) -> IsolationForest:
    return IsolationForest(n_estimators=trees, random_state=seed, **options).fit(X)


def anomaly_score(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Higher means easier to isolate. scikit-learn returns the negative."""
    return -model.score_samples(np.asarray(X, dtype=float))


def neighbour_distance(train: np.ndarray, X: np.ndarray, k: int = 10, own_rows: bool = False) -> np.ndarray:
    """Mean distance to the k nearest training rows, a simple rival score."""
    nearest = NearestNeighbors(n_neighbors=k).fit(train)
    return (nearest.kneighbors() if own_rows else nearest.kneighbors(X))[0].mean(axis=1)


def rounded(values, places: int = 4) -> list:
    return [round(float(v), places) + 0.0 for v in values]


def expected_depths(points: tuple) -> list:
    """Exact average number of random cuts that isolates each point on a line, over all possible trees."""

    @cache
    def depth(first: int, last: int, target: int) -> Fraction:
        if first == last:
            return Fraction(0)
        total = Fraction(1)
        for cut in range(first, last):
            chance = Fraction(points[cut + 1] - points[cut], points[last] - points[first])
            total += chance * (depth(first, cut, target) if target <= cut else depth(cut + 1, last, target))
        return total

    return [float(depth(0, len(points) - 1, t)) for t in range(len(points))]


def benchmark():
    """The data of experiments.py: 5,000 normal rows for training, 3,000 normal and 30 unusual rows for testing."""
    rng = np.random.default_rng(0)
    X, y, _ = lab.make_data(rng, 5000, 10)
    return (X[y == 0], *lab.make_data(rng, 3000, 10))


def threshold(train, X, y) -> dict:
    """What each contamination setting flags. The scores are the same in every row."""
    out = {}
    for setting in ("auto", 0.01, 0.05, 0.1):
        model = forest(train, contamination=setting)
        flagged = model.predict(X) == -1
        out[str(setting)] = {"cut": round(float(-model.offset_), 4), "training_rows_flagged": round(float(np.mean(model.predict(train) == -1)), 4),
                             "normal_test_rows_flagged": round(float(flagged[y == 0].mean()), 4), "anomalies_found": int(flagged[y == 1].sum())}
    return out


def auto_on_pure_noise(columns=(1, 2, 5, 10, 20)) -> dict:
    """Share of rows that the default threshold flags in one round cloud without any anomaly, average of ten draws."""
    return {str(d): round(float(np.mean([np.mean(forest(X := np.random.default_rng(s).normal(size=(2000, d)), s, 100).predict(X) == -1) for s in range(10)])), 4) for d in columns}


def by_type(train, X, y, types) -> dict:
    """For each kind of anomaly, the share of normal rows that it outscores."""
    out = {}
    for name, score in (("forest", anomaly_score(forest(train), X)), ("neighbours", neighbour_distance(train, X))):
        out[name] = {t: round(float(np.mean([np.mean(score[y == 0] < v) for v in score[types == t]])), 4) for t in ("shifted", "gap", "cluster")}
    out["normal_training_rows_within_half_of_the_origin"] = int(np.sum(np.hypot(*train.T) < 0.5))
    return out


def two_diagonal_groups(seed: int = 0, n: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal((0, 10), 1, (n, 2)), rng.normal((10, 0), 1, (n, 2))])


def empty_corners(seeds: int = 10) -> dict:
    """Axis-parallel cuts cross both groups, so empty corners look more normal than other empty places."""
    places = {"centre of a group": (0, 10), "empty corner (0, 0)": (0, 0), "empty corner (10, 10)": (10, 10), "between the groups (5, 5)": (5, 5), "outside (-5, -5)": (-5, -5)}
    X = two_diagonal_groups()
    P = np.array(list(places.values()), dtype=float)
    models = [forest(X, s) for s in range(seeds)]
    score = np.mean([anomaly_score(m, P) for m in models], axis=0)
    beaten = np.mean([[np.mean(anomaly_score(m, X) >= v) for v in anomaly_score(m, P)] for m in models], axis=0)
    flagged = np.sum([anomaly_score(m, P) > np.quantile(anomaly_score(m, X), 0.99) for m in models], axis=0)
    distance = neighbour_distance(X, P)
    return {name: {"score": round(float(s), 4), "normal_rows_scoring_higher": round(float(b), 4), "flagged_at_1_percent": f"{f} of {seeds}", "distance_to_10_nearest": round(float(d), 2)}
            for name, s, b, f, d in zip(places, score, beaten, flagged, distance)}


def far_points(train) -> dict:
    """Beyond the training range nothing changes: the last cut is the last cut."""
    model = forest(train)
    return {str(x): round(float(anomaly_score(model, [(x, 0)])[0]), 4) for x in (2, 3, 4, 5, 6, 10, 1000)}


def clump(sizes=(32, 64, 128, 256, 512, 1024, 2048, 4096), seeds: int = 10) -> dict:
    """100 anomalies in a tight clump, hidden in the training data next to 4,000 normal rows."""
    out = {str(n): [] for n in sizes}
    out["neighbours"] = []
    y = np.r_[np.zeros(4000), np.ones(100)]
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        X = np.vstack([rng.normal(size=(4000, 2)), rng.normal((4, 4), 0.1, (100, 2))])
        for n in sizes:
            out[str(n)].append(average_precision_score(y, anomaly_score(forest(X, seed, 100, max_samples=n), X)))
        out["neighbours"].append(average_precision_score(y, neighbour_distance(X, X, own_rows=True)))
    return {name: round(float(np.mean(v)), 4) for name, v in out.items()}


def tumours(seeds: int = 10) -> dict:
    """Benign tumours are normal, 20 malignant ones are the anomalies in the test rows."""
    data = load_breast_cancer()
    benign, malignant = data.data[data.target == 1], data.data[data.target == 0]
    out = {}
    for name, hidden, noise in (("clean training rows", 0, 0), ("20 malignant rows hidden in training", 20, 0), ("60 malignant rows hidden in training", 60, 0), ("30 random columns added", 0, 30), ("300 random columns added", 0, 300)):
        rows = []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            b, m = rng.permutation(len(benign)), rng.permutation(len(malignant))
            train = np.vstack([benign[b[:250]], malignant[m[len(m) - hidden:]]])
            test = np.vstack([benign[b[250:]], malignant[m[:20]]])
            y = np.r_[np.zeros(len(b) - 250), np.ones(20)]
            train, test = np.hstack([train, rng.normal(size=(len(train), noise))]), np.hstack([test, rng.normal(size=(len(test), noise))])
            scaler = StandardScaler().fit(train)
            train, test = scaler.transform(train), scaler.transform(test)
            scores = (anomaly_score(forest(train, seed), test), neighbour_distance(train, test, 5), np.abs(test).max(axis=1))
            rows.append([f(y, s) for f in (roc_auc_score, average_precision_score) for s in scores])
        mean = np.mean(rows, axis=0)
        out[name] = {k: round(float(v), 4) for k, v in zip(("forest_roc", "neighbours_roc", "largest_z_roc", "forest_ap", "neighbours_ap", "largest_z_ap"), mean)}
    return out


def digits() -> dict:
    """One digit is normal, 20 images of other digits are the anomalies."""
    X, y = load_digits(return_X_y=True)
    rows = []
    for digit in range(10):
        rng = np.random.default_rng(digit)
        normal, other = rng.permutation(X[y == digit]), X[y != digit]
        test = np.vstack([normal[100:], other[rng.choice(len(other), 20, replace=False)]])
        truth = np.r_[np.zeros(len(normal) - 100), np.ones(20)]
        rows.append((roc_auc_score(truth, anomaly_score(forest(normal[:100]), test)), roc_auc_score(truth, neighbour_distance(normal[:100], test, 5))))
    return dict(zip(("forest_roc", "neighbours_roc"), rounded(np.mean(rows, axis=0))))


def seed_agreement(train, trees=(10, 50, 100, 300, 1000), top: int = 50) -> dict:
    """Overlap of the 50 most unusual training rows between forests with different seeds."""
    out = {}
    for n in trees:
        picks = [set(np.argsort(-anomaly_score(forest(train, s, n), train))[:top].tolist()) for s in range(6)]
        out[str(n)] = round(float(np.mean([len(a & b) / top for i, a in enumerate(picks) for b in picks[i + 1:]])), 4)
    return out


def scaling(train, X) -> dict:
    """Changing units keeps the ranking; taking logarithms does not."""
    base = np.argsort(-anomaly_score(forest(train), X))[:50]
    units = np.array([1024.0, 1 / 1024])
    again = np.argsort(-anomaly_score(forest(train * units), X * units))[:50]
    bent = np.argsort(-anomaly_score(forest(np.exp(train)), np.exp(X)))[:50]
    return {"top_50_kept_after_new_units": len(set(base) & set(again)), "top_50_kept_after_exponential": len(set(base) & set(bent))}


def timing(rows: int = 50_000, columns: int = 10) -> None:
    X = np.random.default_rng(0).normal(size=(rows, columns))
    marks = [time.perf_counter()]
    model = forest(X, 0, 100)
    marks.append(time.perf_counter())
    model.score_samples(X)
    marks.append(time.perf_counter())
    neighbour_distance(X, X, own_rows=True)
    marks.append(time.perf_counter())
    a, b, c = np.diff(marks)
    print(f"timing (varies): {rows} rows, {columns} columns: forest fit {a:.2f} s, score {b:.2f} s; ten nearest neighbours {c:.1f} s", flush=True)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    train, X, y, types = benchmark()
    timing()
    points = (0, 1, 2, 3, 4, 100)
    out = {"expected_depths": dict(zip(map(str, points), rounded(expected_depths(points)))),
           "expected_depths_outlier_at_10": dict(zip(map(str, (0, 1, 2, 3, 4, 10)), rounded(expected_depths((0, 1, 2, 3, 4, 10))))),
           "threshold": threshold(train, X, y), "auto_on_pure_noise": auto_on_pure_noise(), "by_type": by_type(train, X, y, types), "empty_corners": empty_corners(),
           "far_points": far_points(train), "clump": clump(), "tumours": tumours(), "digits": digits(), "seed_agreement": seed_agreement(train), "scaling": scaling(train, X)}
    (RESULTS / "forest_in_use.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for part, section in out.items():
        print(f"== {part}")
        for key, value in section.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
