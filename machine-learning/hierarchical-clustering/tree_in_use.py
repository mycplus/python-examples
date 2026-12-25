"""Hierarchical clustering in use: linkages, row order, where to cut, real data, repeated columns and large tables.

True groups are used only to judge a finished clustering.
"""

from __future__ import annotations

import itertools
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import BisectingKMeans, KMeans
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_wine,
    make_blobs,
    make_moons,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RESULTS = Path(__file__).resolve().parent / "results"
METHODS = ("single", "complete", "average", "ward")
FIVE = np.array([[0, 0], [4, 0], [0, 4], [4, 4], [2, 8]])

DATA = {
    "5 clear groups": lambda s: make_blobs(300, centers=FIVE, cluster_std=0.6, random_state=s),
    "5 overlapping groups": lambda s: make_blobs(300, centers=FIVE, cluster_std=1.0, random_state=s),
    "1 large and 2 small groups": lambda s: make_blobs([240, 30, 30], centers=[[0, 0], [6, 0], [0, 6]], cluster_std=[1.3, 0.5, 0.5], random_state=s),
    "2 clean moons": lambda s: make_moons(300, noise=0.05, random_state=s),
    "2 noisy moons": lambda s: make_moons(300, noise=0.15, random_state=s),
    "no groups": lambda s: (np.random.default_rng(s).normal(size=(300, 2)), np.zeros(300, int)),
}


def r3(value) -> float:
    return round(float(value), 3) + 0.0


def cut(tree: np.ndarray, k: int) -> np.ndarray:
    return fcluster(tree, k, "maxclust")


def score(truth, X, method: str) -> float:
    return adjusted_rand_score(truth, cut(linkage(X, method), len(set(truth))))


def linkages(draws: int = 20) -> dict:
    """Agreement with the true groups when each method is told how many there are."""
    out = {}
    for name, make in DATA.items():
        if name == "no groups":
            continue
        rows, biggest = [], []
        for seed in range(draws):
            X, y = make(seed)
            k = len(set(y))
            rows.append([score(y, X, m) for m in METHODS] + [adjusted_rand_score(y, KMeans(k, n_init=10, random_state=0).fit_predict(X)),
                                                             adjusted_rand_score(y, BisectingKMeans(k, n_init=10, random_state=0).fit_predict(X))])
            biggest.append(np.bincount(cut(linkage(X, "single"), k)).max() / len(X))
        out[name] = dict(zip((*METHODS, "kmeans", "bisecting"), map(r3, np.mean(rows, axis=0)))) | {"share_of_rows_in_largest_single_cluster": r3(np.mean(biggest))}
    return out


def row_order(points=(0.0, 1.0, 2.0, 4.0, 7.0)) -> dict:
    """The five points of the hand check in all 120 orders: which two groups come out?"""
    out = {}
    for method in METHODS:
        seen: Counter = Counter()
        for order in itertools.permutations(points):
            labels = cut(linkage(np.array(order)[:, None], method), 2)
            groups = sorted(sorted(int(p) for p, g in zip(order, labels) if g == c) for c in set(labels.tolist()))
            seen[" and ".join(str(g) for g in groups)] += 1
        out[method] = dict(sorted(seen.items(), key=lambda p: -p[1]))
    return out


def row_order_on_digits(shuffles: int = 10) -> dict:
    """The same images in another order: agreement with the first result, ten clusters."""
    X, _ = load_digits(return_X_y=True)
    out = {}
    for method in ("average", "ward"):
        first = cut(linkage(X, method), 10)
        agree = []
        for seed in range(shuffles):
            p = np.random.default_rng(seed).permutation(len(X))
            agree.append(adjusted_rand_score(first[p], cut(linkage(X[p], method), 10)))
        out[method] = {"lowest": r3(min(agree)), "mean": r3(np.mean(agree))}
    return out


def largest_gap(tree: np.ndarray, most: int = 10) -> int:
    """Number of clusters below the longest vertical stretch among the last ten merges."""
    heights = tree[-most:, 2]
    return len(heights) - int(np.argmax(np.diff(heights)))


def gap_rule(draws: int = 20) -> dict:
    out = {}
    for name, make in DATA.items():
        out[name] = {}
        for method in ("average", "ward"):
            picks = Counter(largest_gap(linkage(make(seed)[0], method)) for seed in range(draws))
            out[name][method] = {str(k): v for k, v in sorted(picks.items())}
    return out


def average_digits() -> tuple:
    X, y = load_digits(return_X_y=True)
    images = np.array([X[y == d].mean(axis=0) for d in range(10)])
    return images, linkage(images, "ward")


def digits() -> dict:
    X, y = load_digits(return_X_y=True)
    _, tree = average_digits()
    groups = cut(tree, 4)
    return {"images": {m: r3(score(y, X, m)) for m in METHODS} | {"kmeans": r3(adjusted_rand_score(y, KMeans(10, n_init=10, random_state=0).fit_predict(X))),
                                                                 "bisecting": r3(adjusted_rand_score(y, BisectingKMeans(10, n_init=10, random_state=0).fit_predict(X)))},
            "tree of average images": {"heights": [round(float(h), 1) for h in tree[:, 2]], "leaves": leaves_list(tree).tolist(), "four groups": [np.flatnonzero(groups == g).tolist() for g in sorted(set(groups.tolist()))]}}


def wine() -> dict:
    data = load_wine()
    out = {}
    for name, X in (("raw", data.data), ("standardised", StandardScaler().fit_transform(data.data))):
        out[name] = {m: {"ari": r3(score(data.target, X, m)), "sizes": sorted(np.bincount(cut(linkage(X, m), 3))[1:].tolist(), reverse=True)} for m in METHODS}
    return out


def column_tree(X: np.ndarray) -> np.ndarray:
    """Columns are close when they are strongly correlated, in either direction."""
    distance = 1 - np.abs(np.corrcoef(X.T))
    np.fill_diagonal(distance, 0)
    return linkage(squareform(distance, checks=False), "average")


def repeated_columns(limits=(0.1, 0.2, 0.3, 0.5)) -> dict:
    """Keep the first column of every group and see what a classifier loses."""
    data = load_breast_cancer()
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=0)

    def accuracy(X):
        return r3(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), X, data.target, cv=folds).mean())

    tree = column_tree(data.data)
    out = {"all": {"columns": data.data.shape[1], "accuracy": accuracy(data.data)}}
    for limit in limits:
        labels = fcluster(tree, limit, "distance")
        first = [int(np.flatnonzero(labels == g)[0]) for g in sorted(set(labels.tolist()))]
        largest = np.flatnonzero(labels == np.argmax(np.bincount(labels)))
        out[f"distance {limit}"] = {"columns": len(first), "accuracy": accuracy(data.data[:, sorted(first)]), "largest_group": [str(data.feature_names[i]) for i in largest]}
    return out


def two_steps(rows: int = 50_000, draws: int = 5) -> dict:
    """k-means down to 200 centres, then a tree of the centres."""
    scores = []
    for seed in range(draws):
        X, y = make_blobs(rows, centers=FIVE, cluster_std=0.8, random_state=seed)
        small = KMeans(200, n_init=1, random_state=seed).fit(X)
        scores.append([adjusted_rand_score(y, cut(linkage(small.cluster_centers_, "ward"), 5)[small.labels_]), adjusted_rand_score(y, KMeans(5, n_init=10, random_state=0).fit_predict(X))])
    a, b = np.mean(scores, axis=0)
    return {"rows": rows, "two_steps": r3(a), "kmeans": r3(b), "full_tree_would_need_gb": round(rows * (rows - 1) / 2 * 8 / 1e9, 1)}


def timing(sizes=(1000, 5000, 10000, 20000)) -> None:
    for n in sizes:
        X = np.random.default_rng(0).normal(size=(n, 10))
        start = time.perf_counter()
        linkage(X, "ward")
        print(f"timing (varies): {n} rows, ward: {time.perf_counter() - start:.2f} s, distances {n * (n - 1) / 2 * 8 / 1e6:.0f} MB", flush=True)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    timing()
    out = {"linkages": linkages(), "row_order": row_order(), "row_order_on_digits": row_order_on_digits(), "gap_rule": gap_rule(), "digits": digits(), "wine": wine(),
           "repeated_columns": repeated_columns(), "two_steps": two_steps()}
    (RESULTS / "tree_in_use.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for part, section in out.items():
        print(f"== {part}")
        for key, value in section.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
