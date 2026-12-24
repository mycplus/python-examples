"""Where clustering metrics mislead: data without groups, uneven sizes, curved shapes, scaling, noise labels and chance.

True groups are used only to judge a finished clustering.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_digits, load_iris, load_wine, make_blobs, make_moons
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    rand_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

RESULTS = Path(__file__).resolve().parent / "results"
FIVE = np.array([[0, 0], [4, 0], [0, 4], [4, 4], [2, 8]])


def kmeans(X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


def even_square(seed: int, n: int = 500) -> np.ndarray:
    return np.random.default_rng(seed).uniform(size=(n, 2))


def uneven(seed: int):
    return make_blobs([300, 30, 30], centers=[[0, 0], [5, 0], [7.5, 0]], cluster_std=[1.2, 0.4, 0.4], random_state=seed)


MAKERS = {
    "5 clear groups": lambda s: make_blobs(500, centers=FIVE, cluster_std=0.6, random_state=s)[0],
    "5 overlapping groups": lambda s: make_blobs(500, centers=FIVE, cluster_std=1.1, random_state=s)[0],
    "1 large and 2 small groups": lambda s: uneven(s)[0],
    "2 moons": lambda s: make_moons(300, noise=0.05, random_state=s)[0],
    "no groups, even square": even_square,
    "no groups, round cloud": lambda s: np.random.default_rng(s).normal(size=(500, 2)),
}


def choosing_k(draws: int = 20, ks=range(2, 9)) -> dict:
    """Which k do silhouette and Davies-Bouldin pick, and how good is the best silhouette?"""
    out = {}
    for name, make in MAKERS.items():
        by_silhouette, by_db, best, curves = Counter(), Counter(), [], []
        for seed in range(draws):
            X = make(seed)
            labels = {k: kmeans(X, k) for k in ks}
            s = {k: silhouette_score(X, v) for k, v in labels.items()}
            d = {k: davies_bouldin_score(X, v) for k, v in labels.items()}
            by_silhouette[max(s, key=s.get)] += 1
            by_db[min(d, key=d.get)] += 1
            best.append(max(s.values()))
            curves.append(list(s.values()))
        out[name] = {"silhouette_picks": {str(k): v for k, v in sorted(by_silhouette.items())},
                     "davies_bouldin_picks": {str(k): v for k, v in sorted(by_db.items())},
                     "best_silhouette_mean": round(float(np.mean(best)), 4),
                     "mean_silhouette_by_k": dict(zip(map(str, ks), np.mean(curves, axis=0).round(4).tolist()))}
    return out


def correlated_cloud(seed: int, n: int = 300, columns: int = 10) -> np.ndarray:
    """No groups: one cloud whose ten columns mostly repeat two hidden quantities."""
    rng = np.random.default_rng(seed)
    mixing = np.random.default_rng(99).normal(size=(2, columns))
    return rng.normal(size=(n, 2)) @ mixing + 0.3 * rng.normal(size=(n, columns))


def random_baseline(X: np.ndarray, k: int, draws: int = 20, aligned: bool = True) -> np.ndarray:
    """Silhouettes that k-means reaches on even points in the same box, by default the box along the PCA axes."""
    rng = np.random.default_rng(0)
    P = PCA().fit_transform(X) if aligned else X
    low, high = P.min(axis=0), P.max(axis=0)
    fakes = (rng.uniform(low, high, size=P.shape) for _ in range(draws))
    return np.array([silhouette_score(F, kmeans(F, k)) for F in fakes])


def against_baseline(draws: int = 20) -> dict:
    """Is the silhouette above everything that 20 groupless tables reach at the same k?"""
    makers = {**MAKERS, "no groups, correlated columns": correlated_cloud}
    out = {}
    for name, k in (("5 clear groups", 5), ("5 overlapping groups", 5), ("no groups, even square", 4), ("no groups, round cloud", 3), ("no groups, correlated columns", 3)):
        rows = []
        for seed in range(draws):
            X = makers[name](seed + 100)
            rows.append((silhouette_score(X, kmeans(X, k)), random_baseline(X, k).max(), random_baseline(X, k, aligned=False).max()))
        score, limit, plain = np.array(rows).T
        out[name] = {"k": k, "silhouette": round(float(score.mean()), 4), "baseline": round(float(limit.mean()), 4), "above_baseline": f"{np.sum(score > limit)} of {draws}",
                     "plain_box_baseline": round(float(plain.mean()), 4), "above_plain_box": f"{np.sum(score > plain)} of {draws}"}
    return out


def moons_split(seed: int = 0) -> dict:
    """Two moons: the k-means split against the two true moons, point by point."""
    X, y = make_moons(300, noise=0.05, random_state=seed)
    halves = kmeans(X, 2)
    joined = DBSCAN(eps=0.2, min_samples=5).fit_predict(X)
    values = silhouette_samples(X, y)
    return {"kmeans": {"silhouette": round(float(silhouette_score(X, halves)), 4), "davies_bouldin": round(float(davies_bouldin_score(X, halves)), 4), "ari": round(float(adjusted_rand_score(y, halves)), 4)},
            "dbscan": {"clusters": len(set(joined.tolist())), "silhouette": round(float(silhouette_score(X, joined)), 4), "davies_bouldin": round(float(davies_bouldin_score(X, joined)), 4),
                       "ari": round(float(adjusted_rand_score(y, joined)), 4), "negative_points": int(np.sum(values < 0)), "points": len(X)}}


def scaling() -> dict:
    """The same wines with raw and standardised columns."""
    wine = load_wine()
    out = {}
    for name, X in (("raw", wine.data), ("standardised", StandardScaler().fit_transform(wine.data))):
        out[name] = {}
        for k in (2, 3, 4):
            labels = kmeans(X, k)
            out[name][str(k)] = {"silhouette": round(float(silhouette_score(X, labels)), 4), "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
                                 "ari": round(float(adjusted_rand_score(wine.target, labels)), 4)}
    return out


def iris() -> dict:
    data = load_iris()
    out = {str(k): {"silhouette": round(float(silhouette_score(data.data, kmeans(data.data, k))), 4), "ari": round(float(adjusted_rand_score(data.target, kmeans(data.data, k))), 4)} for k in (2, 3, 4)}
    out["true species"] = {"silhouette": round(float(silhouette_score(data.data, data.target)), 4), "ari": 1.0}
    return out


def digits(seeds: int = 10, ks=range(6, 21)) -> dict:
    """Best k by five scores for ten k-means seeds."""
    X, y = load_digits(return_X_y=True)
    picks = {name: Counter() for name in ("silhouette", "davies_bouldin", "ari", "nmi", "ami")}
    for seed in range(seeds):
        labels = {k: kmeans(X, k, seed) for k in ks}
        picks["silhouette"][max(ks, key=lambda k: silhouette_score(X, labels[k]))] += 1
        picks["davies_bouldin"][min(ks, key=lambda k: davies_bouldin_score(X, labels[k]))] += 1
        for name, score in (("ari", adjusted_rand_score), ("nmi", normalized_mutual_info_score), ("ami", adjusted_mutual_info_score)):
            picks[name][max(ks, key=lambda k: score(y, labels[k]))] += 1
    return {"picks": {n: {str(k): v for k, v in sorted(c.items())} for n, c in picks.items()}, "silhouette_of_true_digits": round(float(silhouette_score(X, y)), 4)}


def noise_label(draws: int = 20) -> dict:
    """scikit-learn's silhouette treats DBSCAN's label -1 as one more cluster."""
    rows = []
    for seed in range(draws):
        X, _ = make_blobs(300, centers=[[-6, 0], [0, 0], [6, 0]], cluster_std=0.8, random_state=seed)
        X = np.vstack([X, np.random.default_rng(seed).uniform([-9, -6], [9, 6], (30, 2))])
        labels = DBSCAN(eps=0.7, min_samples=8).fit_predict(X)
        real = labels >= 0
        rows.append((len(set(labels[real].tolist())), np.sum(~real), silhouette_score(X, labels), silhouette_score(X[real], labels[real])))
    return dict(zip(("clusters", "noise_points", "silhouette_with_noise_as_cluster", "silhouette_without_noise"), (round(float(v), 4) for v in np.mean(rows, axis=0))))


def chance(draws: int = 500, ks=(2, 5, 10, 20, 50)) -> dict:
    """Random labels for 100 rows in two true groups."""
    rng = np.random.default_rng(0)
    truth = np.repeat([0, 1], 50)
    names = ("rand", "ari", "nmi", "ami")
    out = {}
    for k in ks:
        rows = [[f(truth, labels) for f in (rand_score, adjusted_rand_score, normalized_mutual_info_score, adjusted_mutual_info_score)] for labels in (rng.integers(0, k, len(truth)) for _ in range(draws))]
        out[str(k)] = {n: round(float(v), 3) + 0.0 for n, v in zip(names, np.mean(rows, axis=0))}
    return out


def kinds_of_error() -> dict:
    """1,000 customers: one group of 900 and two of 50. Lose a small group, or split the large one."""
    truth = np.r_[np.zeros(900), np.ones(50), np.full(50, 2)].astype(int)
    cases = {"a small group merged into the large one": np.r_[np.zeros(950), np.ones(50)].astype(int),
             "the large group cut in half": np.r_[np.arange(900) % 2, np.full(50, 2), np.full(50, 3)].astype(int),
             "everything in one cluster": np.zeros(1000, int)}
    return {n: {"ari": round(float(adjusted_rand_score(truth, v)), 4) + 0.0, "ami": round(float(adjusted_mutual_info_score(truth, v)), 4) + 0.0,
                "purity": round(sum(int(np.bincount(truth[v == c]).max()) for c in np.unique(v)) / len(truth), 4)} for n, v in cases.items()}


def uneven_groups(draws: int = 20) -> dict:
    """One large and two small groups: the true grouping against what k-means finds."""
    rows = []
    for seed in range(draws):
        X, y = uneven(seed)
        two, three = kmeans(X, 2), kmeans(X, 3)
        rows.append((silhouette_score(X, y), silhouette_score(X, two), silhouette_score(X, three), adjusted_rand_score(y, three)))
    return dict(zip(("silhouette_of_true_groups", "silhouette_kmeans_2", "silhouette_kmeans_3", "ari_kmeans_3"), (round(float(v), 4) for v in np.mean(rows, axis=0))))


def per_point(seed: int = 0) -> dict:
    """The average hides which clusters are weak."""
    X, _ = uneven(seed)
    labels = kmeans(X, 3)
    values = silhouette_samples(X, labels)
    return {"mean": round(float(values.mean()), 4), "clusters": [{"size": int(np.sum(labels == c)), "silhouette": round(float(values[labels == c].mean()), 4), "negative": int(np.sum(values[labels == c] < 0))} for c in np.argsort(-np.bincount(labels))]}


def sampling(rows: int = 20000, sample: int = 1000, draws: int = 50) -> dict:
    X, _ = make_blobs(rows, centers=FIVE, cluster_std=0.6, random_state=0)
    labels = kmeans(X, 5)
    start = time.perf_counter()
    full = silhouette_score(X, labels)
    middle = time.perf_counter()
    tries = [silhouette_score(X, labels, sample_size=sample, random_state=i) for i in range(draws)]
    end = time.perf_counter()
    print(f"timing (varies): full {middle - start:.2f} s, sample {(end - middle) / draws:.3f} s", flush=True)
    return {"rows": rows, "sample": sample, "full": round(float(full), 4), "lowest_of_50": round(min(tries), 4), "highest_of_50": round(max(tries), 4)}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    out = {"choosing_k": choosing_k(), "against_baseline": against_baseline(), "moons": moons_split(), "wine_scaling": scaling(), "iris": iris(), "digits": digits(), "noise_label": noise_label(),
           "chance": chance(), "kinds_of_error": kinds_of_error(), "uneven_groups": uneven_groups(), "per_point": per_point(), "sampling": sampling()}
    (RESULTS / "metrics_in_use.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for part, section in out.items():
        print(f"== {part}")
        for key, value in section.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
