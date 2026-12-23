"""DBSCAN in use: how good is the k-distance knee, uneven density, stray points, no structure, extra columns, real data.

True groups are used only to score results. Run with --timing to measure run times as well.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS, KMeans
from sklearn.datasets import (
    load_digits,
    load_wine,
    make_blobs,
    make_circles,
    make_moons,
)
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import dbscan_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"
MIN_SAMPLES = 8


def shape(name: str, seed: int, n: int = 300):
    if name == "moons":
        return make_moons(n_samples=n, noise=0.05, random_state=seed)
    return make_circles(n_samples=n, noise=0.05, factor=0.5, random_state=seed)


def knee(X, min_samples: int = MIN_SAMPLES) -> float:
    return lab.k_distance(X, min_samples)["eps"]


def density(X, eps: float, min_samples: int = MIN_SAMPLES) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def hdbscan(X, min_cluster_size: int = 20, **options) -> np.ndarray:
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=MIN_SAMPLES, copy=True, **options).fit_predict(X)


def groups(labels) -> int:
    return len(set(np.asarray(labels).tolist()) - {-1})


def placed_correctly(truth, labels) -> float:
    """Share of points in the right cluster after matching clusters to groups one to one. Noise counts as wrong."""
    found = sorted(set(labels.tolist()) - {-1})
    if not found:
        return 0.0
    table = np.array([[np.sum((truth == t) & (labels == c)) for c in found] for t in np.unique(truth)])
    rows, columns = linear_sum_assignment(-table)
    return float(table[rows, columns].sum() / len(truth))


def knee_draws(draws: int = 100, factors=(0.9, 1.0, 1.1, 1.25, 1.5, 2.0), sizes=(300, 1500)) -> dict:
    """How often DBSCAN recovers the two shapes (ARI above 0.95) when eps is the knee, or a multiple of it."""
    out = {}
    for name in ("moons", "circles"):
        for n in sizes:
            good, aris, clusters, h_good, eps_values = {f: 0 for f in factors}, [], [], 0, []
            for seed in range(draws):
                X, y = shape(name, seed, n)
                eps = knee(X)
                eps_values.append(eps)
                for f in factors:
                    labels = density(X, f * eps)
                    ari = adjusted_rand_score(y, labels)
                    good[f] += ari > 0.95
                    if f == 1.0:
                        aris.append(ari)
                        clusters.append(groups(labels))
                h_good += adjusted_rand_score(y, hdbscan(X)) > 0.95
            out[f"{name} {n}"] = {
                "good_share_by_factor": {str(f): round(g / draws, 2) for f, g in good.items()},
                "knee_mean_ari": round(float(np.mean(aris)), 4), "knee_worst_ari": round(float(np.min(aris)), 4),
                "knee_mean_clusters": round(float(np.mean(clusters)), 2), "knee_eps_mean": round(float(np.mean(eps_values)), 4),
                "hdbscan_good_share": round(h_good / draws, 2)}
    return out


def knee_by_min_samples(draws: int = 100, values=(4, 8, 16)) -> dict:
    out = {}
    for name in ("moons", "circles"):
        out[name] = {}
        for m in values:
            good = 0
            for seed in range(draws):
                X, y = shape(name, seed)
                good += adjusted_rand_score(y, density(X, knee(X, m), m)) > 0.95
            out[name][str(m)] = round(good / draws, 2)
    return out


def sweep(name: str = "moons", seed: int = 0) -> dict:
    """What you can see without labels: clusters and noise as eps grows."""
    X, y = shape(name, seed)
    rows = []
    for eps in np.arange(0.05, 0.451, 0.01):
        labels = density(X, eps)
        rows.append({"eps": round(float(eps), 2), "clusters": groups(labels), "noise": int((labels == -1).sum()),
                     "ari": round(float(adjusted_rand_score(y, labels)), 4)})
    good = [r["eps"] for r in rows if r["ari"] > 0.95]
    return {"knee": round(knee(X), 4), "good_from": min(good), "good_to": max(good), "rows": rows}


def uneven_data(seed: int):
    return make_blobs([200, 200, 200], centers=[[0, 0], [1.1, 0], [9, 0]], cluster_std=[0.15, 0.15, 1.8], random_state=seed)


def uneven_density(draws: int = 20) -> dict:
    """Two tight groups close together and one spread-out group."""
    scores = {k: [] for k in ("DBSCAN, best eps by ARI", "DBSCAN, best eps by placement", "k-means, k = 3", "HDBSCAN", "OPTICS, min_samples 8", "OPTICS, min_samples 40")}
    for seed in range(draws):
        X, y = uneven_data(seed)
        tried = [density(X, eps) for eps in np.arange(0.03, 2.5, 0.03)]
        results = {
            "DBSCAN, best eps by ARI": max(tried, key=lambda labels: adjusted_rand_score(y, labels)),
            "DBSCAN, best eps by placement": max(tried, key=lambda labels: placed_correctly(y, labels)),
            "k-means, k = 3": KMeans(3, n_init=10, random_state=0).fit_predict(X),
            "HDBSCAN": hdbscan(X),
            "OPTICS, min_samples 8": OPTICS(min_samples=8, min_cluster_size=20).fit_predict(X),
            "OPTICS, min_samples 40": OPTICS(min_samples=40, min_cluster_size=60).fit_predict(X),
        }
        for method, labels in results.items():
            scores[method].append((adjusted_rand_score(y, labels), placed_correctly(y, labels), groups(labels), np.sum(labels == -1)))
    return {k: dict(zip(("ari", "placed", "clusters", "noise"), (round(float(v), 4) for v in np.mean(rows, axis=0)))) for k, rows in scores.items()}


def no_structure(draws: int = 50) -> dict:
    """Points spread evenly over a square, and one round cloud. Neither contains separate groups."""
    makers = {"even square, 300": lambda r: r.uniform(size=(300, 2)), "even square, 1000": lambda r: r.uniform(size=(1000, 2)),
              "one round cloud, 300": lambda r: r.normal(size=(300, 2))}
    out = {}
    for name, make in makers.items():
        rows = {"DBSCAN": [], "HDBSCAN": []}
        for seed in range(draws):
            X = make(np.random.default_rng(seed))
            for method, labels in (("DBSCAN", density(X, knee(X))), ("HDBSCAN", hdbscan(X))):
                rows[method].append((groups(labels), np.mean(labels == -1)))
        out[name] = {m: {"clusters": round(float(np.mean([r[0] for r in v])), 2), "noise_share": round(float(np.mean([r[1] for r in v])), 4)} for m, v in rows.items()}
    return out


def stray_data(seed: int):
    X, y = shape("moons", seed)
    stray = np.random.default_rng(seed).uniform([-1.6, -1.1], [2.6, 1.6], (30, 2))
    return np.vstack([X, stray]), np.r_[y, np.full(30, -1)]


def stray_points(draws: int = 100) -> dict:
    """30 points scattered at random over the moons. Does the noise label find them?"""
    rows = {"DBSCAN": [], "HDBSCAN": []}
    for seed in range(draws):
        X, y = stray_data(seed)
        for method, labels in (("DBSCAN", density(X, knee(X))), ("HDBSCAN", hdbscan(X))):
            flagged, stray = labels == -1, y == -1
            hit = np.sum(flagged & stray)
            rows[method].append((np.sum(flagged), hit / max(1, np.sum(flagged)), hit / 30, adjusted_rand_score(y[:300], labels[:300]) > 0.95))
    return {m: dict(zip(("flagged", "flagged_that_are_stray", "stray_found", "moons_recovered"), (round(float(v), 4) for v in np.mean(r, axis=0)))) for m, r in rows.items()}


def extra_columns(draws: int = 20, extra=(0, 1, 2, 5, 10)) -> dict:
    """Add columns of random noise (SD 0.3) to the moons."""
    out = {}
    for d in extra:
        rows = []
        for seed in range(draws):
            X, y = shape("moons", seed)
            X = np.hstack([X, np.random.default_rng(seed).normal(0, 0.3, (300, d))])
            best = max(adjusted_rand_score(y, density(X, eps)) for eps in np.arange(0.05, 3, 0.05))
            rows.append((best, adjusted_rand_score(y, hdbscan(X))))
        out[str(d)] = dict(zip(("dbscan_best_possible_ari", "hdbscan_ari"), (round(float(v), 4) for v in np.mean(rows, axis=0))))
    return out


def real_data() -> dict:
    out = {}
    for name, data, scale in (("wine", load_wine(), True), ("digits", load_digits(), False)):
        X, y = (StandardScaler().fit_transform(data.data) if scale else data.data), data.target
        kth = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X).kneighbors(X)[0][:, -1]
        candidates = [density(X, eps) for eps in np.quantile(kth, np.linspace(0.02, 0.99, 40))]
        found = {"k-means with the true k": KMeans(len(np.unique(y)), n_init=10, random_state=0).fit_predict(X),
                 "DBSCAN at the knee": density(X, knee(X)),
                 "DBSCAN, best eps": max(candidates, key=lambda labels: adjusted_rand_score(y, labels)), "HDBSCAN": hdbscan(X)}
        out[name] = {"rows": len(X), "columns": X.shape[1], "true_groups": len(np.unique(y)),
                     **{m: {"ari": round(float(adjusted_rand_score(y, labels)), 4), "clusters": groups(labels), "noise": int(np.sum(labels == -1))} for m, labels in found.items()}}
    return out


def row_order(draws: int = 200) -> dict:
    """Shuffle the rows of two touching clouds. Which labels change?"""
    core_same = noise_same = border_changed = 0
    for seed in range(draws):
        X, _ = make_blobs([150, 150], centers=[[0, 0], [2.2, 0]], cluster_std=0.5, random_state=seed)
        model = DBSCAN(eps=0.25, min_samples=8).fit(X)
        order = np.random.default_rng(seed).permutation(len(X))
        shuffled = np.empty(len(X), int)
        shuffled[order] = DBSCAN(eps=0.25, min_samples=8).fit_predict(X[order])
        core = model.core_sample_indices_
        core_same += adjusted_rand_score(model.labels_[core], shuffled[core]) == 1
        noise_same += np.array_equal(model.labels_ == -1, shuffled == -1)
        border_changed += adjusted_rand_score(model.labels_, shuffled) < 1
    return {"draws": draws, "core_grouping_same": int(core_same), "noise_same": int(noise_same), "some_border_point_changed": int(border_changed)}


def label_new_points(model: DBSCAN, X_new) -> np.ndarray:
    """Give each new point the label of the nearest core point, or -1 if none lies within eps."""
    core_labels = model.labels_[model.core_sample_indices_]
    distance, index = NearestNeighbors(n_neighbors=1).fit(model.components_).kneighbors(X_new)
    return np.where(distance[:, 0] <= model.eps, core_labels[index[:, 0]], -1)


def new_points(draws: int = 20) -> dict:
    placed, noise = [], []
    for seed in range(draws):
        X, _ = shape("moons", seed)
        model = DBSCAN(eps=1.25 * knee(X), min_samples=MIN_SAMPLES).fit(X)
        X_new, y_new = shape("moons", seed + 1000)
        labels = label_new_points(model, X_new)
        placed.append(placed_correctly(y_new, labels))
        noise.append(np.mean(labels == -1))
    return {"placed_correctly": round(float(np.mean(placed)), 4), "noise_share": round(float(np.mean(noise)), 4)}


def timing(sizes=(2000, 10000, 40000), repeats: int = 3) -> None:
    lines = ["Seconds, best of 3, moons with noise 0.05; DBSCAN eps 0.1 and min_samples 8"]
    for n in sizes:
        X, _ = shape("moons", 0, n)
        methods = {"k-means": lambda X=X: KMeans(2, n_init=10, random_state=0).fit(X), "DBSCAN": lambda X=X: DBSCAN(eps=0.1, min_samples=8).fit(X),
                   "HDBSCAN": lambda X=X: hdbscan(X)}
        if n <= 10000:
            methods["OPTICS"] = lambda X=X: OPTICS(min_samples=8).fit(X)
        for name, run in methods.items():
            best = min(_clock(run) for _ in range(repeats))
            lines.append(f"{n:>6} {name:<8} {best:.2f}")
    text = "\n".join(lines) + "\n"
    (RESULTS / "timing.txt").write_text(text, encoding="utf-8")
    print(text)


def _clock(run) -> float:
    start = time.perf_counter()
    run()
    return time.perf_counter() - start


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    if "--timing" in sys.argv:
        timing()
        return
    out = {"knee_draws": knee_draws(), "knee_by_min_samples": knee_by_min_samples(), "sweep_moons": sweep("moons"), "sweep_circles": sweep("circles"),
           "uneven_density": uneven_density(), "no_structure": no_structure(), "stray_points": stray_points(), "extra_columns": extra_columns(),
           "real_data": real_data(), "row_order": row_order(), "new_points": new_points()}
    (RESULTS / "dbscan_in_use.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for part, section in out.items():
        print(f"== {part}")
        for key, value in section.items():
            if key != "rows" or isinstance(value, int):
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
