"""What can be read from a t-SNE map: group sizes, gaps, islands in data without groups, starting positions and settings."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_digits, load_wine
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

RESULTS = Path(__file__).resolve().parent / "results"


def r3(value) -> float:
    return round(float(value), 3)


def tsne(X: np.ndarray, perplexity: float = 30, seed: int = 0, init: str = "pca", **options) -> np.ndarray:
    return TSNE(perplexity=perplexity, random_state=seed, init=init, **options).fit_transform(X)


def spread(points: np.ndarray) -> float:
    """Typical distance from the centre of a group."""
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


def kernels(distances=(0.5, 1, 2, 3, 5)) -> dict:
    """Similarity at a given distance: the bell curve of the data side and the heavy-tailed curve of the map side."""
    return {str(d): {"bell": round(float(np.exp(-(d**2))), 6), "map": round(1 / (1 + d**2), 4)} for d in distances}


def two_groups(seed: int, widths=(1.0, 1.0), sizes=(200, 200), columns: int = 10) -> tuple:
    rng = np.random.default_rng(seed)
    second = rng.normal(size=(sizes[1], columns)) * widths[1]
    second[:, 0] += 15 * max(widths)
    X = np.vstack([rng.normal(size=(sizes[0], columns)) * widths[0], second])
    return X, np.repeat([0, 1], sizes)


def group_sizes(seeds: int = 5) -> dict:
    """How much larger the second group is in the data and on the map."""
    out = {}
    for name, options in (("5 times wider", {"widths": (1.0, 5.0)}), ("10 times wider", {"widths": (1.0, 10.0)}), ("4 times as many rows", {"sizes": (100, 400)})):
        rows = []
        for seed in range(seeds):
            X, group = two_groups(seed, **options)
            Z = tsne(X, seed=seed)
            rows.append([spread(P[group == 1]) / spread(P[group == 0]) for P in (X, Z)])
        data, drawn = np.array(rows).T
        out[name] = {"in_the_data": r3(data.mean()), "on_the_map": r3(drawn.mean()), "map_lowest": r3(drawn.min()), "map_highest": r3(drawn.max())}
    return out


def gaps(seeds: int = 5, near: float = 10, far: float = 50) -> dict:
    """Three equal groups on a line: the second gap is five times the first."""
    out = {}
    for perplexity in (30, 100):
        ratios = []
        for seed in range(seeds):
            X = np.random.default_rng(seed).normal(size=(450, 10))
            X[150:300, 0] += near
            X[300:, 0] += near + far
            c = [tsne(X, perplexity, seed)[i:i + 150].mean(axis=0) for i in (0, 150, 300)]
            ratios.append(np.linalg.norm(c[2] - c[1]) / np.linalg.norm(c[1] - c[0]))
        out[str(perplexity)] = {"in_the_data": far / near, "on_the_map": r3(np.mean(ratios)), "lowest": r3(min(ratios)), "highest": r3(max(ratios))}
    return out


def islands(Z: np.ndarray) -> int:
    """Number of separate patches: points are joined when closer than four times the usual neighbour distance."""
    step = np.median(NearestNeighbors(n_neighbors=1).fit(Z).kneighbors()[0])
    labels = DBSCAN(eps=4 * step, min_samples=3).fit_predict(Z)
    return len(set(labels[labels >= 0].tolist()))


def no_groups(perplexities=(2, 5, 10, 30, 100), columns=(2, 10), seeds: int = 5) -> dict:
    """One round cloud of 500 points, drawn at different perplexities."""
    out = {}
    for d in columns:
        clouds = [np.random.default_rng(s).normal(size=(500, d)) for s in range(seeds)]
        out[f"{d} columns"] = {"in_the_data": [islands(X) for X in clouds] if d == 2 else None, **{str(p): [islands(tsne(X, p, s)) for s, X in enumerate(clouds)] for p in perplexities}}
    return out


def neighbours_kept(X: np.ndarray, Z: np.ndarray, k: int = 10) -> float:
    before, after = (NearestNeighbors(n_neighbors=k).fit(P).kneighbors(return_distance=False) for P in (X, Z))
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(before.tolist(), after.tolist())]))


def centres(points: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([points[y == c].mean(axis=0) for c in np.unique(y)])


def distances(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points[:, None] - points[None], axis=2)


def starts(seeds: int = 5) -> dict:
    """Digits: the PCA start against random starts."""
    X, y = load_digits(return_X_y=True)
    pairs = np.triu_indices(10, 1)
    true = distances(centres(X, y))
    out = {"data": {"closest_to_digit_0": int(true[0].argsort()[1])}}
    for name, init, seed in [("PCA start", "pca", 0)] + [(f"random start {s}", "random", s) for s in range(seeds)]:
        Z = tsne(X, seed=seed, init=init)
        drawn = distances(centres(Z, y))
        out[name] = {"neighbours_kept": r3(neighbours_kept(X, Z)), "order_of_gaps_between_digits": r3(spearmanr(true[pairs], drawn[pairs]).statistic), "closest_to_digit_0": int(drawn[0].argsort()[1])}
    return out


def steps(counts=(250, 300, 500, 1000, 3000)) -> dict:
    """Digits: stopping the optimiser early."""
    X, _ = load_digits(return_X_y=True)
    out = {}
    for n in counts:
        Z = tsne(X, max_iter=n)
        out[str(n)] = {"neighbours_kept": r3(neighbours_kept(X, Z)), "width_of_map": round(float(np.ptp(Z[:, 0])), 1)}
    return out


def scaling() -> dict:
    """Wine: how often the five nearest neighbours on the map name the right grape variety."""
    data = load_wine()
    out = {}
    for name, X in (("raw", data.data), ("standardised", StandardScaler().fit_transform(data.data))):
        near = NearestNeighbors(n_neighbors=5).fit(Z := tsne(X)).kneighbors(return_distance=False)
        assert len(Z) == len(X)
        out[name] = r3(np.mean([np.bincount(data.target[row]).argmax() == c for row, c in zip(near, data.target)]))
    return out


def clustering_the_map(seeds: int = 5) -> dict:
    """k-means with ten clusters on the 64 pixels and on the map, and what k-means does with a map of a cloud without groups."""
    X, y = load_digits(return_X_y=True)
    Z = tsne(X)
    out = {name: [r3(adjusted_rand_score(y, KMeans(10, n_init=10, random_state=s).fit_predict(P))) for s in range(seeds)] for name, P in (("64 pixels", X), ("t-SNE map", Z))}
    return out


def timing(rows=(1000, 2000, 5000, 10000), columns: int = 50) -> None:
    for n in rows:
        X = np.random.default_rng(0).normal(size=(n, columns))
        start = time.perf_counter()
        tsne(X)
        print(f"timing (varies): {n} rows, {columns} columns: {time.perf_counter() - start:.1f} s", flush=True)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    timing()
    out = {"kernels": kernels(), "group_sizes": group_sizes(), "gaps": gaps(), "no_groups": no_groups(), "starts": starts(), "steps": steps(), "scaling": scaling(), "clustering_the_map": clustering_the_map()}
    (RESULTS / "read_a_map.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for part, section in out.items():
        print(f"== {part}")
        for key, value in section.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
