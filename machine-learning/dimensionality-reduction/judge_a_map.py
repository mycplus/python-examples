"""What do trustworthiness and continuity miss? Neighbours kept, distances, labels, moved islands, noise, seeds and k.

Digit labels are used only to score a finished map, never to make one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.cluster import HDBSCAN
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap, trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

RESULTS = Path(__file__).resolve().parent / "results"
K = 10


def nearest(points: np.ndarray, k: int = K) -> np.ndarray:
    return NearestNeighbors(n_neighbors=k).fit(points).kneighbors()[1]


def neighbours_kept(X: np.ndarray, Z: np.ndarray, k: int = K) -> np.ndarray:
    """For each point, the share of its k nearest neighbours in X that are also among its k nearest in Z."""
    return np.array([len(set(a) & set(b)) / k for a, b in zip(nearest(X, k), nearest(Z, k))])


def distance_agreement(X: np.ndarray, Z: np.ndarray) -> float:
    """Rank correlation between all pairwise distances before and after. A check on the global layout."""
    return float(spearmanr(pdist(X), pdist(Z)).statistic)


def scores(X: np.ndarray, Z: np.ndarray, y: np.ndarray | None = None) -> dict:
    out = {"trust": trustworthiness(X, Z, n_neighbors=K), "continuity": trustworthiness(Z, X, n_neighbors=K),
           "kept": neighbours_kept(X, Z).mean(), "distances": distance_agreement(X, Z)}
    if y is not None:
        out["label_accuracy"] = cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean()
    return {name: round(float(value), 4) for name, value in out.items()}


def tsne(X: np.ndarray, **options) -> np.ndarray:
    settings = {"init": "pca", "perplexity": 30, "random_state": 0, **options}
    return TSNE(**settings).fit_transform(X)


def mean_row(rows: list[dict]) -> dict:
    return {name: round(float(np.mean([r[name] for r in rows])), 4) for name in rows[0]}


def houses() -> dict:
    """Six houses on a road, and a map that swaps the third and the fourth. No two distances from a house are equal."""
    road = np.array([[0.0], [1.0], [3.0], [7.0], [12.0], [18.0]])
    drawn = np.array([[0.0], [1.0], [3.1], [2.3], [4.5], [6.0]])
    return {"nearest_on_road": (nearest(road, 1)[:, 0] + 1).tolist(), "nearest_on_map": (nearest(drawn, 1)[:, 0] + 1).tolist(),
            "trust": round(float(trustworthiness(road, drawn, n_neighbors=1)), 4),
            "continuity": round(float(trustworthiness(drawn, road, n_neighbors=1)), 4),
            "kept": round(float(neighbours_kept(road, drawn, 1).mean()), 4)}


def compare_methods(X: np.ndarray, y: np.ndarray, maps: dict, draws: int = 5) -> dict:
    out = {name: scores(X, Z, y) for name, Z in maps.items()}
    rng = np.random.default_rng(0)
    out["random projection"] = mean_row([scores(X, X @ rng.normal(size=(X.shape[1], 2)), y) for _ in range(draws)])
    out["random scatter"] = mean_row([scores(X, rng.normal(size=(len(X), 2)), y) for _ in range(draws)])
    out["all 64 pixels"] = {"label_accuracy": round(float(cross_val_score(KNeighborsClassifier(5), X, y, cv=5).mean()), 4)}
    return out


def islands(Z: np.ndarray) -> np.ndarray:
    """Split a map into its visible islands; loose points join the island of their nearest assigned neighbour."""
    found = HDBSCAN(min_cluster_size=30, copy=True).fit_predict(Z)
    return KNeighborsClassifier(1).fit(Z[found >= 0], found[found >= 0]).predict(Z)


def move_islands(Z: np.ndarray, group: np.ndarray, seed: int) -> np.ndarray:
    """Swap the places of the islands at random and turn each one, without touching its inside."""
    rng = np.random.default_rng(seed)
    centres = np.array([Z[group == g].mean(axis=0) for g in range(group.max() + 1)])
    places = 1.5 * centres[rng.permutation(len(centres))]
    moved = np.empty_like(Z)
    for g, centre in enumerate(centres):
        angle = rng.uniform(0, 2 * np.pi)
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        moved[group == g] = (Z[group == g] - centre) @ turn + places[g]
    return moved


def moved_islands(X: np.ndarray, y: np.ndarray, Z: np.ndarray, draws: int = 5) -> dict:
    group = islands(Z)
    return {"islands": int(group.max() + 1), "original": scores(X, Z, y),
            "moved": mean_row([scores(X, move_islands(Z, group, seed), y) for seed in range(draws)])}


def seeds(X: np.ndarray, y: np.ndarray, count: int = 5) -> dict:
    """Does the seed matter? With init='pca' every seed gives this map again; with init='random' the maps differ."""
    pca_maps = [tsne(X, random_state=s) for s in range(2)]
    rows = [scores(X, tsne(X, init="random", random_state=s), y) for s in range(count)]
    return {"pca_start_seeds_identical": bool(np.allclose(pca_maps[0], pca_maps[1], atol=1e-3)),
            "random_start": {name: [min(r[name] for r in rows), max(r[name] for r in rows)] for name in rows[0]}}


def perplexities(X: np.ndarray, y: np.ndarray, values=(5, 30, 100, 500)) -> dict:
    return {str(p): scores(X, tsne(X, perplexity=p), y) for p in values}


def pure_noise(n: int = 1797, columns: int = 64) -> dict:
    """Random numbers with no structure at all."""
    G = np.random.default_rng(0).normal(size=(n, columns))
    return {"PCA": scores(G, PCA(2, svd_solver="full").fit_transform(G)), "t-SNE": scores(G, tsne(G)),
            "random scatter": scores(G, np.random.default_rng(1).normal(size=(n, 2)))}


def by_dimensions(X: np.ndarray, y: np.ndarray, sizes=(2, 3, 5, 10, 20)) -> dict:
    out = {}
    for d in sizes:
        model = PCA(d, svd_solver="full").fit(X)
        out[str(d)] = {"variance": round(float(model.explained_variance_ratio_.sum()), 4), **scores(X, model.transform(X), y)}
    return out


def by_k(X: np.ndarray, maps: dict, ks=(1, 5, 10, 25, 50, 100, 200)) -> dict:
    out = {name: {str(k): {"trust": round(float(trustworthiness(X, Z, n_neighbors=k)), 4), "kept": round(float(neighbours_kept(X, Z, k).mean()), 4)} for k in ks}
           for name, Z in maps.items()}
    return out


def by_rows(X: np.ndarray, sizes=(200, 500, 1000, 1797)) -> dict:
    """The same method on fewer rows of the same data."""
    out = {}
    order = np.random.default_rng(0).permutation(len(X))
    for n in sizes:
        part = X[order[:n]]
        Z = PCA(2, svd_solver="full").fit_transform(part)
        out[str(n)] = {"trust": round(float(trustworthiness(part, Z, n_neighbors=K)), 4), "kept": round(float(neighbours_kept(part, Z).mean()), 4)}
    return out


def by_digit(X: np.ndarray, y: np.ndarray, Z: np.ndarray) -> dict:
    kept = neighbours_kept(X, Z)
    return {"by_digit": {str(d): round(float(kept[y == d].mean()), 4) for d in range(10)},
            "points_that_keep_fewer_than_3_of_10": int(np.sum(kept < 0.3))}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    X, y = load_digits(return_X_y=True)
    maps = {"PCA": PCA(2, svd_solver="full").fit_transform(X), "Isomap": Isomap(n_neighbors=10).fit_transform(X), "t-SNE": tsne(X)}
    out = {"houses": houses(), "methods": compare_methods(X, y, maps), "moved_islands": moved_islands(X, y, maps["t-SNE"]), "seeds": seeds(X, y),
           "perplexity": perplexities(X, y), "pure_noise": pure_noise(), "pca_dimensions": by_dimensions(X, y),
           "k": by_k(X, {"PCA": maps["PCA"], "t-SNE": maps["t-SNE"], "random scatter": np.random.default_rng(0).normal(size=(len(X), 2))}),
           "rows": by_rows(X), "tsne_by_digit": by_digit(X, y, maps["t-SNE"])}
    (RESULTS / "judge_a_map.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for part, section in out.items():
        print(f"== {part}")
        for key, value in section.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
