"""UL07 measurements: SUP04 agreement, perplexity grid, seeds, labels, distances and cluster sizes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, silhouette_score

import tsne_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"
PERPLEXITIES = [5, 10, 15, 20, 30, 40, 50]
SEEDS = [0, 1, 2]


def stats(values) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    X, y = lab.digits()
    n, d = X.shape
    D_X = pairwise_distances(X)
    Z0, _kl0 = lab.fit_tsne(X)
    score0 = lab.map_scores(Z0, X, y)
    D_Z0 = pairwise_distances(Z0)
    pca2 = PCA(n_components=2, svd_solver="full", random_state=0).fit_transform(X)
    D_P = pairwise_distances(pca2)
    pca_scores = lab.map_scores(pca2, X, y)
    raw = {"one_nn": lab.knn_loo(X, y, 1), "five_nn": lab.knn_loo(X, y, 5), "silhouette": float(silhouette_score(X, y))}

    # digits class geometry
    rows = lab.class_geometry(Z0, y)
    for row in rows:
        digit = row["digit"]
        xc = X[y == digit]
        row["spread64"] = round(float(np.mean(np.linalg.norm(xc - xc.mean(axis=0), axis=1))), 2)
    counts = [row["count"] for row in rows]
    areas = [row["area2"] for row in rows]
    spreads2 = [row["spread2"] for row in rows]
    spreads64 = [row["spread64"] for row in rows]
    area_ratio = max(areas) / min(areas)
    count_ratio = max(counts) / min(counts)
    geom = {
        "rows": [{"digit": r["digit"], "count": r["count"], "spread64": r["spread64"], "spread2": round(r["spread2"], 2), "area2": round(r["area2"], 1)} for r in rows],
        "area_ratio": round(area_ratio, 2),
        "count_ratio": round(count_ratio, 2),
        "area_vs_count_spearman": round(float(spearmanr(counts, areas).statistic), 4),
        "area_vs_spread64_spearman": round(float(spearmanr(spreads64, areas).statistic), 4),
        "spread_rank_spearman": round(float(spearmanr(spreads64, spreads2).statistic), 4),
    }

    # between-class centroid distances and global distance ranks
    dcx = lab.centroid_distances(X, y)
    dcz = lab.centroid_distances(Z0, y)
    dcp = lab.centroid_distances(pca2, y)
    upper = np.triu_indices(10, 1)
    pairs = []
    for a, b in zip(*upper):
        pairs.append({"a": int(a), "b": int(b), "d64": round(float(dcx[a, b]), 2), "d2": round(float(dcz[a, b]), 2), "d_pca2": round(float(dcp[a, b]), 2)})
    largest64 = max(pairs, key=lambda row: row["d64"])
    farthest2 = max(pairs, key=lambda row: row["d2"])
    for row in (largest64, farthest2):
        row["rank64"] = sum(1 for other in pairs if other["d64"] > row["d64"])
        row["rank2"] = sum(1 for other in pairs if other["d2"] > row["d2"])
    distances = {
        "global_spearman": round(lab.global_rank_correlation(D_X, D_Z0), 4),
        "global_spearman_pca2": round(lab.global_rank_correlation(D_X, D_P), 4),
        "centroid_spearman": round(float(spearmanr([row["d64"] for row in pairs], [row["d2"] for row in pairs]).statistic), 4),
        "centroid_spearman_pca2": round(float(spearmanr([row["d64"] for row in pairs], [row["d_pca2"] for row in pairs]).statistic), 4),
        "largest64": largest64,
        "farthest2": farthest2,
        "pairs": pairs,
    }

    # perplexity grid across three seeds
    grid = []
    for perplexity in PERPLEXITIES:
        rows_p = []
        for seed in SEEDS:
            Z, kl = lab.fit_tsne(X, perplexity=perplexity, seed=seed)
            scores = lab.map_scores(Z, X, y)
            rows_p.append({"seed": seed, "trust": round(scores["trust"], 4), "continuity": round(scores["continuity"], 4), "kl": round(kl, 4), "one_nn": round(scores["one_nn"], 4), "five_nn": round(scores["five_nn"], 4), "silhouette": round(scores["silhouette"], 4)})
        summary = {key: stats([row[key] for row in rows_p]) for key in ("trust", "continuity", "kl", "one_nn", "five_nn", "silhouette")}
        grid.append({"perplexity": perplexity, "rows": rows_p, "summary": summary})
        print("perp", perplexity, summary["trust"], summary["continuity"], summary["kl"], summary["one_nn"], summary["five_nn"])

    # same seed, PCA init, ten seeds
    seed_rows = [{"seed": 0, "trust": round(score0["trust"], 4), "continuity": round(score0["continuity"], 4)}]
    max_coord_diff = 0.0
    for seed in range(1, 10):
        Z, _ = lab.fit_tsne(X, perplexity=30, seed=seed)
        diff = float(np.max(np.abs(Z - Z0)))
        max_coord_diff = max(max_coord_diff, diff)
        scores = lab.map_scores(Z, X, y)
        seed_rows.append({"seed": seed, "trust": round(scores["trust"], 4), "continuity": round(scores["continuity"], 4)})
    seed_stability = {"init": "pca", "seeds": 10, "rows": seed_rows, "max_coordinate_diff": round(max_coord_diff, 4)}

    # random init, three seeds
    random_rows = []
    for seed in SEEDS:
        Z, _ = lab.fit_tsne(X, perplexity=30, seed=seed, init="random")
        scores = lab.map_scores(Z, X, y)
        random_rows.append({"seed": seed, "trust": round(scores["trust"], 4), "continuity": round(scores["continuity"], 4)})

    # controlled artificial clusters: 300, 120 and 50 points with different spreads
    rng = np.random.default_rng(0)
    A = rng.normal(loc=np.zeros(10), scale=1.0, size=(300, 10))
    B = rng.normal(loc=np.r_[6.0, np.zeros(9)], scale=1.0, size=(120, 10))
    C = rng.normal(loc=np.r_[0.0, 6.0, np.zeros(8)], scale=2.0, size=(50, 10))
    S = np.vstack([A, B, C])
    sy = np.array([0] * 300 + [1] * 120 + [2] * 50)
    SZ, _ = lab.fit_tsne(S, perplexity=30, seed=0)
    synthetic_rows = []
    for cluster in range(3):
        pts = SZ[sy == cluster]
        orig = S[sy == cluster]
        synthetic_rows.append({"cluster": cluster, "n": int((sy == cluster).sum()), "orig_spread": round(float(np.mean(np.linalg.norm(orig - orig.mean(axis=0), axis=1))), 2), "spread2": round(float(np.mean(np.linalg.norm(pts - pts.mean(axis=0), axis=1))), 2), "area2": round(float(ConvexHull(pts).volume), 1)})

    payload = {
        "settings": {"rows": n, "features": d, "classes": int(np.unique(y).size), "perplexity": 30, "seeds": SEEDS, "grid_perplexities": PERPLEXITIES, "init": "pca", "learning_rate": "auto", "method": "barnes_hut", "n_components": 2, "k_trust": 10},
        "digits": {"counts": counts, "count_min": min(counts), "count_max": max(counts), "total": n},
        "sup04": {"trust": round(score0["trust"], 4), "continuity": round(score0["continuity"], 4), "pca_trust": round(pca_scores["trust"], 4), "pca_continuity": round(pca_scores["continuity"], 4)},
        "label_metrics": {"tsne": {"trust": round(score0["trust"], 4), "continuity": round(score0["continuity"], 4), "one_nn": round(score0["one_nn"], 4), "five_nn": round(score0["five_nn"], 4), "silhouette": round(score0["silhouette"], 4)}, "pca2": {"trust": round(pca_scores["trust"], 4), "continuity": round(pca_scores["continuity"], 4), "one_nn": round(pca_scores["one_nn"], 4), "five_nn": round(pca_scores["five_nn"], 4), "silhouette": round(pca_scores["silhouette"], 4)}, "raw": {"one_nn": round(raw["one_nn"], 4), "five_nn": round(raw["five_nn"], 4), "silhouette": round(raw["silhouette"], 4)}},
        "perplexity": {"rows": grid},
        "seed_stability": seed_stability,
        "random_init": {"rows": random_rows},
        "geometry": geom,
        "distances": distances,
        "synthetic": {"settings": {"n": [300, 120, 50], "spread": [1.0, 1.0, 2.0], "dimensions": 10, "perplexity": 30, "seed": 0}, "rows": synthetic_rows},
        "scatter": {"tsne": [[round(float(v), 2) for v in row] for row in Z0], "pca": [[round(float(v), 2) for v in row] for row in pca2], "labels": [int(v) for v in y]},
    }
    (RESULTS / "tsne.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("scores", payload["label_metrics"])
    print("seed stability", seed_stability["max_coordinate_diff"], seed_rows[:2])
    print("random", random_rows)
    print("geometry", geom["area_ratio"], geom["count_ratio"], geom["area_vs_count_spearman"], geom["area_vs_spread64_spearman"], geom["spread_rank_spearman"])
    print("distances", {k: v for k, v in distances.items() if k != "pairs"})
    print("synthetic", synthetic_rows)


if __name__ == "__main__":
    main()
