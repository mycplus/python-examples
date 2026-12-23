"""UL05 measurements: hand EM support, BIC, soft/hard vs k-means and 10-seed stability."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import gmm_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = list(range(10))


def stats(values) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "settings": {"n": 300, "d": 2, "k_true": 3, "k_range": [1, 2, 3, 4, 5, 6], "covariance": "full", "seed": 0, "seeds": SEEDS, "n_init": 5, "kmeans_n_init": 10, "uncertain_threshold": 0.9, "bic": "sklearn GaussianMixture.bic; -2 log L + p log n", "n_params_full": "6k - 1 for d = 2"},
        "datasets": {},
        "seeds": {},
        "scatter": {},
    }
    for name, label in (("sup03", "SUP03 blobs"), ("variable", "Variable-variance blobs")):
        X, y = lab.blobs(name)
        table = lab.bic_table(X, y)
        best_k = min(table, key=lambda r: r["bic"])["k"]
        model = lab.fit_gmm(X, best_k, seed=0)
        km = lab.kmeans_labels(X, 3, seed=0)
        stats_rows = lab.assignment_stats(model, X, y, km)
        hard = model.predict(X)
        covariance_rows = []
        for k in range(best_k):
            vals, vecs = np.linalg.eigh(model.covariances_[k])
            covariance_rows.append({"component": k, "covariance": [[round(float(v), 4) for v in row] for row in model.covariances_[k]], "eigenvalues": [round(float(v), 4) for v in vals], "eigenvectors": [[round(float(v), 3) for v in row] for row in vecs]})
        payload["datasets"][name] = {
            "label": label,
            "counts": [int((y == c).sum()) for c in range(3)],
            "bic_table": table,
            "best_k": best_k,
            "weights": [round(float(v), 4) for v in model.weights_],
            "means": [[round(float(v), 3) for v in row] for row in model.means_],
            "covariance_rows": covariance_rows,
            "assignment": stats_rows,
            "gmm_ari": round(float(lab.adjusted_rand_score(y, hard)), 4),
            "kmeans_ari": round(float(lab.adjusted_rand_score(y, km)), 4),
            "bic_best": round(float(model.bic(X)), 1),
            "n_params_best": lab.n_params(best_k, X.shape[1]),
        }
        payload["scatter"][name] = {
            "x": [[round(float(v), 3) for v in row] for row in X],
            "truth": [int(v) for v in y],
            "hard": [int(v) for v in hard],
            "kmeans": [int(v) for v in km],
            "proba": [[round(float(v), 4) for v in row] for row in model.predict_proba(X)],
            "uncertain": [int(i) for i in np.flatnonzero(model.predict_proba(X).max(axis=1) < 0.9)],
        }

        rows = []
        for seed in SEEDS:
            fits = [(k, lab.fit_gmm(X, k, seed=seed)) for k in range(1, 7)]
            k, g = min(fits, key=lambda pair: pair[1].bic(X))
            rows.append({
                "seed": seed,
                "best_k": k,
                "bic": round(float(g.bic(X)), 1),
                "gmm_ari": round(float(lab.adjusted_rand_score(y, g.predict(X))), 4),
                "kmeans_ari": round(float(lab.adjusted_rand_score(y, lab.kmeans_labels(X, 3, seed=seed))), 4),
                "uncertain": int((g.predict_proba(X).max(axis=1) < 0.9).sum()),
            })
        payload["seeds"][name] = {
            "rows": rows,
            "best_k_values": [r["best_k"] for r in rows],
            "summary": {key: stats([r[key] for r in rows]) for key in ("bic", "gmm_ari", "kmeans_ari", "uncertain")},
        }
        print("===", name, "best", best_k, "gmm", payload["datasets"][name]["gmm_ari"], "km", payload["datasets"][name]["kmeans_ari"])
        print("  table", [(r["k"], r["bic"], r["ari"]) for r in table])
        print("  assignment", stats_rows)
        print("  weights", payload["datasets"][name]["weights"], "means", payload["datasets"][name]["means"])
        print("  seeds", payload["seeds"][name]["summary"], payload["seeds"][name]["best_k_values"])

    (RESULTS / "gmm.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote gmm.json")


if __name__ == "__main__":
    main()
