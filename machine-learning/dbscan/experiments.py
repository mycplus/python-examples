"""UL04 measurements: k-distance knee, DBSCAN, k-means and HDBSCAN on moons and circles."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN as SKDBSCAN
from sklearn.cluster import HDBSCAN, KMeans

import dbscan_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"
MIN_SAMPLES = 8
K = 8
SEEDS = list(range(10))


def stats(values):
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}


def main() -> None:
    warnings.filterwarnings("ignore")
    payload = {"settings": {"n": 300, "noise": 0.05, "factor": 0.5, "min_samples": MIN_SAMPLES, "k": K, "min_cluster_size": 20, "kmeans_k": 2, "seeds": SEEDS, "ari_with_noise": True}, "datasets": {}}
    for name in ("moons", "circles"):
        X0, y0 = lab.DATA[name](0)
        knee = lab.k_distance(X0, K)
        eps = knee["eps"]
        knee5 = lab.k_distance(X0, 5)
        own5 = lab.dbscan(X0, knee5["eps"], 5)
        own0 = lab.dbscan(X0, eps, MIN_SAMPLES)
        sk0 = SKDBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X0)
        km0 = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X0)
        hdb0 = HDBSCAN(min_cluster_size=20, min_samples=MIN_SAMPLES, copy=True).fit_predict(X0)
        seed0 = {"eps": round(eps, 4), "dbscan": lab.summarize(own0["labels"], y0), "kmeans": lab.summarize(km0, y0), "hdbscan": lab.summarize(hdb0, y0), "core": own0["core_count"], "border": own0["border_count"], "noise": own0["noise_count"], "labels_equal_sklearn": bool(np.array_equal(own0["labels"], sk0)), "sklearn_ari": round(float(lab.adjusted_rand_score(y0, sk0)), 4)}

        rows = []
        for seed in SEEDS:
            X, y = lab.DATA[name](seed)
            own = lab.dbscan(X, eps, MIN_SAMPLES)
            sk = SKDBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X)
            km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
            hdb = HDBSCAN(min_cluster_size=20, min_samples=MIN_SAMPLES, copy=True).fit_predict(X)
            rows.append({"seed": seed, "dbscan_ari": round(float(lab.adjusted_rand_score(y, own["labels"])), 4), "kmeans_ari": round(float(lab.adjusted_rand_score(y, km)), 4), "hdbscan_ari": round(float(lab.adjusted_rand_score(y, hdb)), 4), "dbscan_noise": own["noise_count"], "dbscan_clusters": own["clusters"], "hdbscan_noise": int((hdb == -1).sum()), "hdbscan_clusters": len(set(hdb.tolist()) - {-1}), "sklearn_agreement": round(float(lab.adjusted_rand_score(own["labels"], sk)), 4)})
        ten = {key: stats([row[key] for row in rows]) for key in ("dbscan_ari", "kmeans_ari", "hdbscan_ari", "dbscan_noise", "dbscan_clusters", "hdbscan_noise", "hdbscan_clusters", "sklearn_agreement")}

        min_rows = []
        for ms in (4, 5, 6, 8, 10, 12):
            own = lab.dbscan(X0, eps, ms)
            min_rows.append({"min_samples": ms, **lab.summarize(own["labels"], y0)})

        eps_rows = []
        for e in (0.1, 0.14, 0.15, 0.18, 0.2, 0.22, 0.25, 0.3):
            own = lab.dbscan(X0, e, MIN_SAMPLES)
            eps_rows.append({"eps": e, **lab.summarize(own["labels"], y0)})

        payload["datasets"][name] = {
            "knee": {"eps": round(eps, 4), "knee_index": knee["knee_index"], "k": K, "sorted_distances": knee["sorted_distances"]},
            "knee_k5": {"eps": round(knee5["eps"], 4), "knee_index": knee5["knee_index"], "k": 5, "min_samples": 5, **lab.summarize(own5["labels"], y0)},
            "seed0": seed0,
            "runs": rows,
            "ten_seed": ten,
            "min_samples_rows": min_rows,
            "eps_rows": eps_rows,
            "scatter": {"x": [[round(float(v), 3) for v in row] for row in X0], "truth": [int(v) for v in y0], "dbscan": [int(v) for v in own0["labels"]], "kmeans": [int(v) for v in km0]},
        }
        print(name, "eps", round(eps, 4), "seed0", seed0)
        print("  ten", ten)
        print("  min_samples", [(r["min_samples"], r["ari"], r["noise"], r["clusters"]) for r in min_rows])
        print("  eps", [(r["eps"], r["ari"], r["noise"], r["clusters"]) for r in eps_rows])

    payload["datasets"]["moons"]["optics_note"] = "OPTICS orders points by reachability and supports cluster extraction at several density levels; it is covered here as the related method, not benchmarked."
    (RESULTS / "dbscan.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote dbscan.json")


if __name__ == "__main__":
    main()
