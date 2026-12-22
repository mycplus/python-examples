"""UL03 measurements: linkage choice, dendrogram cuts, tree fit and 10-seed stability."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

import hier_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = list(range(10))


def stats(values) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "settings": {"n": 300, "noise": 0.05, "factor": 0.5, "k": 2, "seed": 0, "seeds": SEEDS, "metric": "euclidean", "methods": list(lab.METHODS), "cophenetic": "scipy.cluster.hierarchy.cophenet with pdist", "cut": "midpoint between the second-last and last merge heights"},
        "sup03": {},
        "shapes": {},
        "scatter": {},
    }
    for name in ("moons", "circles"):
        X, y = lab.data(name)
        shape = {"rows": {}, "kmeans": {}, "seeds": {}, "sklearn_agreement": {}}
        for method in lab.METHODS:
            Z = lab.tree(X, method)
            labels = lab.cut_labels(Z, 2)
            row = lab.summary(Z, X, y, labels)
            sk = lab.sklearn_labels(X, method, 2)
            row["sklearn_ari"] = round(float(lab.adjusted_rand_score(y, sk)), 4)
            row["labels_agree_sklearn"] = bool(lab.adjusted_rand_score(labels, sk) == 1.0)
            shape["rows"][method] = row
            shape["sklearn_agreement"][method] = {"ari": row["sklearn_ari"], "same_partition": row["labels_agree_sklearn"]}
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
        shape["kmeans"] = {"ari": round(float(lab.adjusted_rand_score(y, km)), 4), "silhouette": round(float(lab.silhouette_score(X, km)), 4)}
        payload["sup03"][name] = {"single_ari": shape["rows"]["single"]["ari"], "single_silhouette": shape["rows"]["single"]["silhouette"]}

        for method in lab.METHODS:
            rows = []
            for seed in SEEDS:
                Xs, ys = lab.data(name, seed)
                Zs = lab.tree(Xs, method)
                rows.append({"seed": seed, "ari": round(float(lab.adjusted_rand_score(ys, lab.cut_labels(Zs, 2))), 4), "cophenetic": round(float(lab.cophenet(Zs, lab.pdist(Xs))[0]), 4)})
            shape["seeds"][method] = {"rows": rows, "summary": {key: stats([r[key] for r in rows]) for key in ("ari", "cophenetic")}}
        payload["shapes"][name] = shape

        payload["scatter"][name] = {
            "x": [[round(float(v), 3) for v in row] for row in X],
            "truth": [int(v) for v in y],
            "single": [int(v) for v in lab.cut_labels(lab.tree(X, "single"), 2)],
            "complete": [int(v) for v in lab.cut_labels(lab.tree(X, "complete"), 2)],
            "average": [int(v) for v in lab.cut_labels(lab.tree(X, "average"), 2)],
            "ward": [int(v) for v in lab.cut_labels(lab.tree(X, "ward"), 2)],
        }
        print("===", name, "kmeans", shape["kmeans"])
        for method in lab.METHODS:
            print(" ", method, shape["rows"][method], "seed10", shape["seeds"][method]["summary"]["ari"])

    (RESULTS / "hier.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote hier.json")


if __name__ == "__main__":
    main()
