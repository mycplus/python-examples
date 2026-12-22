"""Hand check: five points on a line, four linkage rules and the k = 2 cut."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

from hier_lab import METHODS

RESULTS = Path(__file__).resolve().parent / "results"
POINTS = [0.0, 1.0, 2.0, 4.0, 7.0]


def main() -> None:
    X = np.array(POINTS, dtype=float)[:, None]
    rows = []
    for method in METHODS:
        Z = linkage(X, method=method, metric="euclidean")
        heights = [round(float(v), 4) for v in Z[:, 2]]
        labels = fcluster(Z, 2, criterion="maxclust")
        groups = {}
        for point, label in zip(POINTS, labels):
            groups.setdefault(int(label), []).append(point)
        cut = (float(Z[-2, 2]) + float(Z[-1, 2])) / 2.0
        cut_labels = fcluster(Z, cut, criterion="distance")
        cut_groups = {}
        for point, label in zip(POINTS, cut_labels):
            cut_groups.setdefault(int(label), []).append(point)
        rows.append({
            "method": method,
            "merge_heights": heights,
            "clusters": sorted(sorted(v) for v in groups.values()),
            "cut": round(cut, 4),
            "cut_clusters": sorted(sorted(v) for v in cut_groups.values()),
            "cut_cluster_count": len(set(cut_labels.tolist())),
        })
    payload = {
        "points": POINTS,
        "distance_matrix": squareform(pdist(X)).round(3).tolist(),
        "upper_distances": [round(float(v), 3) for v in pdist(X)],
        "rows": rows,
        "rule": "single = minimum pairwise distance; complete = maximum; average = mean of all cross pairs; Ward = minimum increase in within-cluster sum of squares",
        "dendrogram": "rows are merged from the five singleton leaves; the last row joins the two k = 2 clusters; any cut between row 4 and row 5 heights gives two clusters",
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
