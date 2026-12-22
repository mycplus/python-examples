"""Hand check: path lengths on a tiny one-dimensional isolation tree."""

from __future__ import annotations

import json
from pathlib import Path

import iso_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"

# One hand-built isolation tree over [0, 1, 2, 3, 4, 100].
# root: split at 50 -> left {0,1,2,3,4}, right leaf {100}
# left: split at 2.5 -> {0,1,2} and {3,4}
# {0,1,2}: split at 1.5 -> {0,1} and leaf {2}
# {0,1}: split at 0.5 -> leaves {0}, {1}
# {3,4}: split at 3.5 -> leaves {3}, {4}
DEPTHS = {0.0: 4, 1.0: 4, 2.0: 3, 3.0: 3, 4.0: 3, 100.0: 1}
N = 6


def main() -> None:
    c6 = lab.c_exact(N)
    rows = []
    for point, depth in DEPTHS.items():
        rows.append({"point": point, "path_length": depth, "score": round(float(2.0 ** (-depth / c6)), 4)})
    normal_depths = [DEPTHS[p] for p in (0.0, 1.0, 2.0, 3.0, 4.0)]
    normal_scores = [row["score"] for row in rows if row["point"] != 100.0]
    payload = {
        "points": [0.0, 1.0, 2.0, 3.0, 4.0, 100.0],
        "n": N,
        "c_n": round(c6, 4),
        "tree": "root split 50; left split 2.5; {0,1,2} split 1.5; {0,1} split 0.5; {3,4} split 3.5",
        "rows": rows,
        "normal_mean_depth": round(float(sum(normal_depths) / len(normal_depths)), 4),
        "normal_mean_score": round(float(sum(normal_scores) / len(normal_scores)), 4),
        "anomaly_depth": DEPTHS[100.0],
        "anomaly_score": round(float(2.0 ** (-1.0 / c6)), 4),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
