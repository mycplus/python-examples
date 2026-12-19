"""Hand check: alert arithmetic for three Mahalanobis policies on the same 3,030 test rows."""

from __future__ import annotations

import json
from pathlib import Path

import anomaly_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"

ROWS = 3030
ANOMALIES = 30
NORMAL = 3000


def main() -> None:
    policies = {
        "flag nothing (majority)": (0, 0),
        "top-30 alert budget": (20, 10),
        "99th-percentile threshold": (20, 37),
    }
    payload = {"rows": ROWS, "anomalies": ANOMALIES, "normal": NORMAL, "policies": []}
    for name, (tp, fp) in policies.items():
        fn = ANOMALIES - tp
        y = [1] * ANOMALIES + [0] * NORMAL
        pred = [1] * tp + [0] * (NORMAL - fp) + [1] * fp + [0] * fn
        m = lab.confusion(y, pred)
        row = {"name": name, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "fpr": m["fpr"], "accuracy": m["accuracy"]}
        payload["policies"].append(row)
        print("policy", row)
    print("majority accuracy", round(NORMAL / ROWS, 4))
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
