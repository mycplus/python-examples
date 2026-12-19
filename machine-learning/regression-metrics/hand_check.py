"""Hand check: three prediction sets on the same four targets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def metrics(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = y - pred
    sse = float(np.sum(err**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "mse": float(np.mean(err**2)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": 1 - sse / sst,
        "sse": sse,
        "sst": sst,
    }


def main() -> None:
    y = [1.0, 2.0, 3.0, 4.0]
    predictions = {
        "good": [1.2, 1.9, 3.1, 3.8],
        "bad": [2.0, 1.0, 5.0, 2.0],
        "mean_baseline": [2.5, 2.5, 2.5, 2.5],
    }
    print("target", y, "mean", 2.5, "sst", 5.0)
    payload = {"target": y, "mean": 2.5, "sst": 5.0, "rows": {}}
    for name, pred in predictions.items():
        m = metrics(y, pred)
        payload["rows"][name] = {
            "pred": pred,
            "errors": [round(a - b, 6) for a, b in zip(y, pred)],
            "mae": round(m["mae"], 4),
            "mse": round(m["mse"], 4),
            "rmse": round(m["rmse"], 4),
            "r2": round(m["r2"], 4),
            "sse": round(m["sse"], 4),
        }
        print(name, "errors", payload["rows"][name]["errors"], "MAE", round(m["mae"], 4), "MSE", round(m["mse"], 4), "RMSE", round(m["rmse"], 4), "R2", round(m["r2"], 4))
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
