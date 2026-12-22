"""Hand check: perplexity for a point with three neighbours at distances 1, 1 and 3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    distances = np.array([1.0, 1.0, 3.0])
    rows = []
    for sigma in (0.5, 1.0, 2.0):
        weights = np.exp(-(distances**2) / (2 * sigma**2))
        p = weights / weights.sum()
        entropy_bits = float(-np.sum(p * np.log2(p)))
        rows.append({
            "sigma": sigma,
            "weights": [round(float(v), 4) for v in weights],
            "p": [round(float(v), 4) for v in p],
            "entropy_bits": round(entropy_bits, 4),
            "perplexity": round(float(2.0**entropy_bits), 4),
        })
    payload = {
        "distances": [1.0, 1.0, 3.0],
        "formula": "p_j = exp(-d_j^2 / (2 sigma^2)) / sum_k exp(-d_k^2 / (2 sigma^2)); perplexity = 2 ** (-sum p log2 p)",
        "rows": rows,
        "perplexity_30": {"value": 30, "note": "target in the digits experiment; a point needs an effective neighbourhood of 30, far larger than three points"},
        "trust_hand": {"value": 0.75, "source": "SUP04 six-point hand check: sum of excess ranks 6, denominator 48"},
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
