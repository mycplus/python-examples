"""Hand arithmetic: a 10,000-person screening table and a two-proportion z-test."""

from __future__ import annotations

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"

POPULATION = 10_000
PREVALENCE = 0.01
SENSITIVITY = 0.90
SPECIFICITY = 0.95


def main() -> None:
    diseased = int(POPULATION * PREVALENCE)
    healthy = POPULATION - diseased
    true_positives = round(diseased * SENSITIVITY)
    false_negatives = diseased - true_positives
    true_negatives = round(healthy * SPECIFICITY)
    false_positives = healthy - true_negatives
    positive_total = true_positives + false_positives
    ppv = true_positives / positive_total
    npv = true_negatives / (true_negatives + false_negatives)
    formula = SENSITIVITY * PREVALENCE / (
        SENSITIVITY * PREVALENCE + (1 - SPECIFICITY) * (1 - PREVALENCE)
    )

    a, b, per_group = 100, 110, 1000
    p1, p2 = a / per_group, b / per_group
    pooled = (a + b) / (2 * per_group)
    se = math.sqrt(pooled * (1 - pooled) * (2 / per_group))
    z = (p2 - p1) / se
    p_value = math.erfc(abs(z) / math.sqrt(2))

    print("diseased", diseased, "healthy", healthy)
    print("tp", true_positives, "fn", false_negatives, "tn", true_negatives, "fp", false_positives)
    print("positive total", positive_total, "ppv", round(ppv, 4), "formula", round(formula, 4), "npv", round(npv, 4))
    print("ab p1", p1, "p2", p2, "pooled", round(pooled, 4), "se", round(se, 4), "z", round(z, 4), "p", round(p_value, 4))
    print("bernoulli p", PREVALENCE, "mean", PREVALENCE, "variance", round(PREVALENCE * (1 - PREVALENCE), 4), "sd", round(math.sqrt(PREVALENCE * (1 - PREVALENCE)), 4))

    payload = {
        "population": POPULATION,
        "prevalence": PREVALENCE,
        "sensitivity": SENSITIVITY,
        "specificity": SPECIFICITY,
        "diseased": diseased,
        "healthy": healthy,
        "tp": true_positives,
        "fn": false_negatives,
        "tn": true_negatives,
        "fp": false_positives,
        "positive_total": positive_total,
        "ppv": round(ppv, 4),
        "formula": round(formula, 4),
        "npv": round(npv, 4),
        "ab": {
            "a": a,
            "b": b,
            "n_per": per_group,
            "p1": p1,
            "p2": p2,
            "pooled": round(pooled, 4),
            "se": round(se, 4),
            "z": round(z, 4),
            "p_value": round(p_value, 4),
        },
        "bernoulli": {
            "mean": PREVALENCE,
            "variance": round(PREVALENCE * (1 - PREVALENCE), 4),
            "sd": round(math.sqrt(PREVALENCE * (1 - PREVALENCE)), 4),
        },
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
