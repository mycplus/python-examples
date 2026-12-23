"""Hand-checked values used in the pytest article."""

from __future__ import annotations

import json
from pathlib import Path

from gradebook import drop_lowest, letter_grade, weighted_mean

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    payload = {
        "boundaries": [
            {"score": 90, "letter": letter_grade(90)},
            {"score": 89.9, "letter": letter_grade(89.9)},
            {"score": 60, "letter": letter_grade(60)},
            {"score": 59.9, "letter": letter_grade(59.9)},
        ],
        "weighted": {"scores": [80, 90], "weights": [1, 3], "weighted_sum": 350, "weight_sum": 4, "mean": weighted_mean([80, 90], [1, 3])},
        "drop_lowest": {"scores": [88, 72, 95, 60], "count": 1, "result": drop_lowest([88, 72, 95, 60], 1)},
        "invalid_scores": [-0.1, 100.1],
        "rounding": {"scores": [80, 81, 83], "mean": 81.33},
        "students": {
            "Ada": {"scores": [90, 70], "sum": 160, "mean": 80.0, "letter": letter_grade(80.0)},
            "Ben": {"scores": [50, 40], "sum": 90, "mean": 45.0, "letter": letter_grade(45.0)},
        },
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
