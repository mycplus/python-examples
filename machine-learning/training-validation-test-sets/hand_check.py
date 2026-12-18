"""A twelve-row split where two thresholds tie on training and differ on validation and test."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"

TRAIN_X = [1, 3, 4, 7, 8, 10]
TRAIN_Y = [0, 0, 0, 1, 1, 1]
VAL_X = [2, 6, 11]
VAL_Y = [0, 1, 1]
TEST_X = [5, 9, 12]
TEST_Y = [0, 1, 1]
THRESHOLDS = [4.5, 6.5]


def predict(xs: list[float], threshold: float) -> list[int]:
    return [1 if x > threshold else 0 for x in xs]


def accuracy(xs: list[float], ys: list[int], threshold: float) -> float:
    predicted = predict(xs, threshold)
    return sum(int(p == y) for p, y in zip(predicted, ys)) / len(ys)


def main() -> None:
    rows = []
    for threshold in THRESHOLDS:
        rows.append(
            {
                "threshold": threshold,
                "train": accuracy(TRAIN_X, TRAIN_Y, threshold),
                "val": accuracy(VAL_X, VAL_Y, threshold),
                "test": accuracy(TEST_X, TEST_Y, threshold),
            }
        )
    best_val = max(rows, key=lambda row: (row["val"], -row["threshold"]))
    best_test = max(rows, key=lambda row: row["test"])

    all_rows = sorted(TRAIN_X + VAL_X + TEST_X)
    bookkeeping = {
        "train_rows": len(TRAIN_X),
        "val_rows": len(VAL_X),
        "test_rows": len(TEST_X),
        "disjoint": len(set(TRAIN_X) & set(VAL_X)) == 0
        and len(set(TRAIN_X) & set(TEST_X)) == 0
        and len(set(VAL_X) & set(TEST_X)) == 0,
        "covers_all": all_rows == list(range(1, 13)),
    }
    print("rows rounded", [{key: (round(value, 4) if isinstance(value, float) else value) for key, value in row.items()} for row in rows])
    print("best on validation", best_val)
    print("best on test", best_test)
    print("bookkeeping", bookkeeping)

    payload = {"rows": rows, "selected": best_val, "best_test": best_test, "bookkeeping": bookkeeping}
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
