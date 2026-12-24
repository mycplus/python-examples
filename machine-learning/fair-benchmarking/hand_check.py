"""Hand values for split 0: majority class and first-split counts."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.metrics import f1_score

import benchmark_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    X, y, classes = lab.load_data()
    split = lab.make_splits(y, seeds=(0,))[0]
    test = split["test"]
    train = split["train"]
    majority = int(lab.np.bincount(y[train]).argmax())
    baseline = [majority] * len(test)
    rows = lab.run_all(X, y, [split])
    row = rows[0]
    payload = {
        "seed": 0,
        "test_rows": len(test),
        "majority_class": majority,
        "majority_correct": int(row["majority_correct"]),
        "majority_accuracy": round(row["majority_correct"] / len(test), 4),
        "majority_class_f1_numerator": int(2 * row["majority_correct"]),
        "majority_class_f1_denominator": int(2 * row["majority_correct"] + (len(test) - row["majority_correct"])),
        "majority_class_f1": round(float(f1_score(y[test], baseline, average=None)[majority]), 4),
        "majority_macro_f1": round(float(f1_score(y[test], baseline, average="macro")), 4),
        "logistic_correct": row["models"]["logistic"]["test_correct"],
        "knn_correct": row["models"]["knn"]["test_correct"],
        "tree_correct": row["models"]["tree"]["test_correct"],
        "logistic_accuracy": row["models"]["logistic"]["test_accuracy"],
        "knn_accuracy": row["models"]["knn"]["test_accuracy"],
        "tree_accuracy": row["models"]["tree"]["test_accuracy"],
        "logistic_validation": row["models"]["logistic"]["validation_accuracy"],
        "knn_validation": row["models"]["knn"]["validation_accuracy"],
        "tree_validation": row["models"]["tree"]["validation_accuracy"],
        "classes": classes,
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
