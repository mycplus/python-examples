"""Measure the score inflation from target encoding before the split.

The site column is randomly assigned, so it carries no real signal. Any area
under the curve above chance comes from the encoding having seen the target,
including the row's own label. The correct pipeline fits the same encoder
inside the split.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from prepare import (
    NUMERIC,
    clean,
    correct_pipeline,
    leaky_pipeline,
    leaky_site_encoding,
    read_raw,
    split,
)

SEEDS = 20
RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    frame = clean(read_raw())
    print(f"clean rows       {len(frame)}")
    print(f"unique sites     {frame['site'].nunique()}")
    print(f"rows per site    {len(frame) / frame['site'].nunique():.1f}")
    print(f"missing texture  {int(frame['mean texture'].isna().sum())}")
    print()

    correct, leaky = [], []
    for seed in range(SEEDS):
        train, test = split(frame, seed)

        model = correct_pipeline(["site"])
        model.fit(train[["site"]], train["target"])
        correct.append(
            float(roc_auc_score(test["target"], model.predict_proba(test[["site"]])[:, 1]))
        )

        # split() resets the index, so join the leaky column back by record_id,
        # not by index label: train.index is always 0..425 after the reset.
        encoded = leaky_site_encoding(frame).set_index("record_id")
        train_leaky = encoded.loc[train["record_id"]]
        test_leaky = encoded.loc[test["record_id"]]
        buggy = LogisticRegression(max_iter=1000).fit(
            train_leaky[["site_mean"]], train_leaky["target"]
        )
        leaky.append(
            float(
                roc_auc_score(
                    test_leaky["target"], buggy.predict_proba(test_leaky[["site_mean"]])[:, 1]
                )
            )
        )

    correct_array = np.asarray(correct)
    leaky_array = np.asarray(leaky)
    print(f"site only, {SEEDS} split seeds, area under the ROC curve on the test rows")
    print(f"correct pipeline   mean {correct_array.mean():.4f}  sd {correct_array.std(ddof=1):.4f}  "
          f"min {correct_array.min():.4f}  max {correct_array.max():.4f}")
    print(f"encoding before split   mean {leaky_array.mean():.4f}  "
          f"sd {leaky_array.std(ddof=1):.4f}  min {leaky_array.min():.4f}  "
          f"max {leaky_array.max():.4f}")
    print(f"inflation          {(leaky_array - correct_array).mean():+.4f} on average, "
          f"higher in {int((leaky_array > correct_array).sum())} of {SEEDS} seeds")
    print()

    full_correct, full_leaky = [], []
    for seed in range(SEEDS):
        train, test = split(frame, seed)
        features = NUMERIC + ["site"]

        model = correct_pipeline(features)
        model.fit(train[features], train["target"])
        full_correct.append(
            float(accuracy_score(test["target"], model.predict(test[features])))
        )

        encoded = leaky_site_encoding(frame).set_index("record_id")
        leaky_train = train[NUMERIC].assign(
            site_mean=encoded.loc[train["record_id"], "site_mean"].to_numpy()
        )
        leaky_test = test[NUMERIC].assign(
            site_mean=encoded.loc[test["record_id"], "site_mean"].to_numpy()
        )
        buggy = leaky_pipeline().fit(leaky_train, train["target"])
        full_leaky.append(float(accuracy_score(test["target"], buggy.predict(leaky_test))))

    print(f"all six measurements plus site, {SEEDS} seeds, accuracy on the test rows")
    print(f"correct pipeline   mean {statistics.mean(full_correct):.4f}  "
          f"sd {statistics.stdev(full_correct):.4f}")
    print(f"encoding before split   mean {statistics.mean(full_leaky):.4f}  "
          f"sd {statistics.stdev(full_leaky):.4f}")
    print(f"difference         {statistics.mean(full_leaky) - statistics.mean(full_correct):+.4f}, "
          f"higher in {sum(b > a for a, b in zip(full_correct, full_leaky))}, "
          f"lower in {sum(b < a for a, b in zip(full_correct, full_leaky))} of {SEEDS} seeds")

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "seeds": SEEDS,
        "site_only": {"correct": correct, "leaky": leaky},
        "site_only_summary": {
            "correct_mean": float(correct_array.mean()),
            "correct_sd": float(correct_array.std(ddof=1)),
            "leaky_mean": float(leaky_array.mean()),
            "leaky_sd": float(leaky_array.std(ddof=1)),
            "inflation": float((leaky_array - correct_array).mean()),
        },
        "full": {"correct": full_correct, "leaky": full_leaky},
        "full_summary": {
            "correct_mean": statistics.mean(full_correct),
            "correct_sd": statistics.stdev(full_correct),
            "leaky_mean": statistics.mean(full_leaky),
            "leaky_sd": statistics.stdev(full_leaky),
            "difference": statistics.mean(full_leaky) - statistics.mean(full_correct),
        },
    }
    (RESULTS / "leakage.json").write_text(json.dumps(payload, indent=2) + "\n")
    print()
    print("wrote leakage.json")


if __name__ == "__main__":
    main()
