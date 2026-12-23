"""Hand check: three runs, one mean, equality, frozen config and validation."""

from __future__ import annotations

import inspect
import json
import statistics
from dataclasses import FrozenInstanceError
from pathlib import Path

import tracker_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    scores = [0.72, 0.74, 0.76]
    tracker = lab.Tracker("hand")
    for seed, score in enumerate(scores):
        tracker.add(lab.Run("linear", seed, score, {"accuracy": score}))
    summary = tracker.summary()

    a = lab.Run("tree", 0, 0.8, {"accuracy": 0.8}, ["baseline"])
    b = lab.Run("tree", 0, 0.8, {"accuracy": 0.8}, ["baseline"])
    p1 = lab.PlainRun("tree", 0, 0.8, {"accuracy": 0.8}, ["baseline"])
    p2 = lab.PlainRun("tree", 0, 0.8, {"accuracy": 0.8}, ["baseline"])
    cfg = lab.Config("tree", 0.1, (0, 1, 2))
    cfg_key = {cfg: "value"}

    rejected = []
    for args in (("", 0, 0.5), ("tree", -1, 0.5), ("tree", 0, 1.2), ("tree", 0, 0.5, {"accuracy": 1.5})):
        try:
            lab.Run(*args)
        except ValueError as exc:
            rejected.append({"args": [str(v) for v in args], "message": str(exc)})

    try:
        hash(a)
        run_hash = "hashable"
    except TypeError:
        run_hash = "unhashable"
    try:
        cfg.model = "other"
        frozen = False
    except FrozenInstanceError:
        frozen = True

    r1 = lab.Run("linear", 0, 0.7)
    r2 = lab.Run("linear", 1, 0.8)
    r1.tags.append("added")

    payload = {
        "scores": scores,
        "mean": round(statistics.mean(scores), 4),
        "stdev": round(statistics.stdev(scores), 4),
        "arithmetic": {"sum": 2.22, "squared_deviations": [0.0004, 0.0, 0.0004], "sum_squared": 0.0008, "variance": 0.0004},
        "tracker_summary": summary,
        "tracker_best": tracker.best().model,
        "equal_run": a == b,
        "equal_plain": p1 == p2,
        "run_repr": repr(a),
        "plain_repr_is_default": repr(p1).startswith("<tracker_lab.PlainRun object at"),
        "run_hash": run_hash,
        "config_frozen": frozen,
        "config_hash_equal": hash(cfg) == hash(lab.Config("tree")),
        "config_dict_lookup": cfg_key[cfg],
        "factory_tags": [r1.tags, r2.tags],
        "metrics_distinct": r1.metrics is not r2.metrics,
        "rejected": rejected,
        "valid": repr(lab.Run("tree", 0, 0.5, {"accuracy": 0.5})),
        "signature": str(inspect.signature(lab.Run)),
        "slots_no_dict": not hasattr(lab.RunSlots("tree", 0, 0.5), "__dict__"),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
