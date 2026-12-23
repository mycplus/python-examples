"""PY08 measurements: memory, equality, metadata, validation and the experiment tracker."""

from __future__ import annotations

import gc
import inspect
import json
import tracemalloc
from dataclasses import FrozenInstanceError, asdict, dataclass, fields
from pathlib import Path

import tracker_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"


def bytes_per_object(factory, n: int = 20000, repeat: int = 3) -> float:
    """Minimum traced bytes per object over repeated independent runs."""
    values = []
    for _ in range(repeat):
        gc.collect()
        tracemalloc.start()
        objects = [None] * n
        before = tracemalloc.get_traced_memory()[0]
        for i in range(n):
            objects[i] = factory(i)
        after = tracemalloc.get_traced_memory()[0]
        tracemalloc.stop()
        values.append((after - before) / n)
        del objects
    return round(min(values), 1)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    models = ["linear", "tree", "forest"]
    metric_values = {"accuracy": 0.8, "f1": 0.75}
    tags = ["baseline"]
    factories = {
        "lean": {
            "plain": lambda i: lab.PlainLean(models[i % 3], i % 5, 0.7),
            "dataclass": lambda i: lab.Lean(models[i % 3], i % 5, 0.7),
            "slots": lambda i: lab.LeanSlots(models[i % 3], i % 5, 0.7),
        },
        "run_empty": {
            "plain": lambda i: lab.PlainRun(models[i % 3], i % 5, 0.7),
            "dataclass": lambda i: lab.Run(models[i % 3], i % 5, 0.7),
            "slots": lambda i: lab.RunSlots(models[i % 3], i % 5, 0.7),
        },
        "run_metrics": {
            "plain": lambda i: lab.PlainRun(models[i % 3], i % 5, 0.7, dict(metric_values)),
            "dataclass": lambda i: lab.Run(models[i % 3], i % 5, 0.7, dict(metric_values)),
            "slots": lambda i: lab.RunSlots(models[i % 3], i % 5, 0.7, dict(metric_values)),
        },
        "run_full": {
            "plain": lambda i: lab.PlainRun(models[i % 3], i % 5, 0.7, dict(metric_values), list(tags)),
            "dataclass": lambda i: lab.Run(models[i % 3], i % 5, 0.7, dict(metric_values), list(tags)),
            "slots": lambda i: lab.RunSlots(models[i % 3], i % 5, 0.7, dict(metric_values), list(tags)),
        },
    }
    memory = {}
    for shape, group in factories.items():
        memory[shape] = {kind: bytes_per_object(factory) for kind, factory in group.items()}
        print(shape, memory[shape])

    a = lab.Run("tree", 0, 0.8, {"accuracy": 0.8}, ["baseline"])
    b = lab.Run("tree", 0, 0.8, {"accuracy": 0.8}, ["baseline"])
    c = lab.PlainRun("tree", 0, 0.8, {"accuracy": 0.8}, ["baseline"])
    d = lab.PlainRun("tree", 0, 0.8, {"accuracy": 0.8}, ["baseline"])
    try:
        hash(a)
        run_hash = "hashable"
    except TypeError:
        run_hash = "unhashable"
    cfg = lab.Config("tree", 0.1, (0, 1, 2))
    frozen = False
    frozen_error = None
    try:
        cfg.model = "other"
    except FrozenInstanceError as exc:
        frozen = True
        frozen_error = type(exc).__name__
    slots = lab.RunSlots("tree", 0, 0.7)
    try:
        slots.extra = 1
        slots_extra = "allowed"
    except AttributeError:
        slots_extra = "AttributeError"
    r1 = lab.Run("linear", 0, 0.7)
    r2 = lab.Run("linear", 1, 0.8)
    r1.tags.append("added")

    try:
        @dataclass
        class BadDefaults:
            tags: list = []  # noqa: RUF008 - deliberate mutable-default trap
    except ValueError as exc:
        mutable_error = str(exc)

    rejected = []
    for args in (("", 0, 0.5), ("tree", -1, 0.5), ("tree", 0, 1.2), ("tree", 0, 0.5, {"accuracy": 1.5})):
        try:
            lab.Run(*args)
        except ValueError as exc:
            rejected.append({"args": [str(v) for v in args], "message": str(exc)})

    class SharedTags:
        tags = []  # noqa: RUF012 - deliberate shared class attribute

    s1, s2 = SharedTags(), SharedTags()
    s1.tags.append("run-1")

    tracker = lab.make_tracker()
    text = tracker.to_json()
    restored = lab.Tracker.from_json(text)
    best = tracker.best()
    scores_by_model = {"linear": [0.72, 0.74, 0.76], "tree": [0.8, 0.82, 0.84], "forest": [0.86, 0.88, 0.9]}

    payload = {
        "settings": {"objects": 20000, "repeat": 3, "models": models, "seed_count": 3, "memory": "tracemalloc current bytes before and after filling a preallocated list; minimum of three runs", "bench": "tracemalloc with a preallocated list; object plus its dict, metrics dict and tags list"},
        "memory": memory,
        "equality": {"dataclass_equal": a == b, "dataclass_same_object": a is b, "plain_equal": c == d, "dataclass_repr": repr(a), "plain_repr": repr(c), "plain_repr_is_default": repr(c).startswith("<tracker_lab.PlainRun object at"), "run_hash": run_hash},
        "config": {"repr": repr(cfg), "frozen": frozen, "frozen_error": frozen_error, "hash_equal": hash(cfg) == hash(lab.Config("tree")), "dict_lookup": {cfg: "value"}[cfg], "default_seeds": list(cfg.seeds)},
        "factory": {"r1_tags": r1.tags, "r2_tags": r2.tags, "metrics_distinct": r1.metrics is not r2.metrics, "mutable_default_error": mutable_error},
        "validation": {"rejected": rejected, "accepted": 1, "valid_repr": repr(lab.Run("tree", 0, 0.5, {"accuracy": 0.5}))},
        "details": {"signature": str(inspect.signature(lab.Run)), "fields": [field.name for field in fields(lab.Run)], "slots_has_dict": hasattr(slots, "__dict__"), "slots_extra": slots_extra, "asdict_roundtrip": lab.Run(**asdict(a)) == a, "shared_class_tags_after_append": list(s2.tags), "shared_class_is_same_list": s1.tags is s2.tags},
        "tracker": {"name": tracker.name, "run_count": len(tracker.runs), "scores": scores_by_model, "summary": tracker.summary(), "best": {"model": best.model, "seed": best.seed, "score": best.score}, "filter_threshold": 0.85, "filter_085": len(tracker.filter(0.85)), "filter_models": sorted({run.model for run in tracker.filter(0.85)}), "roundtrip_equal": restored == tracker, "json_chars": len(text), "restored_run_count": len(restored.runs)},
        "hand": {"scores": [0.72, 0.74, 0.76], "mean": 0.74, "stdev": 0.02},
    }
    (RESULTS / "classes.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("equality", payload["equality"])
    print("details", payload["details"])
    print("validation", len(rejected), [r["message"] for r in rejected])
    print("tracker", payload["tracker"])


if __name__ == "__main__":
    main()
