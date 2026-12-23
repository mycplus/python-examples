"""Classes, dataclasses and a tiny experiment tracker for PY08."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Config:
    model: str
    learning_rate: float = 0.1
    seeds: tuple[int, ...] = (0, 1, 2)


@dataclass
class Run:
    model: str
    seed: int
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be between 0 and 1")
        if any(not 0.0 <= value <= 1.0 for value in self.metrics.values()):
            raise ValueError("metric values must be between 0 and 1")


@dataclass(slots=True)
class RunSlots:
    model: str
    seed: int
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


class PlainRun:
    """The same fields and validation as Run, written by hand, without eq or repr."""

    def __init__(self, model: str, seed: int, score: float, metrics=None, tags=None) -> None:
        if not model:
            raise ValueError("model must not be empty")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        if not 0.0 <= score <= 1.0:
            raise ValueError("score must be between 0 and 1")
        self.model = model
        self.seed = seed
        self.score = score
        self.metrics = {} if metrics is None else metrics
        self.tags = [] if tags is None else tags


class PlainLean:
    """Three scalar fields, no eq or repr: the memory baseline."""

    def __init__(self, model: str, seed: int, score: float) -> None:
        self.model = model
        self.seed = seed
        self.score = score


@dataclass
class Lean:
    model: str
    seed: int
    score: float


@dataclass(slots=True)
class LeanSlots:
    model: str
    seed: int
    score: float


@dataclass
class Tracker:
    name: str
    runs: list[Run] = field(default_factory=list)

    def add(self, run: Run) -> None:
        self.runs.append(run)

    def summary(self) -> dict[str, dict[str, float]]:
        groups: dict[str, list[float]] = {}
        for run in self.runs:
            groups.setdefault(run.model, []).append(run.score)
        return {model: {"n": len(scores), "mean": round(statistics.mean(scores), 4), "stdev": round(statistics.stdev(scores), 4) if len(scores) > 1 else 0.0} for model, scores in sorted(groups.items())}

    def best(self) -> Run:
        return max(self.runs, key=lambda run: (run.score, -run.seed))

    def filter(self, min_score: float) -> list[Run]:
        return [run for run in self.runs if run.score >= min_score]

    def to_json(self) -> str:
        return json.dumps({"name": self.name, "runs": [asdict(run) for run in self.runs]}, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Tracker:
        payload = json.loads(text)
        return cls(payload["name"], [Run(**row) for row in payload["runs"]])


def make_tracker() -> Tracker:
    """Nine deterministic runs: three models, three seeds, mean scores 0.74, 0.82 and 0.88."""
    scores = {
        "linear": [0.72, 0.74, 0.76],
        "tree": [0.80, 0.82, 0.84],
        "forest": [0.86, 0.88, 0.90],
    }
    tracker = Tracker("small benchmark")
    for model, values in scores.items():
        for seed, score in enumerate(values):
            tracker.add(Run(model=model, seed=seed, score=score, metrics={"accuracy": score}, tags=["baseline"]))
    return tracker
