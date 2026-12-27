"""A small experiment tracker: every finished run becomes one line in a JSON Lines file."""

import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class Config:
    """The settings of one run."""

    neighbours: int
    noise: float = 0.3
    seed: int = 0

    def __post_init__(self):
        if self.neighbours < 1:
            raise ValueError(f"neighbours must be at least 1, got {self.neighbours}")

    @property
    def key(self):
        """Short name that is the same today, tomorrow and on another computer."""
        text = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:8]


@dataclass(frozen=True)
class Run:
    config: Config
    accuracy: float

    def to_line(self):
        return json.dumps(asdict(self))

    @classmethod
    def from_line(cls, line):
        data = json.loads(line)
        return cls(config=Config(**data["config"]), accuracy=data["accuracy"])


class Tracker:
    """Keeps finished runs in a file and never repeats one."""

    def __init__(self, path):
        self.path = Path(path)
        self.runs = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                run = Run.from_line(line)
                self.runs[run.config] = run

    def run(self, config, experiment):
        if config not in self.runs:
            result = Run(config, experiment(config))
            with self.path.open("a", encoding="utf-8") as file:
                file.write(result.to_line() + "\n")
            self.runs[config] = result
        return self.runs[config]

    def summary(self):
        groups = defaultdict(list)
        for run in self.runs.values():
            groups[run.config.neighbours].append(run.accuracy)
        return {k: (statistics.mean(v), min(v), max(v)) for k, v in sorted(groups.items())}


def two_moons(n, noise, rng):
    """Points on two interleaved half circles, moved by random noise."""
    points = []
    for i in range(n):
        angle, label = math.pi * rng.random(), i % 2
        x, y = (math.cos(angle), math.sin(angle)) if label == 0 else (1 - math.cos(angle), 0.5 - math.sin(angle))
        points.append((x + rng.gauss(0, noise), y + rng.gauss(0, noise), label))
    return points


def nearest_neighbours(config):
    """Accuracy of k-nearest neighbours on 200 new points after seeing 200 others."""
    rng = random.Random(config.seed)
    train, test = two_moons(200, config.noise, rng), two_moons(200, config.noise, rng)
    correct = 0
    for x, y, label in test:
        nearest = sorted(train, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)[: config.neighbours]
        votes = sum(p[2] for p in nearest)
        correct += (votes > config.neighbours / 2) == label
    return correct / len(test)


if __name__ == "__main__":
    tracker = Tracker("runs.jsonl")
    print("runs in the file:", len(tracker.runs))
    for neighbours in (1, 5, 15, 45, 135):
        for seed in range(10):
            tracker.run(Config(neighbours=neighbours, seed=seed), nearest_neighbours)
    for neighbours, (mean, low, high) in tracker.summary().items():
        print(f"{neighbours:3} neighbours: {mean:.1%} on average, {low:.1%} to {high:.1%}")
