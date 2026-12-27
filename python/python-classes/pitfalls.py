"""Dataclass mistakes that raise no error, and what each kind of record costs."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import timeit
import tracemalloc
from collections import namedtuple
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model: str
    layers: tuple[int, ...] = (64, 32)
    rate: float = 0.1


def missing_annotation() -> dict[str, object]:
    """Without a type annotation the name is not a field but a list shared by all objects."""

    @dataclass
    class Run:
        model: str
        tags = []  # noqa: RUF012 - the trap itself

    first, second = Run("a"), Run("b")
    first.tags.append("best")
    return {"repr": repr(second), "tags of the other run": second.tags}


def unchecked_types() -> dict[str, str]:
    return {"accepted": repr(Settings("tree", rate="0.1"))}


def json_round_trip() -> dict[str, object]:
    before = Settings("tree")
    after = Settings(**json.loads(json.dumps(asdict(before))))
    out = {"before": repr(before.layers), "after": repr(after.layers), "equal": before == after}
    try:
        hash(after)
    except TypeError as error:
        out["hash"] = str(error)
    return out


def nested_round_trip() -> dict[str, object]:
    @dataclass
    class Run:
        settings: Settings
        score: float

    before = Run(Settings("tree"), 0.9)
    after = Run(**json.loads(json.dumps(asdict(before))))
    return {"settings after": type(after.settings).__name__, "equal": before == after}


def frozen_is_shallow() -> dict[str, object]:
    @dataclass(frozen=True)
    class Team:
        members: list[str] = field(default_factory=list)

    team = Team()
    team.members.append("changed anyway")
    return {"members": team.members}


def no_check_after_creation() -> dict[str, object]:
    @dataclass
    class Run:
        score: float

        def __post_init__(self) -> None:
            if not 0 <= self.score <= 1:
                raise ValueError(self.score)

    run = Run(0.9)
    run.score = 90
    return {"score": run.score}


def hash_between_programs() -> dict[str, object]:
    """hash() of text differs from one start of Python to the next, so it is no file name."""
    here = str(Path(__file__).resolve().parent)
    code = "from pitfalls import Settings; from tracker import Config; print(hash(Settings('tree')), Config(neighbours=5).key)"
    lines = [subprocess.run([sys.executable, "-c", code], cwd=here, capture_output=True, text=True, check=True).stdout.split() for _ in range(3)]
    return {"different hash values": len({line[0] for line in lines}), "different keys": len({line[1] for line in lines}), "key": lines[0][1]}


def nan_equality() -> bool:
    """Is a run equal to a copy that holds the same nan object?"""

    @dataclass
    class Run:
        score: float

    nan = float("nan")
    return Run(nan) == Run(nan)


class Plain:
    def __init__(self, model, seed, score):
        self.model = model
        self.seed = seed
        self.score = score


@dataclass
class Data:
    model: str
    seed: int
    score: float


@dataclass(slots=True)
class Slots:
    model: str
    seed: int
    score: float


@dataclass(frozen=True)
class Frozen:
    model: str
    seed: int
    score: float


Tuple = namedtuple("Tuple", "model seed score")


def as_dict(model, seed, score):
    return {"model": model, "seed": seed, "score": score}


KINDS = {"normal class": Plain, "dataclass": Data, "dataclass, slots": Slots, "dataclass, frozen": Frozen, "namedtuple": Tuple, "dictionary": as_dict}


def bytes_each(make, n: int = 100_000) -> float:
    gc.collect()
    tracemalloc.start()
    kept = [None] * n
    before = tracemalloc.get_traced_memory()[0]
    for i in range(n):
        kept[i] = make("tree", 0, 0.5)
    after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    return round((after - before) / n)


def cost() -> dict[str, dict[str, float]]:
    out = {}
    for name, make in KINDS.items():
        number = 100_000
        seconds = min(timeit.repeat(lambda make=make: make("tree", 0, 0.5), number=number, repeat=9))
        out[name] = {"bytes": bytes_each(make), "ns": round(seconds / number * 1e9)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/pitfalls.json")
    args = parser.parse_args()
    data = {
        "python": sys.version.split()[0],
        "field without annotation": missing_annotation(),
        "types are not checked": unchecked_types(),
        "tuple after JSON": json_round_trip(),
        "nested dataclass after JSON": nested_round_trip(),
        "frozen object with a list": frozen_is_shallow(),
        "invalid value after creation": no_check_after_creation(),
        "three starts of Python": hash_between_programs(),
        "equal with the same nan": nan_equality(),
        "cost": cost(),
    }
    Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for name, value in data.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
