"""PY06 follow-up: a real pipeline three ways, file reading three ways, and the traps that give wrong answers.

The versions being compared take turns, so a busy moment on the machine cannot favour one of them, and the fastest
turn of each is kept. Memory is the tracemalloc peak, measured in a separate run.
"""

from __future__ import annotations

import io
import itertools
import json
import platform
import sys
import tempfile
import timeit
import tracemalloc
from collections.abc import Iterable, Iterator
from pathlib import Path

import pipelines

RESULTS = Path(__file__).resolve().parent / "results"
N = 1_000_000


def fastest(functions: dict, rounds: int = 15) -> dict:
    best = dict.fromkeys(functions, float("inf"))
    for _ in range(rounds):
        for name, function in functions.items():
            best[name] = min(best[name], timeit.timeit(function, number=1))
    return {name: round(seconds * 1000, 1) for name, seconds in best.items()}


def peak(function) -> int:
    tracemalloc.start()
    function()
    top = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return top


def compare(functions: dict) -> dict:
    times = fastest(functions)
    return {name: {"ms": times[name], "peak_kb": round(peak(f) / 1000, 1)} for name, f in functions.items()}


def write_log(path: Path, lines: int = N) -> None:
    """Lines such as 'GET,200,17': method, status, milliseconds. Every 50th line is a server error."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for index in range(lines):
            status = 500 if index % 50 == 0 else 200
            handle.write(f"GET,{status},{index % 97}\n")


def slow_errors_lists(path: Path) -> tuple[int, int]:
    """Every stage builds a full list."""
    with path.open(encoding="utf-8") as handle:
        lines = handle.readlines()
    rows = [line.rstrip("\n").split(",") for line in lines]
    errors = [int(ms) for _, status, ms in rows if status == "500"]
    return len(errors), sum(errors)


def slow_errors_generators(path: Path) -> tuple[int, int]:
    """The same stages, passing one row at a time."""
    with path.open(encoding="utf-8") as handle:
        rows = (line.rstrip("\n").split(",") for line in handle)
        errors = (int(ms) for _, status, ms in rows if status == "500")
        count = total = 0
        for value in errors:
            count += 1
            total += value
    return count, total


def slow_errors_loop(path: Path) -> tuple[int, int]:
    """One plain loop."""
    count = total = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            _, status, ms = line.rstrip("\n").split(",")
            if status == "500":
                count += 1
                total += int(ms)
    return count, total


def count_with_readlines(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return len(handle.readlines())


def count_with_splitlines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def shares(values: Iterable[float]) -> list[float]:
    """Looks correct, but reads its input twice."""
    total = sum(values)
    return [value / total for value in values]


def shares_fixed(values: Iterable[float]) -> list[float]:
    values = list(values)
    total = sum(values)
    return [value / total for value in values]


def read_lines_too_late(path: Path) -> Iterator[str]:
    """The file closes before the caller asks for the first line."""
    with path.open(encoding="utf-8") as handle:
        return (line.rstrip("\n") for line in handle)


def read_lines(path: Path) -> Iterator[str]:
    """The file stays open until the generator ends."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield line.rstrip("\n")


def examined_for_first_ten() -> int:
    """How many inputs a lazy take-ten looks at."""
    seen = 0

    def source():
        nonlocal seen
        for value in range(N):
            seen += 1
            yield value

    list(itertools.islice(pipelines.even_squares(source()), 10))
    return seen


def peak_by_size(folder: Path) -> dict:
    out = {}
    for lines in (1_000, 10_000, 100_000, 1_000_000):
        path = folder / f"log-{lines}.log"
        write_log(path, lines)
        out[str(lines)] = {name: round(peak(lambda f=f, path=path: f(path)) / 1000, 1) for name, f in (
            ("lists", slow_errors_lists), ("generators", slow_errors_generators))}
    return out


def traps(folder: Path) -> dict:
    odd = folder / "odd.txt"
    odd.write_text("a\x0cb\nc\x1cd\u2028e\n", encoding="utf-8")
    try:
        list(read_lines_too_late(odd))
        closed = "no error"
    except ValueError as error:
        closed = str(error)
    membership = (value for value in [1, 2, 3, 4])
    return {
        "shares_of_list": shares([1, 1, 2]),
        "shares_of_generator": shares(value for value in [1, 1, 2]),
        "shares_fixed_of_generator": shares_fixed(value for value in [1, 1, 2]),
        "file_closed_too_early": closed,
        "file_read_correctly": len(list(read_lines(odd))),
        "in_consumes": [2 in membership, 2 in membership, list(membership)],
        "odd_file_lines": {"iteration": pipelines.count_lines(odd), "splitlines": count_with_splitlines(odd)},
        "inputs_examined_for_first_ten": examined_for_first_ten(),
    }


def sizes() -> dict:
    squares = pipelines.squares_comp(N)
    generator = (value * value for value in range(N))
    first, second = itertools.tee(value * value for value in range(N))

    def drain_one_copy():
        for _ in first:
            pass

    return {
        "getsizeof_list": sys.getsizeof(squares),
        "getsizeof_generator": sys.getsizeof(generator),
        "tracemalloc_list_mb": round(peak(lambda: pipelines.squares_comp(N)) / 1e6, 2),
        "tee_after_one_copy_is_read_mb": round(peak(drain_one_copy) / 1e6, 2),
        "tee_second_copy_still_has": next(second),
    }


def several_passes() -> dict:
    out = {}
    for passes in (1, 2, 5):
        def keep(passes=passes):
            values = pipelines.squares_comp(N)
            return [sum(values) for _ in range(passes)]

        def rebuild(passes=passes):
            return [sum(value * value for value in range(N)) for _ in range(passes)]

        assert keep() == rebuild()
        out[str(passes)] = fastest({"list_ms": keep, "generator_ms": rebuild}, rounds=7)
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {"python": platform.python_version(), "system": platform.system(), "buffer_size": io.DEFAULT_BUFFER_SIZE}
    payload["build_list"] = compare({"append_loop": lambda: pipelines.squares_loop(N),
                                     "comprehension": lambda: pipelines.squares_comp(N)})
    payload["sum"] = compare({"list": lambda: sum([value * value for value in range(N)]),
                              "generator": lambda: sum(value * value for value in range(N))})
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        log = folder / "requests.log"
        write_log(log)
        payload["log_mb"] = round(log.stat().st_size / 1e6, 1)
        answers = {f(log) for f in (slow_errors_lists, slow_errors_generators, slow_errors_loop)}
        assert len(answers) == 1
        payload["errors"] = list(answers.pop())
        payload["pipeline"] = compare({
            "lists": lambda: slow_errors_lists(log),
            "generators": lambda: slow_errors_generators(log),
            "plain_loop": lambda: slow_errors_loop(log)})
        payload["count_lines"] = compare({
            "iterate": lambda: pipelines.count_lines(log),
            "readlines": lambda: count_with_readlines(log),
            "splitlines": lambda: count_with_splitlines(log)})
        payload["peak_kb_by_lines"] = peak_by_size(folder)
        payload["traps"] = traps(folder)
    payload["sizes"] = sizes()
    payload["passes"] = several_passes()
    for name, value in payload.items():
        for key, row in (value.items() if isinstance(value, dict) else [("", value)]):
            print(name, key, row)
    (RESULTS / "laziness.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("wrote laziness.json")


if __name__ == "__main__":
    main()
