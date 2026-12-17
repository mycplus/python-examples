"""PY06 measurements: loops, comprehensions, generators, laziness and file streaming."""

from __future__ import annotations

import itertools
import json
import platform
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import pipelines

RESULTS = Path(__file__).resolve().parent / "results"
N = 1_000_000


def best_of(function, repeats: int = 3):
    best = None
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    return best, result


def peak_of(function):
    tracemalloc.start()
    result = function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("python", sys.version.split()[0], "|", platform.system(), platform.release())

    loop_time, loop_result = best_of(lambda: pipelines.squares_loop(N))
    comp_time, comp_result = best_of(lambda: pipelines.squares_comp(N))
    _, loop_peak = peak_of(lambda: pipelines.squares_loop(N))
    _, comp_peak = peak_of(lambda: pipelines.squares_comp(N))
    squares = {
        "loop_ms": round(loop_time * 1000, 1),
        "comp_ms": round(comp_time * 1000, 1),
        "loop_peak_mb": round(loop_peak / 1_000_000, 2),
        "comp_peak_mb": round(comp_peak / 1_000_000, 2),
        "equal": loop_result == comp_result,
    }
    print("squares", squares)

    gen_time, gen_result = best_of(lambda: sum(value * value for value in range(N)))
    list_time, list_result = best_of(lambda: sum(pipelines.squares_comp(N)))
    _, gen_peak = peak_of(lambda: sum(value * value for value in range(N)))
    _, list_peak = peak_of(lambda: sum(pipelines.squares_comp(N)))
    sums = {
        "generator_ms": round(gen_time * 1000, 1),
        "list_ms": round(list_time * 1000, 1),
        "generator_peak_kb": round(gen_peak / 1000, 2),
        "list_peak_mb": round(list_peak / 1_000_000, 2),
        "equal": gen_result == list_result,
    }
    print("sum", sums)

    lazy_time, lazy_result = best_of(
        lambda: list(itertools.islice(pipelines.even_squares(range(N)), 10))
    )
    material_time, material_result = best_of(
        lambda: [value * value for value in range(N) if value % 2 == 0][:10]
    )
    _, lazy_peak = peak_of(lambda: list(itertools.islice(pipelines.even_squares(range(N)), 10)))
    _, material_peak = peak_of(lambda: [value * value for value in range(N) if value % 2 == 0][:10])
    take_ten = {
        "lazy_ms": round(lazy_time * 1000, 3),
        "material_ms": round(material_time * 1000, 1),
        "lazy_peak_kb": round(lazy_peak / 1000, 2),
        "material_peak_mb": round(material_peak / 1_000_000, 2),
        "values": lazy_result,
        "equal": lazy_result == material_result,
    }
    print("take_ten", take_ten)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.log"
        with path.open("w", encoding="utf-8") as handle:
            for index in range(N):
                handle.write(f"{index},{index % 97}\n")
        size_mb = round(path.stat().st_size / 1_000_000, 1)
        stream_time, stream_count = best_of(lambda: pipelines.count_lines(path))
        readlines_time, readlines_count = best_of(
            lambda: len(path.read_text(encoding="utf-8").splitlines())
        )
        _, stream_peak = peak_of(lambda: pipelines.count_lines(path))
        _, readlines_peak = peak_of(lambda: len(path.read_text(encoding="utf-8").splitlines()))
        log = {
            "lines": stream_count,
            "size_mb": size_mb,
            "stream_ms": round(stream_time * 1000, 1),
            "readlines_ms": round(readlines_time * 1000, 1),
            "stream_peak_kb": round(stream_peak / 1000, 1),
            "readlines_peak_mb": round(readlines_peak / 1_000_000, 2),
            "equal": stream_count == readlines_count,
        }
        print("file", log)

    single_use = (value * value for value in range(5))
    first_pass = list(single_use)
    second_pass = list(single_use)
    fib_ten = list(itertools.islice(pipelines.fib(), 10))
    print("single_use first", first_pass, "second", second_pass)
    print("fib ten", fib_ten)

    payload = {
        "python": sys.version.split()[0],
        "system": f"{platform.system()} {platform.release()}",
        "n": N,
        "squares": squares,
        "sum": sums,
        "take_ten": take_ten,
        "file": log,
        "single_use": {"first": first_pass, "second": second_pass},
        "fib_ten": fib_ten,
    }
    (RESULTS / "pipelines.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote pipelines.json")


if __name__ == "__main__":
    main()
