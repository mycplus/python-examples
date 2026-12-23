"""PY07 measurements: closure binding, defaults, decorator order, wraps, caching and timing."""

from __future__ import annotations

import inspect
import json
import timeit
from pathlib import Path

import functions_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"
NS = [5, 10, 15, 20, 25, 30]


def metadata(fn):
    return {
        "name": fn.__name__,
        "doc": fn.__doc__,
        "signature": str(inspect.signature(fn)),
        "has_wrapped": hasattr(fn, "__wrapped__"),
        "unwraps_to_add": inspect.unwrap(fn) is lab.add,
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    bad = [f(10) for f in lab.make_multipliers_bad(5)]
    good = [f(10) for f in lab.make_multipliers_good(5)]
    bad_calls = [lab.append_bad(i) for i in (1, 2, 3)]
    good_calls = [lab.append_good(i) for i in (1, 2, 3)]
    c1, c2 = lab.make_counter(), lab.make_counter()
    counters = {"first": [c1(), c1(2), c1()], "second": [c2()]}

    lab.log.clear()
    pong = lab.ping()

    lab.square_base_calls = 0
    square_values = lab.square(4)
    repeat_calls = lab.square_base_calls

    lab.counted_add.calls = 0
    counted_values = [lab.counted_add(2, 3), lab.counted_add(4, 5), lab.counted_add(6, 7)]
    counted_calls = lab.counted_add.calls

    lab.naive_calls = 0
    fib_value = lab.fib_naive(30)
    naive_calls = lab.naive_calls
    lab.fib_cached.cache_clear()
    lab.cached_calls = 0
    fib_value_cached = lab.fib_cached(30)
    cached_body_calls = lab.cached_calls
    info = lab.fib_cached.cache_info()

    fib_rows = []
    for n in NS:
        lab.naive_calls = 0
        lab.fib_naive(n)
        row_naive = lab.naive_calls
        lab.fib_cached.cache_clear()
        lab.cached_calls = 0
        lab.fib_cached(n)
        row_info = lab.fib_cached.cache_info()
        fib_rows.append({"n": n, "naive_calls": row_naive, "cached_body_calls": lab.cached_calls, "hits": row_info.hits, "misses": row_info.misses})

    # Timing: fastest of five batches; cached path starts from an empty cache each run.
    naive_s = min(timeit.repeat(lambda: lab.fib_naive(30), number=1, repeat=5))

    def cold_cached():
        lab.fib_cached.cache_clear()
        lab.fib_cached(30)

    cached_number = 200
    cached_s = min(timeit.repeat(cold_cached, number=cached_number, repeat=5)) / cached_number

    number = 200_000
    plain_ns = min(timeit.repeat(lambda: lab.add(2, 3), number=number, repeat=5)) / number * 1e9
    wrapped_ns = min(timeit.repeat(lambda: lab.counted_add(2, 3), number=number, repeat=5)) / number * 1e9

    payload = {
        "settings": {"closure_loop": 5, "multiplier_arg": 10, "decorator_x": 3, "repeat_times": 3, "square_arg": 4, "fib_n": 30, "sequence_n": NS, "naive_timing_number": 1, "cached_timing_number": cached_number, "timing_repeat": 5, "overhead_number": number, "overhead_repeat": 5, "timing": "timeit.repeat, fastest of five batches", "cache": "functools.cache, unbounded, cleared before every cold run"},
        "closure": {"bad_values": bad, "good_values": good, "bad_unique": len(set(bad)), "good_unique": len(set(good))},
        "mutable_default": {"bad_calls": bad_calls, "good_calls": good_calls},
        "counter": counters,
        "order": {"double_outside": lab.double_outside(3), "add_outside": lab.add_outside(3)},
        "trace": {"result": pong, "log": list(lab.log)},
        "wraps": {"plain": metadata(lab.plain), "wrapped": metadata(lab.good)},
        "repeat": {"values": square_values, "base_calls": repeat_calls},
        "counted": {"values": counted_values, "base_calls": counted_calls},
        "fib": {"value": fib_value, "value_cached": fib_value_cached, "naive_calls": naive_calls, "cached_body_calls": cached_body_calls, "hits": info.hits, "misses": info.misses, "maxsize": info.maxsize, "currsize": info.currsize, "rows": fib_rows, "timing": {"naive_s": round(naive_s, 6), "cached_s": round(cached_s, 9), "ratio": round(naive_s / cached_s, 1)}},
        "overhead": {"plain_ns": round(plain_ns, 1), "wrapped_ns": round(wrapped_ns, 1), "ratio": round(wrapped_ns / plain_ns, 2)},
    }
    (RESULTS / "functions.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("closure", payload["closure"])
    print("defaults", payload["mutable_default"])
    print("counters", counters)
    print("order", payload["order"], "trace", lab.log)
    print("metadata", payload["wraps"])
    print("repeat", payload["repeat"], "counted", payload["counted"])
    print("fib", payload["fib"]["value"], payload["fib"]["naive_calls"], payload["fib"]["cached_body_calls"], payload["fib"]["hits"], payload["fib"]["misses"])
    print("rows", fib_rows)
    print("timing", payload["fib"]["timing"], "overhead", payload["overhead"])


if __name__ == "__main__":
    main()
