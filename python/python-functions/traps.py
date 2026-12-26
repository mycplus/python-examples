"""Decorator and closure mistakes that raise no error, and what a wrapper costs."""

from __future__ import annotations

import argparse
import asyncio
import functools
import gc
import json
import sys
import time
import timeit
import weakref
from pathlib import Path


def naive_timer(log):
    """The timer found in most tutorials."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            log.append(time.perf_counter() - start)
            return result

        return wrapper

    return decorator


def timer_trap(seconds: float = 0.1) -> dict[str, float]:
    """The same naive timer around a normal, an async and a generator function that all take `seconds`."""
    log: list[float] = []

    @naive_timer(log)
    def normal():
        time.sleep(seconds)

    @naive_timer(log)
    async def asynchronous():
        await asyncio.sleep(seconds)

    @naive_timer(log)
    def generator():
        time.sleep(seconds)
        yield 1

    normal()
    asyncio.run(asynchronous())
    list(generator())
    return {name: round(1000 * value, 2) for name, value in zip(("normal", "async", "generator"), log, strict=True)}


def default_trap() -> list[list[int]]:
    """What a caller sees right after each call."""

    def append(item, bucket=[]):  # noqa: B006 - the trap itself
        bucket.append(item)
        return bucket

    return [append(item).copy() for item in (1, 2, 3)]


def shared_result() -> dict[str, list[str]]:
    """A cached function hands out the same object every time. Whoever changes it changes the cache."""

    @functools.cache
    def labels():
        return ["cat", "dog"]

    first = labels()
    first.append("OOPS")
    return {"second call": labels()}


def cache_keys() -> dict[str, int]:
    """How many times does the body run for calls that mean the same?"""
    runs = []

    @functools.cache
    def area(width, height=2):
        runs.append(1)
        return width * height

    area(3, 2), area(3), area(3, height=2), area(width=3, height=2), area(3.0, 2)
    return {"calls": 5, "body runs": len(runs)}


def cached_method() -> dict[str, bool]:
    """functools.cache on a method stores `self` in the cache, so the object is never freed."""

    class Cached:
        @functools.cache  # noqa: B019 - the trap itself
        def size(self):
            return 1

    class Property:
        @functools.cached_property
        def size(self):
            return 1

    out = {}
    for name, cls, use in (("cache on a method", Cached, lambda x: x.size()), ("cached_property", Property, lambda x: x.size)):
        item = cls()
        use(item)
        ref = weakref.ref(item)
        del item
        gc.collect()
        out[name] = ref() is not None
    return out


def deep_recursion() -> dict[str, str]:
    """A cache saves repeated work, not stack depth."""

    @functools.cache
    def fib(n):
        return n if n < 2 else fib(n - 1) + fib(n - 2)

    out = {"limit": str(sys.getrecursionlimit())}
    for n in (300, 2000):
        fib.cache_clear()
        try:
            out[f"fib({n})"] = f"{len(str(fib(n)))} digits"
        except RecursionError:
            out[f"fib({n})"] = "RecursionError"
    return out


def stacking() -> dict[str, int]:
    """A function that fails twice, under a retry and a timer. How many times does the timer report?"""

    def retry(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(3):
                try:
                    return fn(*args, **kwargs)
                except ConnectionError:
                    if attempt == 2:
                        raise

        return wrapper

    def counted(log):
        def decorator(fn):
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                finally:
                    log.append(1)

            return wrapper

        return decorator

    def flaky():
        results = iter([ConnectionError(), ConnectionError(), "ok"])

        def fetch():
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result

        return fetch

    outside, inside = [], []
    counted(outside)(retry(flaky()))()
    retry(counted(inside)(flaky()))()
    return {"timer above retry": len(outside), "timer below retry": len(inside)}


def loop_fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def passthrough(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


def cost() -> dict[str, float]:
    """Nanoseconds that wrappers add to a call, fastest of nine batches."""

    def add(a, b):
        return a + b

    def fastest(fn, number=200_000):
        return min(timeit.repeat(lambda: fn(2, 3), number=number, repeat=9)) / number * 1e9

    one = passthrough(add)
    three = passthrough(passthrough(one))
    base = fastest(add)
    return {"plain call": round(base, 1), "one wrapper adds": round(fastest(one) - base, 1), "three wrappers add": round(fastest(three) - base, 1)}


def fib_times() -> dict[str, float]:
    """fib(30) in microseconds: plain recursion, cached recursion from an empty cache, a plain loop, and a repeated lookup."""

    @functools.cache
    def fib(n):
        return n if n < 2 else fib(n - 1) + fib(n - 2)

    def wasteful(n):
        return n if n < 2 else wasteful(n - 1) + wasteful(n - 2)

    def cold():
        fib.cache_clear()
        return fib(30)

    def fastest(fn, number=5000):
        return round(min(timeit.repeat(fn, number=number, repeat=9)) / number * 1e6, 3)

    out = {"recursion": round(min(timeit.repeat(lambda: wasteful(30), number=1, repeat=5)) * 1e6), "cached recursion, empty cache": fastest(cold), "plain loop": fastest(lambda: loop_fib(30))}
    fib(30)
    out["answer already in the cache"] = fastest(lambda: fib(30))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/traps.json")
    args = parser.parse_args()
    data = {
        "python": sys.version.split()[0],
        "timer, milliseconds for 100 ms of work": timer_trap(),
        "mutable default, seen after each call": default_trap(),
        "changed cached list": shared_result(),
        "cache keys": cache_keys(),
        "object still in memory": cached_method(),
        "deep recursion": deep_recursion(),
        "timer reports": stacking(),
        "wrapper cost, nanoseconds": cost(),
        "fib(30), microseconds": fib_times(),
    }
    Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for name, value in data.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
