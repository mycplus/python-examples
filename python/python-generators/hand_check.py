"""The tiny hand-checked cases: forms, next(), single use, yield from, the iterator protocol."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pipelines

RESULTS = Path(__file__).resolve().parent / "results"
NUMS = [1, 2, 3, 4, 5, 6]


def main() -> None:
    evens = [value * value for value in NUMS if value % 2 == 0]
    generator = pipelines.even_squares(NUMS)
    first = next(generator)
    second = next(generator)
    third = next(generator)
    try:
        next(generator)
        exhausted = False
    except StopIteration:
        exhausted = True

    dict_comp = {value: value * value for value in [1, 2, 3]}
    set_comp = {value % 3 for value in range(10)}
    fib_ten = list(itertools.islice(pipelines.fib(), 10))
    nested = [[1, 2], [3], [4, 5]]
    flattened = list(pipelines.flatten(nested))
    flat = pipelines.flat_comp(nested)
    countdown = pipelines.Countdown(3)
    protocol = {"iter_is_self": iter(countdown) is countdown, "values": list(countdown)}

    single_use = (value * value for value in range(5))
    first_pass = list(single_use)
    second_pass = list(single_use)
    leaks = "outer"
    _ = [leaks for leaks in range(3)]

    print("list comp", evens)
    print("next three", first, second, third, "exhausted", exhausted)
    print("dict comp", dict_comp)
    print("set comp", sorted(set_comp))
    print("fib ten", fib_ten)
    print("flatten", flattened, "flat comp", flat)
    print("countdown", protocol, "type", pipelines.types_of(countdown))
    print("single use", first_pass, second_pass)
    print("comprehension variable after", leaks)

    payload = {
        "list_comp": evens,
        "next_three": [first, second, third],
        "exhausted": exhausted,
        "dict_comp": {str(key): value for key, value in dict_comp.items()},
        "set_comp": sorted(set_comp),
        "fib_ten": fib_ten,
        "flatten": flattened,
        "flat_comp": flat,
        "iterator_protocol": protocol,
        "single_use": {"first": first_pass, "second": second_pass},
        "leaked_variable": leaks,
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
