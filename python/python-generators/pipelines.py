"""Comprehensions, iterators and generators used in the PY06 article."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any


def squares_loop(n: int) -> list[int]:
    out: list[int] = []
    for value in range(n):
        out.append(value * value)
    return out


def squares_comp(n: int) -> list[int]:
    return [value * value for value in range(n)]


def even_squares(values) -> Iterator[int]:
    for value in values:
        if value % 2 == 0:
            yield value * value


def fib() -> Iterator[int]:
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b


def flatten(nested: list[list[int]]) -> Iterator[int]:
    for row in nested:
        yield from row


def flat_comp(nested: list[list[int]]) -> list[int]:
    return [item for row in nested for item in row]


def count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for _ in handle)


class Countdown:
    """A hand-written iterator: __iter__ returns self and __next__ counts down."""

    def __init__(self, start: int) -> None:
        self.current = start

    def __iter__(self) -> Countdown:
        return self

    def __next__(self) -> int:
        if self.current <= 0:
            raise StopIteration
        value = self.current
        self.current -= 1
        return value


def types_of(value: Any) -> str:
    return type(value).__name__
