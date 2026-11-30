"""The open-addressing hash map: linear probing, a tombstone, then 0 to 99.

Run:  python3 open_demo.py
"""
from __future__ import annotations

from maps import OpenMap


def describe(value: int | None) -> str:
    """Format a value, spelling the missing marker as the word missing."""
    return "missing" if value is None else str(value)


def flag(value: bool) -> str:
    """Format a bool the way the article's output does."""
    return "true" if value else "false"


def main() -> None:
    table: OpenMap[int, int] = OpenMap()
    print(f"open addressing, linear probing, capacity {table.capacity()}")
    for key in (3, 11, 19, 4, 12):
        table.put(key, key)
    print(f"put 3, 11, 19, 4, 12 -> size {table.size()}")
    print(f"get 11 -> {describe(table.get(11))}, "
          f"get 19 -> {describe(table.get(19))}")
    print(f"remove 11 -> {flag(table.remove(11))}, size {table.size()}")
    print(f"get 19 -> {describe(table.get(19))}")
    print(f"get 11 -> {describe(table.get(11))}")
    table.put(27, 27)
    print(f"put 27 -> size {table.size()}")
    for key in range(100):
        table.put(key, key)
    print(f"put 0 to 99 -> size {table.size()}, capacity {table.capacity()}")
    print(f"get 42 -> {describe(table.get(42))}")
    print(f"get 142 -> {describe(table.get(142))}")


if __name__ == "__main__":
    main()
