"""The chaining hash map: puts, overwrites, gets and removes, then key0 to key99.

Run:  python3 chain_demo.py
"""
from __future__ import annotations

from maps import ChainMap


def describe(value: int | None) -> str:
    """Format a value, spelling the missing marker as the word missing."""
    return "missing" if value is None else str(value)


def flag(value: bool) -> str:
    """Format a bool the way the article's output does."""
    return "true" if value else "false"


def main() -> None:
    print("chaining hash table")
    table: ChainMap[str, int] = ChainMap()
    table.put("alice", 1)
    table.put("bob", 2)
    table.put("carol", 3)
    table.put("dave", 4)
    table.put("eve", 5)
    print(f"put alice 1, bob 2, carol 3, dave 4, eve 5 -> size {table.size()}")
    print(f"get bob -> {describe(table.get('bob'))}")
    print(f"get frank -> {describe(table.get('frank'))}")
    table.put("bob", 20)
    print(f"put bob 20 -> size {table.size()}")
    print(f"get bob -> {describe(table.get('bob'))}")
    print(f"remove carol -> {flag(table.remove('carol'))}, size {table.size()}")
    print(f"get carol -> {describe(table.get('carol'))}")
    for number in range(100):
        table.put(f"key{number}", number)
    print(f"put key0 to key99 -> size {table.size()}, capacity {table.capacity()}")
    print(f"get key42 -> {describe(table.get('key42'))}")
    print(f"get key142 -> {describe(table.get('key142'))}")


if __name__ == "__main__":
    main()
