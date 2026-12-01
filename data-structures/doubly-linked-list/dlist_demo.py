"""The doubly linked list demo: the article's ordered output.

The list is built at both ends, searched, edited by value and by end, rotated
and cleared, printing every observable result in order.

Run:  python3 dlist_demo.py
"""
from __future__ import annotations

from collections.abc import Iterable

from dlist import CircularList


def join(values: Iterable[int]) -> str:
    """Format a sequence of values as space-separated numbers."""
    return " ".join(str(value) for value in values)


def flag(value: bool) -> str:
    """Format a bool the way the contract spells it."""
    return "true" if value else "false"


def main() -> None:
    items: CircularList[int] = CircularList()
    print("circular doubly linked list with a sentinel")
    for value in (30, 10, 20):
        items.push_back(value)
    print(
        f"push_back 30, 10, 20 -> size {items.size()}, "
        f"forward: {join(items.forward())}"
    )
    items.push_front(5)
    print(
        f"push_front 5 -> size {items.size()}, "
        f"forward: {join(items.forward())}"
    )
    print(f"front {items.front()}, back {items.back()}")
    items.remove_value(30)
    print(
        f"remove 30 -> size {items.size()}, forward: {join(items.forward())}, "
        f"reverse: {join(items.reverse())}"
    )
    items.insert_before(10, 7)
    print(
        f"insert_before 10 value 7 -> size {items.size()}, "
        f"forward: {join(items.forward())}"
    )
    print(
        f"pop_front -> {items.pop_front()}, size {items.size()}, "
        f"forward: {join(items.forward())}"
    )
    print(
        f"pop_back -> {items.pop_back()}, size {items.size()}, "
        f"forward: {join(items.forward())}"
    )
    items.rotate_left(1)
    print(f"rotate_left 1 -> forward: {join(items.forward())}")
    items.clear()
    print(f"clear -> size {items.size()}, empty {flag(items.is_empty())}")


if __name__ == "__main__":
    main()
