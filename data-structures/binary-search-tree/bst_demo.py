"""The ordered operations demo: one small tree and its full API output.

Run:  python3 bst_demo.py
"""
from __future__ import annotations

from bst import BinarySearchTree


def flag(value: bool) -> str:
    """Format a bool the way the article's output does."""
    return "true" if value else "false"


def join_keys(keys: list[int]) -> str:
    """Format a list of keys as space-separated numbers with no trailing space."""
    return " ".join(str(key) for key in keys)


def main() -> None:
    print("binary search tree, ordered operations")
    tree: BinarySearchTree[int] = BinarySearchTree()
    for key in (50, 30, 70, 20, 40, 60, 80, 25):
        tree.insert(key)
    print(
        "insert 50, 30, 70, 20, 40, 60, 80, 25"
        f" -> size {tree.size()}, height {tree.height()}"
    )
    print(f"min {tree.min()}, max {tree.max()}")
    print(
        f"contains 40 -> {flag(tree.contains(40))},"
        f" contains 45 -> {flag(tree.contains(45))}"
    )
    print(f"floor 45 -> {tree.floor(45)}, ceiling 45 -> {tree.ceiling(45)}")
    print(f"rank 40 -> {tree.rank(40)}, select 3 -> {tree.select(3)}")
    print(f"in-order: {join_keys(tree.in_order())}")
    print(
        f"successor 40 -> {tree.successor(40)},"
        f" predecessor 40 -> {tree.predecessor(40)}"
    )
    tree.erase(20)
    print(
        f"delete 20 (one child) -> size {tree.size()},"
        f" in-order: {join_keys(tree.in_order())}"
    )
    tree.erase(25)
    print(
        f"delete 25 (leaf) -> size {tree.size()},"
        f" in-order: {join_keys(tree.in_order())}"
    )
    tree.erase(50)
    print(
        f"delete 50 (two children) -> size {tree.size()},"
        f" in-order: {join_keys(tree.in_order())}"
    )
    tree.insert(60)
    print(f"insert 60 -> size {tree.size()}")


if __name__ == "__main__":
    main()
