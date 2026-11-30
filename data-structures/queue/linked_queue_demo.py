"""The linked queue: a singly linked list with head and tail pointers.

Run:  python3 linked_queue_demo.py
"""
from __future__ import annotations

from queues import LinkedQueue


def main() -> None:
    print("linked queue")
    queue: LinkedQueue[int] = LinkedQueue()
    for value in (10, 20, 30):
        queue.push(value)
    print(f"push 10, 20, 30 -> front {queue.front()}, size {len(queue)}")
    print(f"pop -> {queue.pop()}, front {queue.front()}")
    queue.push(40)
    print(f"push 40 -> front {queue.front()}, size {len(queue)}")
    drained: list[int] = []
    while not queue.is_empty():
        drained.append(queue.pop())
    print(f"drain -> {' '.join(str(value) for value in drained)}")
    print(f"empty -> {str(queue.is_empty()).lower()}")


if __name__ == "__main__":
    main()
