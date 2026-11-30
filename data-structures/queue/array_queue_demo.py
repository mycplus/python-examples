"""The growable array queue and the fixed-capacity ring queue.

Run:  python3 array_queue_demo.py
"""
from __future__ import annotations

from queues import ArrayQueue, RingQueue


def format_values(values: list[int]) -> str:
    return " ".join(str(value) for value in values)


def main() -> None:
    print("growable array queue")
    array: ArrayQueue[int] = ArrayQueue()
    for value in (10, 20, 30):
        array.push(value)
    print(f"push 10, 20, 30 -> front {array.front()}, size {len(array)}")
    print(f"pop -> {array.pop()}, front {array.front()}")
    array.push(40)
    print(f"push 40 -> front {array.front()}, size {len(array)}")
    drained: list[int] = []
    while not array.is_empty():
        drained.append(array.pop())
    print(f"drain -> {format_values(drained)}")
    print(f"empty -> {str(array.is_empty()).lower()}")

    print("ring queue, capacity 8")
    ring: RingQueue[int] = RingQueue(8)
    for value in range(1, 9):
        ring.push(value)
    print(f"push 1 to 8 -> full {str(ring.full()).lower()}, "
          f"size {len(ring)}, front {ring.front()}")
    print(f"pop -> {ring.pop()}, front {ring.front()}, size {len(ring)}")
    ring.push(9)
    print(f"push 9 -> full {str(ring.full()).lower()}, "
          f"size {len(ring)}, front {ring.front()}")
    drained = []
    while not ring.is_empty():
        drained.append(ring.pop())
    print(f"drain -> {format_values(drained)}")
    print(f"empty -> {str(ring.is_empty()).lower()}")


if __name__ == "__main__":
    main()
