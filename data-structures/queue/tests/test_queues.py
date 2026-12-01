"""Run from the example directory:  python3 -m unittest discover -s tests"""
from __future__ import annotations

import gc
import io
import pathlib
import random
import unittest
import weakref
from collections import deque
from collections.abc import Callable
from contextlib import redirect_stdout
from typing import Any

# Run from the example directory, which puts queues.py on sys.path.
import array_queue_demo
import deque_demo
import linked_queue_demo
from queues import ArrayQueue, LinkedQueue, QueueUnderflowError, RingQueue

HERE = pathlib.Path(__file__).resolve().parent


def run_main(main: Callable[[], None]) -> str:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main()
    return buffer.getvalue()


class _Payload:
    """A weak-referenceable object, to check that a popped item is released."""


class Shared:
    """Holder class, so unittest does not collect Base on its own."""

    class Base(unittest.TestCase):
        def make(self) -> Any:
            raise NotImplementedError

        def test_matches_deque_model(self) -> None:
            rng = random.Random(20260928)
            queue = self.make()
            model: deque[str] = deque()
            for _ in range(100_000):
                if rng.randrange(4) < 2 or not model:
                    value = f"value-{rng.randrange(100_000)}"
                    if queue.push(value) is not False:
                        model.append(value)
                else:
                    self.assertEqual(queue.pop(), model.popleft())
                self.assertEqual(len(queue), len(model))
                self.assertEqual(queue.is_empty(), not model)
                if model:
                    self.assertEqual(queue.front(), model[0])

        def test_pop_releases_the_item(self) -> None:
            queue = self.make()
            payload = _Payload()
            ref = weakref.ref(payload)
            queue.push(payload)
            queue.push(_Payload())  # keeps the queue non-empty after the pop
            del payload
            self.assertIsNotNone(ref())  # the queue still holds it
            queue.pop()
            gc.collect()
            self.assertIsNone(ref())  # popped and no longer referenced

        def test_empty_queue_raises(self) -> None:
            queue = self.make()
            self.assertTrue(queue.is_empty())
            for operation in (queue.pop, queue.front):
                with self.assertRaises(QueueUnderflowError):
                    operation()
            # Still an IndexError, like list.pop() on an empty list.
            with self.assertRaises(IndexError):
                queue.pop()

        def test_drain_and_reuse(self) -> None:
            queue = self.make()
            for value in (1, 2, 3):
                queue.push(value)
            self.assertEqual([queue.pop() for _ in range(3)], [1, 2, 3])
            self.assertTrue(queue.is_empty())
            queue.push(4)
            self.assertEqual(queue.front(), 4)
            self.assertEqual(queue.pop(), 4)


class ArrayQueueTest(Shared.Base):
    def make(self) -> ArrayQueue[int]:
        return ArrayQueue()

    def test_growth_after_wrap_keeps_order(self) -> None:
        queue: ArrayQueue[int] = ArrayQueue()
        model: deque[int] = deque()
        for value in range(10, 90, 10):  # eight pushes fill the buffer
            queue.push(value)
            model.append(value)
        for _ in range(3):
            self.assertEqual(queue.pop(), model.popleft())
        for value in (90, 100, 110):  # the tail wraps to the start
            queue.push(value)
            model.append(value)
        self.assertEqual(len(queue), len(model))
        queue.push(120)  # the buffer is full while wrapped: this push grows it
        model.append(120)
        drained = [queue.pop() for _ in range(len(queue))]
        self.assertEqual(drained, list(model))

    def test_million_element_drain(self) -> None:
        queue: ArrayQueue[int] = ArrayQueue()
        for value in range(1_000_000):
            queue.push(value)
        self.assertEqual(len(queue), 1_000_000)
        drained = [queue.pop() for _ in range(len(queue))]
        self.assertEqual(drained, list(range(1_000_000)))
        self.assertTrue(queue.is_empty())


class LinkedQueueTest(Shared.Base):
    def make(self) -> LinkedQueue[int]:
        return LinkedQueue()

    def test_million_element_drain(self) -> None:
        queue: LinkedQueue[int] = LinkedQueue()
        for value in range(1_000_000):
            queue.push(value)
        self.assertEqual(queue.front(), 0)
        drained = [queue.pop() for _ in range(len(queue))]
        self.assertEqual(drained, list(range(1_000_000)))
        self.assertTrue(queue.is_empty())
        del queue  # a million nodes are released iteratively, no recursion


class RingQueueTest(Shared.Base):
    def make(self) -> RingQueue[int]:
        return RingQueue(8)

    def test_capacity_is_number_of_slots(self) -> None:
        queue: RingQueue[int] = RingQueue(8)
        for value in range(8):
            self.assertTrue(queue.push(value))
            self.assertEqual(len(queue), value + 1)
        self.assertTrue(queue.full())
        self.assertFalse(queue.push(99))
        self.assertEqual(len(queue), 8)
        self.assertEqual(queue.front(), 0)
        self.assertEqual([queue.pop() for _ in range(8)], list(range(8)))
        self.assertTrue(queue.is_empty())

    def test_capacity_must_be_positive(self) -> None:
        for capacity in (0, -1):
            with self.assertRaises(ValueError):
                RingQueue(capacity)

    def test_wrap_100_000_pushes_and_pops(self) -> None:
        queue: RingQueue[int] = RingQueue(8)
        for expected in range(100_000):
            self.assertTrue(queue.push(expected))
            if len(queue) == 8:
                for want in range(expected - 7, expected + 1):
                    self.assertEqual(queue.pop(), want)

    def test_million_element_drain(self) -> None:
        queue: RingQueue[int] = RingQueue(1_000_000)
        for value in range(1_000_000):
            queue.push(value)
        self.assertTrue(queue.full())
        drained = [queue.pop() for _ in range(len(queue))]
        self.assertEqual(drained, list(range(1_000_000)))


class DequeDemoTest(unittest.TestCase):
    def test_sliding_window_max(self) -> None:
        values = [1, 3, -1, -3, 5, 3, 6, 7]
        self.assertEqual(deque_demo.sliding_window_max(values, 3),
                         [3, 3, 5, 5, 6, 7])

    def test_sliding_window_width_one(self) -> None:
        self.assertEqual(deque_demo.sliding_window_max([4, -2, 7], 1),
                         [4, -2, 7])

    def test_sliding_window_wider_than_list(self) -> None:
        self.assertEqual(deque_demo.sliding_window_max([4, 2], 3), [])

    def test_sliding_window_rejects_zero_width(self) -> None:
        with self.assertRaises(ValueError):
            deque_demo.sliding_window_max([1, 2, 3], 0)


class DemoOutputTest(unittest.TestCase):
    def check(self, main: Callable[[], None], expected_name: str) -> None:
        expected = (HERE / "expected" / expected_name).read_text()
        self.assertEqual(run_main(main), expected.replace("\r", ""))

    def test_array_queue_demo(self) -> None:
        self.check(array_queue_demo.main, "array_queue.txt")

    def test_linked_queue_demo(self) -> None:
        self.check(linked_queue_demo.main, "linked_queue.txt")

    def test_deque_demo(self) -> None:
        self.check(deque_demo.main, "deque_demo.txt")


if __name__ == "__main__":
    unittest.main()
