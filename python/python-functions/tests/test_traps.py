"""Tests for the copyable decorators and the silent mistakes."""

import asyncio
import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import decorators
import traps


def quiet(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        value = fn(*args)
    return value, out.getvalue()


class TestDecorators(unittest.TestCase):
    def test_timer_waits_for_async_functions(self):
        @decorators.timed
        async def pause():
            await asyncio.sleep(0.05)
            return 7

        value, text = quiet(lambda: asyncio.run(pause()))
        self.assertEqual(value, 7)
        self.assertGreaterEqual(float(text.split()[-2]), 0.05)
        self.assertEqual(pause.__name__, "pause")

    def test_timer_reports_when_the_function_fails(self):
        @decorators.timed
        def broken():
            raise ValueError

        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(ValueError):
            broken()
        self.assertIn("broken took", out.getvalue())

    def test_retry_gives_up_and_lets_other_errors_through(self):
        calls = []

        def always(error):
            calls.append(1)
            raise error

        with self.assertRaises(ConnectionError):
            quiet(decorators.retry(times=3, on=ConnectionError)(always), ConnectionError())
        self.assertEqual(len(calls), 3)
        with self.assertRaises(ValueError):
            quiet(decorators.retry(times=3, on=ConnectionError)(always), ValueError())
        self.assertEqual(len(calls), 4)

    def test_registry_returns_the_function_unchanged(self):
        def job():
            return 1

        self.assertIs(decorators.command("job")(job), job)
        self.assertIs(decorators.COMMANDS["job"], job)


class TestTraps(unittest.TestCase):
    def test_simple_timer_misses_async_and_generators(self):
        times = traps.timer_trap(0.1)
        self.assertGreaterEqual(times["normal"], 95)
        self.assertLess(times["async"], 10)
        self.assertLess(times["generator"], 10)

    def test_default_list_grows(self):
        self.assertEqual(traps.default_trap(), [[1], [1, 2], [1, 2, 3]])

    def test_cached_list_is_shared(self):
        self.assertEqual(traps.shared_result(), {"second call": ["cat", "dog", "OOPS"]})

    def test_cache_keys_depend_on_the_way_of_calling(self):
        self.assertEqual(traps.cache_keys(), {"calls": 5, "body runs": 4})

    def test_cached_method_keeps_the_object(self):
        self.assertEqual(traps.cached_method(), {"cache on a method": True, "cached_property": False})

    def test_cache_does_not_help_with_depth(self):
        self.assertEqual(traps.deep_recursion()["fib(2000)"], "RecursionError")

    def test_stacking(self):
        self.assertEqual(traps.stacking(), {"timer above retry": 1, "timer below retry": 3})

    def test_loop_agrees_with_the_known_value(self):
        self.assertEqual(traps.loop_fib(30), 832040)


if __name__ == "__main__":
    unittest.main()
