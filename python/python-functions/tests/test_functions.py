"""Tests for PY07: closures, late binding, mutable defaults, decorator order, wraps and cache counts."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import functions_lab as lab

HERE = Path(__file__).resolve().parents[1]
DATA = json.loads((HERE / "results" / "functions-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((HERE / "results" / "hand-windows.json").read_text(encoding="utf-8"))


class TestHand(unittest.TestCase):
    def test_closure_and_binding(self) -> None:
        self.assertEqual(HAND["adder"], {"argument": 5, "outer": 10, "result": 15, "cell": 10})
        self.assertEqual(HAND["late_binding_three"], {"bad": [20, 20, 20], "good": [0, 10, 20], "bad_unique": 1, "good_unique": 3})

    def test_defaults_and_order(self) -> None:
        self.assertEqual(HAND["mutable_default"], {"bad_calls": [[1, 2, 3], [1, 2, 3], [1, 2, 3]], "good_calls": [[1], [2], [3]]})
        self.assertEqual(HAND["order"], {"double_outside": 8, "add_outside": 7})
        self.assertEqual(HAND["trace"], {"result": "pong", "log": ["enter outer", "enter inner", "body", "exit inner", "exit outer"]})

    def test_wraps(self) -> None:
        plain = HAND["wraps"]["plain"]
        wrapped = HAND["wraps"]["wrapped"]
        self.assertEqual((plain["name"], plain["doc"], plain["signature"], plain["has_wrapped"], plain["unwraps_to_add"]), ("wrapper", "Wrapper doc.", "(*args, **kwargs)", False, False))
        self.assertEqual((wrapped["name"], wrapped["doc"], wrapped["signature"], wrapped["has_wrapped"], wrapped["unwraps_to_add"]), ("add", "Add two numbers.", "(a, b)", True, True))


class TestMeasurements(unittest.TestCase):
    def setUp(self) -> None:
        self.closure = DATA["closure"]
        self.defaults = DATA["mutable_default"]
        self.fib = DATA["fib"]

    def test_closure_loop(self) -> None:
        self.assertEqual(self.closure["bad_values"], [40, 40, 40, 40, 40])
        self.assertEqual(self.closure["good_values"], [0, 10, 20, 30, 40])
        self.assertEqual((self.closure["bad_unique"], self.closure["good_unique"]), (1, 5))

    def test_mutable_defaults_and_counter(self) -> None:
        self.assertEqual(self.defaults["bad_calls"], [[1, 2, 3], [1, 2, 3], [1, 2, 3]])
        self.assertEqual(self.defaults["good_calls"], [[1], [2], [3]])
        self.assertEqual(DATA["counter"], {"first": [1, 3, 4], "second": [1]})

    def test_order_and_trace(self) -> None:
        self.assertEqual(DATA["order"], {"double_outside": 8, "add_outside": 7})
        self.assertEqual(DATA["trace"], {"result": "pong", "log": ["enter outer", "enter inner", "body", "exit inner", "exit outer"]})

    def test_repeat_and_counter_decorator(self) -> None:
        self.assertEqual(DATA["repeat"], {"values": [16, 16, 16], "base_calls": 3})
        self.assertEqual(DATA["counted"], {"values": [5, 9, 13], "base_calls": 3})

    def test_fibonacci_counts(self) -> None:
        f = self.fib
        self.assertEqual((f["value"], f["value_cached"], f["naive_calls"], f["cached_body_calls"]), (832040, 832040, 2692537, 31))
        self.assertEqual((f["hits"], f["misses"], f["maxsize"], f["currsize"]), (28, 31, None, 31))
        self.assertEqual([(r["n"], r["naive_calls"], r["cached_body_calls"], r["hits"], r["misses"]) for r in f["rows"]], [
            (5, 15, 6, 3, 6), (10, 177, 11, 8, 11), (15, 1973, 16, 13, 16), (20, 21891, 21, 18, 21), (25, 242785, 26, 23, 26), (30, 2692537, 31, 28, 31)])

    def test_hits_and_timing(self) -> None:
        f = self.fib
        self.assertEqual(f["hits"] + f["misses"], 59)
        self.assertEqual(f["cached_body_calls"], f["misses"])
        self.assertGreater(f["timing"]["ratio"], 1000)
        self.assertGreater(DATA["overhead"]["wrapped_ns"], DATA["overhead"]["plain_ns"])
        self.assertGreater(DATA["overhead"]["ratio"], 1.0)
        self.assertEqual(DATA["settings"]["fib_n"], 30)
        self.assertEqual(DATA["settings"]["timing_repeat"], 5)


class TestComputation(unittest.TestCase):
    def test_live_closures_and_fib_small(self) -> None:
        self.assertEqual(lab.make_adder(10)(5), 15)
        self.assertEqual([f(10) for f in lab.make_multipliers_bad(3)], [20, 20, 20])
        self.assertEqual([f(10) for f in lab.make_multipliers_good(3)], [0, 10, 20])
        self.assertEqual(lab.double_outside(3), 8)
        self.assertEqual(lab.add_outside(3), 7)
        lab.square_base_calls = 0
        self.assertEqual(lab.square(4), [16, 16, 16])
        self.assertEqual(lab.square_base_calls, 3)
        lab.naive_calls = 0
        self.assertEqual(lab.fib_naive(15), 610)
        self.assertEqual(lab.naive_calls, 1973)
        lab.fib_cached.cache_clear()
        lab.cached_calls = 0
        self.assertEqual(lab.fib_cached(15), 610)
        self.assertEqual(lab.cached_calls, 16)
        self.assertEqual(lab.fib_cached.cache_info().hits, 13)
        self.assertEqual((lab.fib_cached.cache_info().misses, lab.fib_cached.cache_info().maxsize), (16, None))


if __name__ == "__main__":
    unittest.main()
