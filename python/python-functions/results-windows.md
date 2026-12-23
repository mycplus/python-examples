# Windows results, Python functions, closures and decorators

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
Intel64 Family 6 Model 158 Stepping 10, GenuineIntel
```
exit code: 0

## Unit tests
```text
test_live_closures_and_fib_small (test_functions.TestComputation.test_live_closures_and_fib_small) ... ok
test_closure_and_binding (test_functions.TestHand.test_closure_and_binding) ... ok
test_defaults_and_order (test_functions.TestHand.test_defaults_and_order) ... ok
test_wraps (test_functions.TestHand.test_wraps) ... ok
test_closure_loop (test_functions.TestMeasurements.test_closure_loop) ... ok
test_fibonacci_counts (test_functions.TestMeasurements.test_fibonacci_counts) ... ok
test_hits_and_timing (test_functions.TestMeasurements.test_hits_and_timing) ... ok
test_mutable_defaults_and_counter (test_functions.TestMeasurements.test_mutable_defaults_and_counter) ... ok
test_order_and_trace (test_functions.TestMeasurements.test_order_and_trace) ... ok
test_repeat_and_counter_decorator (test_functions.TestMeasurements.test_repeat_and_counter_decorator) ... ok

----------------------------------------------------------------------
Ran 10 tests in 0.001s

OK
```
exit code: 0

## ruff check
```text
All checks passed!
```
exit code: 0

## hand_check.py
```text
{
  "adder": {
    "argument": 5,
    "outer": 10,
    "result": 15,
    "cell": 10
  },
  "late_binding_three": {
    "bad": [
      20,
      20,
      20
    ],
    "good": [
      0,
      10,
      20
    ],
    "bad_unique": 1,
    "good_unique": 3
  },
  "mutable_default": {
    "bad_calls": [
      [
        1,
        2,
        3
      ],
      [
        1,
        2,
        3
      ],
      [
        1,
        2,
        3
      ]
    ],
    "good_calls": [
      [
        1
      ],
      [
        2
      ],
      [
        3
      ]
    ]
  },
  "order": {
    "double_outside": 8,
    "add_outside": 7
  },
  "trace": {
    "result": "pong",
    "log": [
      "enter outer",
      "enter inner",
      "body",
      "exit inner",
      "exit outer"
    ]
  },
  "wraps": {
    "plain": {
      "name": "wrapper",
      "doc": "Wrapper doc.",
      "signature": "(*args, **kwargs)",
      "has_wrapped": false,
      "unwraps_to_add": false
    },
    "wrapped": {
      "name": "add",
      "doc": "Add two numbers.",
      "signature": "(a, b)",
      "has_wrapped": true,
      "unwraps_to_add": true
    }
  }
}
```
exit code: 0

## experiments.py
```text
closure {'bad_values': [40, 40, 40, 40, 40], 'good_values': [0, 10, 20, 30, 40], 'bad_unique': 1, 'good_unique': 5}
defaults {'bad_calls': [[1, 2, 3], [1, 2, 3], [1, 2, 3]], 'good_calls': [[1], [2], [3]]}
counters {'first': [1, 3, 4], 'second': [1]}
order {'double_outside': 8, 'add_outside': 7} trace ['enter outer', 'enter inner', 'body', 'exit inner', 'exit outer']
metadata {'plain': {'name': 'wrapper', 'doc': 'Wrapper doc.', 'signature': '(*args, **kwargs)', 'has_wrapped': False, 'unwraps_to_add': False}, 'wrapped': {'name': 'add', 'doc': 'Add two numbers.', 'signature': '(a, b)', 'has_wrapped': True, 'unwraps_to_add': True}}
repeat {'values': [16, 16, 16], 'base_calls': 3} counted {'values': [5, 9, 13], 'base_calls': 3}
fib 832040 2692537 31 28 31
rows [{'n': 5, 'naive_calls': 15, 'cached_body_calls': 6, 'hits': 3, 'misses': 6}, {'n': 10, 'naive_calls': 177, 'cached_body_calls': 11, 'hits': 8, 'misses': 11}, {'n': 15, 'naive_calls': 1973, 'cached_body_calls': 16, 'hits': 13, 'misses': 16}, {'n': 20, 'naive_calls': 21891, 'cached_body_calls': 21, 'hits': 18, 'misses': 21}, {'n': 25, 'naive_calls': 242785, 'cached_body_calls': 26, 'hits': 23, 'misses': 26}, {'n': 30, 'naive_calls': 2692537, 'cached_body_calls': 31, 'hits': 28, 'misses': 31}]
timing {'naive_s': 0.24658, 'cached_s': 8.025e-06, 'ratio': 30724.6} overhead {'plain_ns': 69.5, 'wrapped_ns': 292.5, 'ratio': 4.21}
```
exit code: 0

