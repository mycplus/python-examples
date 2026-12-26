# Python functions, closures and decorators

Companion code for [Python Functions, Closures and Decorators Explained](https://www.mycplus.com/programming/python/python-functions-closures-decorators/) on MYCPLUS. Closures, decorators you can copy, and the mistakes that raise no error.

| File | What it is |
| --- | --- |
| `decorators.py` | Four decorators worth copying: a timer for normal and async functions, a retry, a registry and a cache |
| `traps.py` | Mistakes that raise no error, the cost of a wrapper, and `fib(30)` with a cache and with a loop |
| `functions_lab.py` | Closures, counter factory, double/add_one/mark/repeat/count_calls decorators, `wraps` comparison and cached Fibonacci |
| `hand_check.py` | One closure, a three-item late-binding loop, mutable defaults, decorator order, trace and metadata |
| `experiments.py` | Five-closure binding, defaults, counters, order, wraps, repeat/count decorators, Fibonacci call counts, cache info and timings |
| `combine_timings.py` | Builds the Windows-to-Ubuntu timing range from the two captures |
| `tests/test_traps.py` | 12 tests for `decorators.py` and `traps.py` |
| `tests/test_functions.py` | 10 tests for hand values, loop binding, defaults, order, wraps, decorators, Fibonacci counts, cache info and a live run |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check and experiments; writes `results-windows.md` |
| `results/` | Captures from Windows 11 and Ubuntu 24.04.5, `python-windows.txt`, `python-ubuntu.txt`, `timing-range.json` |

## Run

```sh
python decorators.py
python traps.py
python hand_check.py
python experiments.py
python -m unittest discover -s tests -v
```

The code uses only the standard library. `combine_timings.py` expects `results/functions-windows.json` and `results/functions-ubuntu.json` and writes `results/timing-range.json`. On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check and experiments and writes `results-windows.md`. Set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Timing

`timeit.repeat`, fastest of five batches. Naive `fib(30)` is one call per batch. The cold cached `fib(30)` clears the cache and runs 200 calls per batch, then divides by 200. Plain and counted `add` run 200,000 calls per batch. The Windows and Ubuntu ratios are 30,927.7 and 32,627.5 for the cache, and 4.09 and 4.44 for the counting wrapper. Call counts and outputs are identical on both systems.

The cache ratio compares against a recursion that repeats its own work. A plain loop needs 0.5 to 0.6 microseconds for `fib(30)`, the cached recursion about 4 from an empty cache (`traps.py`, Python 3.12 to 3.14).

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- The 22 tests pass.
- The JSON is checked against bounds: hand values, closure binding, mutable defaults, decorator order and trace, metadata, repeat/count decorators, Fibonacci counts and cache info.
