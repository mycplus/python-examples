# Python concurrency by workload: threads, processes and asyncio

Companion code for [Python Concurrency: Threads, Processes and asyncio by Workload](https://www.mycplus.com/programming/python/python-concurrency/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `concurrency_lab.py` | Wait and CPU tasks, four runners (serial, threads, processes, asyncio), checksums, worker counts, `timeit.repeat` benchmark and `--smoke` mode |
| `tests/test_concurrency.py` | 8 tests for matching checksums, worker counts, invalid names, benchmark shape and hand values |
| `hand_check.py` | Sum-of-squares checksum 1240, four-task wait 14, two-task CPU 30 |
| `summarize_results.py` | Derives speedup ranges, worker counts and checksum summary into `summary.json` |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check, smoke benchmark and summary |
| `results/` | Benchmark, hand, smoke, summary, tests and Python versions for Windows and Ubuntu |

## Run

```sh
python concurrency_lab.py --out results/bench.json
python -m pytest -q
python concurrency_lab.py --smoke --out results/smoke.json
python summarize_results.py
```

The full benchmark takes about 20 seconds per machine. `--smoke` runs four tasks and two workers for correctness only. The code uses only the standard library; pytest is a development dependency. On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check, smoke and summary; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result

16 tasks, 8 workers, 12 reported CPUs, 5 repeats, wait 0.02 s, CPU inner 1,000,000. Windows 11 / Python 3.14.6 and Ubuntu 24.04.5 / Python 3.12.3:

| Workload | Threads | Processes | Asyncio |
| --- | --- | --- | --- |
| Wait-bound speedup over serial | 7.61 to 7.63x | 0.91 to 6.09x | 14.01 to 15.63x |
| CPU-bound speedup over serial | 0.98x | 2.05 to 4.22x | 0.98 to 0.99x |

Distinct workers on both workloads and both machines: serial 1, threads 8, processes 8, asyncio 1. Checksums: wait 1240, CPU 767996930, zero mismatches. The pool is created and closed inside every timed batch. `results/summary.json` holds the per-machine ratios and the raw seconds.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- 8 tests pass.
- `--smoke` checks that all four runners return the same checksum; timing is not asserted.
