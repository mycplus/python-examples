# Python lists, tuples, dictionaries and sets

Companion code for [Python Lists, Tuples, Dictionaries and Sets](https://www.mycplus.com/programming/python/python-lists-tuples-dictionaries-sets/) on MYCPLUS. A deterministic 200,000-row event log, membership and scaling timings, order-preserving deduplication, counting, tuple keys and container memory.

| File | What it is |
| --- | --- |
| `containers.py` | The seeded log, the query generator and the container helpers |
| `hand_check.py` | The six-row log: unique order, membership, counts and pair keys |
| `experiments.py` | Membership at 200,000 rows, four list sizes, dedupe, counting, tuple and string keys, memory and grouping |
| `tests/` | 9 tests for the seeded log, membership agreement, order, counts, keys, sizes and the hand check |
| `results/` | Ubuntu 24.04.5 runs of the current script on Python 3.12, 3.13 and 3.14 (`experiments-ubuntu*.txt`, `*-ubuntu.json`), an earlier Windows 11 run with the first timing method (`experiments.txt`, `*-windows.json`), and the CI runs (`ci-runner.txt`) |

## Run

```sh
python hand_check.py
python experiments.py
python -m unittest discover -s tests -v
```

The code uses the standard library only. For linting, install `requirements-dev.txt`.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- The 9 tests pass.
- Timings are the fastest of 5 single list scans and the fastest of 15 batches for everything else, with `timeit`. Only the ratios and the direction are checked, because the milliseconds depend on the machine.
- The JSON is checked against loose bounds: the exact list comparison counts at each size, the seeded row and unique counts, the 804 hits, the list membership time far above the set, the dedupe order, equal counts, tuple and string keys agreeing, the grouping total and the container size order.
