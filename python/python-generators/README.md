# Python comprehensions, iterators and generators

Companion code for [Python Comprehensions, Iterators and Generators](https://www.mycplus.com/programming/python/python-comprehensions-iterators-generators/) on MYCPLUS. A million-item comparison of loops, comprehensions, generator expressions and lazy pipelines, plus line-by-line streaming of a million-line file.

| File | What it is |
| --- | --- |
| `pipelines.py` | The loop, comprehension, generator, `yield from`, `islice` and `Countdown` helpers |
| `hand_check.py` | The six-number case: forms, `next()`, `StopIteration`, single use, flattening and the iterator protocol |
| `experiments.py` | Loop against comprehension, sum against generator, take-ten pipeline, file streaming and peak memory |
| `tests/` | 10 tests for the helpers and the hand-checked behaviour |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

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
- The 10 tests pass.
- The JSON is checked against bounds: the comprehension equals the loop, the generator equals the list, the take-ten values match, the million-line count matches, list peaks are tens of megabytes while generator peaks stay under 5 KB, and the single-use second pass is empty.
