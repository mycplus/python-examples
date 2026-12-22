# Python comprehensions, iterators and generators

Companion code for [Python Comprehensions, Iterators and Generators](https://www.mycplus.com/programming/python/python-comprehensions-iterators-generators/) on MYCPLUS. A million-item comparison of loops, comprehensions, generator expressions and lazy pipelines, plus line-by-line streaming of a million-line file.

| File | What it is |
| --- | --- |
| `pipelines.py` | The loop, comprehension, generator, `yield from`, `islice` and `Countdown` helpers |
| `hand_check.py` | The six-number case: forms, `next()`, `StopIteration`, single use, flattening and the iterator protocol |
| `experiments.py` | Loop against comprehension, sum against generator, take-ten pipeline, file streaming and peak memory |
| `laziness.py` | A log pipeline written with lists, generators and a plain loop; three ways to read a file; peak memory by file size; single use, closed files, `tee` and `splitlines` traps |
| `summarise_runs.py` | Timing ratios of `experiments.py` over all recorded runs, written to `results/run-ratios.txt` |
| `tests/` | 15 tests for the helpers, the hand-checked behaviour, the log pipeline and the traps |
| `results/` | Captured output from Windows 11 and Ubuntu 24.04.5 (Python 3.12 to 3.14), with the CI run in `ci-runner.txt` |

## Run

```sh
python hand_check.py
python experiments.py
python laziness.py
python -m unittest discover -s tests -v
```

The code uses the standard library only. For linting, install `requirements-dev.txt`.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- The 15 tests pass.
- The JSON is checked against bounds: the comprehension equals the loop, the generator equals the list, the take-ten values match, the million-line count matches, list peaks are tens of megabytes while generator peaks stay under 5 KB, and the single-use second pass is empty.
