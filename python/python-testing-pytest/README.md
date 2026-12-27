# Python testing with pytest: fixtures, parametrization and coverage

Companion code for [Python Testing with pytest: Fixtures, Parametrization and Coverage](https://www.mycplus.com/programming/python/python-testing-pytest/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `gradebook.py` | Grade boundaries, weighted mean, drop-lowest, CSV loader and student summary |
| `more_tests/test_found_later.py` | 4 cases for two bugs that the 54 tests had missed |
| `break_the_code.py` | Breaks `gradebook.py` in 44 small ways and counts how many each suite notices; also the coverage of each suite. About 40 seconds |
| `tests/test_grades.py` | 34 parametrized cases for grades, invalid scores, weights and dropping lows |
| `tests/test_csv.py` | 11 cases for loading, blank lines, summaries, bad headers and bad rows |
| `tests/test_fixtures.py` | 8 cases using function, module and session fixtures |
| `tests/test_session_other.py` | The second module that requests the session fixture |
| `tests/conftest.py` | Three counted fixtures and hooks that write `results/fixture-counts.json` |
| `hand_check.py` | Hand values for boundaries, weighted mean, drop-lowest and student means |
| `summarize_results.py` | Derives the article's counts from the captures into `summary.json` |
| `run_all.ps1` | Windows check: environment, pytest with coverage, ruff, hand check, summary |
| `results/` | Collection, baseline, full run, fixture counts, coverage before/after and summary from both systems |

## Run

```sh
python -m pytest --collect-only -q
python -m pytest -q -m "not edge" --cov=gradebook --cov-branch --cov-report=term-missing
python -m pytest -q --cov=gradebook --cov-branch --cov-fail-under=100
python -m pytest -q more_tests
python break_the_code.py
```

Install `requirements-dev.txt` first. The module under test uses only the standard library. On Windows, `.\run_all.ps1` runs environment, full pytest with coverage, ruff, hand check and the summary; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result

54 collected cases from 24 test functions. Baseline (`-m "not edge"`): 53 passed, 1 deselected, 61 of 62 statements and 23 of 24 branches (98.39% line, 95.83% branch, 97.67% combined). Full suite: 54 passed, 62 of 62 statements and 24 of 24 branches (100.0%). Fixture requests/setups: function 4/4, module 3/1, session 2/1; 11 tests use `tmp_path`. Windows 11 / Python 3.14.6 and Ubuntu 24.04.5 / Python 3.12.3 matched exactly. Both used pytest 9.0.2, pytest-cov 7.0.0 and coverage 7.13.1.

Two bugs were in `gradebook.py` while all 54 tests passed with 100 percent coverage: the letter came from the unrounded average (60.0 was printed with an F), and a file saved by Excel as CSV UTF-8 was refused. Both are fixed. `break_the_code.py` puts them back to show that the 54 tests do not notice.

With 100 percent coverage in every case, the tests without assertions notice 18 of 44 broken versions, the suite with one missing row 42, and the full suite 43.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- 54 cases pass; line and branch coverage meet the 100 percent gate.
- Bounds check the case counts, baseline and full pass counts, fixture counts, per-file cases, and the coverage totals.
