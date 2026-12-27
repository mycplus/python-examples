# Python classes and dataclasses: a small experiment tracker

Companion code for [Python Classes and Dataclasses: Building a Small Experiment Tracker](https://www.mycplus.com/programming/python/python-classes-dataclasses/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `tracker.py` | The tracker from the article: a frozen `Config`, a `Run` and a `Tracker` that writes `runs.jsonl` and never repeats a run |
| `pitfalls.py` | Dataclass mistakes that raise no error, and the size and creation time of six kinds of record |
| `tracker_lab.py` | `Config` (frozen), `Run`, `RunSlots`, `PlainRun`, lean records and the `Tracker` with summary, best, filter and JSON |
| `hand_check.py` | Three-run mean, equality, frozen config, default factory and four validation rejections |
| `experiments.py` | `tracemalloc` memory by class style, equality/repr/hash, signature, shared class list and tracker results |
| `tests/test_tracker.py` | 14 tests for `tracker.py` and `pitfalls.py` |
| `tests/test_classes.py` | 10 tests for hand values, memory, equality/config, defaults, validation, fields/slots and the tracker |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check and experiments; writes `results-windows.md` |
| `results/` | Captures from Windows 11 and Ubuntu 24.04.5, `python-windows.txt`, `python-ubuntu.txt` |

## Run

```sh
python tracker.py
python pitfalls.py
python hand_check.py
python experiments.py
python -m unittest discover -s tests -v
```

On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check and experiments and writes `results-windows.md`. Set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Memory protocol

20,000 objects, preallocated list, `tracemalloc` current bytes before and after filling; minimum of three runs. The lean record has three scalar fields; the full run has metrics and tags. Windows 11 / Python 3.14.6: 96, 96 and 56 bytes for lean plain, dataclass and slots; 368, 368 and 328 for the full record. Ubuntu 24.04.5 / Python 3.12.3: 88, 88 and 56; 360, 360 and 328. The difference of 8 bytes comes from the Python version, not from the system: Python 3.13 and 3.14 on Ubuntu also give 96 and 368. Bytes are interpreter-specific; slots removes `__dict__`, not nested containers.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- The 24 tests pass.
- The JSON is checked against bounds: hand arithmetic, memory ordering, equality/config, default factory, validation, field details, slots and tracker results.
