# Python Setup for Machine Learning

Companion code for [Python Setup for Machine Learning: venv, uv, Jupyter and a First Check](https://www.mycplus.com/programming/python/python-machine-learning-setup/) on MYCPLUS. `check_env.py` reports the interpreter and package versions, fails when they disagree with `requirements.txt`, and trains a ten-line model so a broken environment is caught before any modelling.

| File | What it is |
| --- | --- |
| `check_env.py` | Python and platform report, version pin check with a non-zero exit on mismatch, and a ten-line iris model scored on 38 held-out rows |
| `requirements.txt` | The two pinned packages this example uses |
| `tests/` | Seven `unittest` tests for the version report, the mismatch logic and the model score |
| `tests/expected/check_env-tail.txt` | The stable part of the check output, compared in CI |
| `results/` | Captures from Windows 11 and Ubuntu 24.04.5, including the venv and uv paths |

## Run

```sh
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Ubuntu
python -m pip install -r requirements.txt
python check_env.py
python -m unittest discover -s tests -v
```

The first two lines of the check output name the interpreter and platform, so CI compares only the lines after them.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with the pinned versions.
- `ruff check` is clean.
- The seven tests pass.
- `check_env.py` prints the committed tail exactly: package versions, the pin check and the model accuracy.
