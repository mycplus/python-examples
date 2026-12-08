# Long Short-Term Memory

Companion code for [Long Short-Term Memory](https://www.mycplus.com/computer-science/ai/long-short-term-memory/) on MYCPLUS. A hand-computed LSTM cell checked against PyTorch, then an LSTM and a plain RNN on the same delayed-recall task, with the forget gate and first-step gradient measured.

| File | What it is |
| --- | --- |
| `lstm.py` | The hand cell, the PyTorch comparison and a manual gate loop over trained weights |
| `tiny_check.py` | The one-step hand computation and its agreement with `LSTMCell` |
| `experiments.py` | Delayed recall at lengths 5, 10, 20 and 40 for an LSTM and an RNN, first-step gradients, parameter counts and a forget-gate trace |
| `tests/` | 9 tests for the hand values, the PyTorch agreement, gate bounds, the cell update, parameter counts, data shapes, a short-delay LSTM and the gate trace |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Synthetic sequences generated with fixed seeds: random values in [0, 1], the target is the first value. 512 training and 256 test sequences per length.

## Run

```sh
python -m pip install -r requirements.txt
python tiny_check.py
python experiments.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with PyTorch 2.15.0 and the pinned libraries.
- `ruff check` is clean.
- The 9 tests pass.
- The JSON is checked against bounds: the LSTM stays below 0.01 at lengths 5 and 10, the RNN exceeds 0.02 at length 40, and the LSTM's first-step gradient at 40 is larger than the RNN's. The length-40 training value is printed but not asserted, because it differs between CPU builds.
- Training is checked with tolerances, because the RNN's fixed-budget result differs between CPU builds; the article reports that difference.
