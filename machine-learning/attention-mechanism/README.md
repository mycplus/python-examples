# Attention Mechanism

Companion code for [Attention Mechanism](https://www.mycplus.com/computer-science/ai/attention-mechanism/) on MYCPLUS. A hand-computed scaled dot-product attention, the scaling factor demonstrated, and a single-head attention model on the delayed-recall task.

| File | What it is |
| --- | --- |
| `attention.py` | Hand attention, the PyTorch check and the attention recall model |
| `hand_check.py` | Scores, weights and output by hand, the scaling example, and the PyTorch agreement |
| `experiments.py` | Delayed recall at lengths 20, 40 and 80 for attention and an RNN, with attention weights and parameter counts |
| `tests/` | 10 tests for the hand values, row sums, PyTorch agreement, scaling, parameter count, weight shapes, a short-delay model and the first-position weight |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Synthetic sequences generated with fixed seeds: random values in [0, 1], the target is the first value. 512 training and 256 test sequences per length.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with PyTorch 2.15.0 and NumPy 2.5.5.
- `ruff check` is clean.
- The 10 tests pass.
- The JSON is checked against bounds: attention stays below 1e-6 at every length, its weight on position zero exceeds 0.99, the RNN exceeds 0.02 at length 40, and the parameter counts match.
- Training is checked with tolerances; the RNN's fixed-budget numbers differ between CPU builds, while the attention results are at machine precision in both.
