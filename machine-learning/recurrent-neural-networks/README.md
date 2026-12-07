# Recurrent Neural Networks

Companion code for [Recurrent Neural Networks](https://www.mycplus.com/computer-science/ai/recurrent-neural-network/) on MYCPLUS. A hand-unrolled cell with backpropagation through time, a measured gradient-decay table, and a delayed-recall experiment across sequence lengths.

| File | What it is |
| --- | --- |
| `rnn.py` | Forward pass, manual BPTT, a central-difference check and the linearised chain factor |
| `tiny_check.py` | The three-step cell, its gradients against autograd and finite differences, and the chain table |
| `experiments.py` | Delayed recall at lengths 5, 10, 20 and 40 for an RNN, a dense model over the whole sequence and a last-step model |
| `tests/` | 12 tests for the tiny loss, autograd, finite differences, the state shape, chain decay and growth, data shapes and the recall results |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Synthetic sequences generated with fixed seeds: random values in [0, 1], target is the first value. 512 training and 256 test sequences per length.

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
- The 12 tests pass.
- The JSON is checked against bounds: the RNN solves length 5, fails at 20, the dense model stays low at every length, and the chain factor decays below one and grows above one.
- Training is checked with tolerances rather than exact equality, because the recurrent errors differ in the third decimal between CPU builds.
