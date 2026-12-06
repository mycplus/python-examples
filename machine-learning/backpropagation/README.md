# Backpropagation

Companion code for [Backpropagation](https://www.mycplus.com/computer-science/ai/backpropagation/) on MYCPLUS. A hand-written backward pass for a multilayer perceptron, checked against central differences and PyTorch autograd, then trained on two moons.

| File | What it is |
| --- | --- |
| `backprop.py` | Forward pass, manual backward pass, central-difference gradient check, SGD training and a sign-flip mode |
| `experiment.py` | Tiny 2-2-1 gradients, a 3-4-4-1 deep check, two-moons training, the sign-flipped run, and a PyTorch comparison |
| `tests/` | 12 tests for the tiny loss, finite differences, autograd, dead-unit zeros, the update direction, the deep check, training accuracy, the sign-flip penalty and shapes |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Two moons from scikit-learn, 1,000 rows, noise 0.2, split 700/300 and standardised on the training rows. The tiny and deep checks use fixed or seeded synthetic data so the gradients are reproducible.

## Run

```sh
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with PyTorch 2.15.0 and the pinned libraries.
- `ruff check` is clean.
- The 12 tests pass.
- The experiment output is printed, and the JSON is checked against bounds: tiny loss, finite-difference errors, autograd agreement, training accuracy, the sign-flip penalty and the PyTorch match.
- Training is compared with tolerances rather than exact equality, because float64 reductions can still differ in the last digits between CPU builds.
