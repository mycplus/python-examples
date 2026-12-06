# Neural Networks and Multilayer Perceptrons

Companion code for [Neural Networks and Multilayer Perceptrons](https://www.mycplus.com/computer-science/ai/neural-networks-multilayer-perceptron/) on MYCPLUS. A 2-2-1 network computed by hand, in NumPy and in PyTorch, with a gradient check, one SGD step, a trained MLP on two moons and a C++ forward pass.

| File | What it is |
| --- | --- |
| `tiny.py` | The hand-computed forward pass, the NumPy and PyTorch versions, a central-difference gradient check and one SGD step; writes `cpp/params.txt` |
| `train.py` | Two moons: logistic baseline, 2-16-16-1 network, width and depth sweeps, decision surfaces, training history |
| `cpp/dense.cpp` | A C++17 forward pass for the tiny network, reading the weights from `params.txt` |
| `tests/` | 10 tests for forward equality, the hand values, the gradient check, the dead-unit zero gradient, the update identity, data shapes, the loss fall, the model comparison and reproducibility |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Two moons from scikit-learn, 1,000 rows, noise 0.2, split 700/300 and standardised on the training rows. The tiny network uses fixed weights so every number can be checked by hand.

## Run

```sh
python -m pip install -r requirements.txt
python tiny.py
python train.py
python -m unittest discover -s tests -v
g++ -O2 -std=c++17 -o dense cpp/dense.cpp && ./dense cpp/params.txt
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with PyTorch 2.15.0 and the pinned libraries.
- `ruff check` is clean.
- The 10 tests pass.
- `tiny.py` and `train.py` print the committed summaries exactly.
- The C++ forward pass matches the Python output on Linux, and the program exits non-zero if the difference exceeds 1e-12.
