# Gradient descent and optimization algorithms

Companion code for [Gradient Descent and Optimization Algorithms](https://www.mycplus.com/computer-science/ai/gradient-descent/) on MYCPLUS. A learning-rate sweep on a quadratic, momentum and Adam on an ill-conditioned quadratic, and batch, mini-batch and SGD on a least-squares problem with a known closed-form optimum.

| File | What it is |
| --- | --- |
| `optim.py` | The w² trajectory, the 2D quadratic optimizers, and the batch, mini-batch and SGD least-squares curves |
| `hand_check.py` | Three steps at four learning rates and the 2D quadratic steps |
| `experiments.py` | The learning-rate table, the optimizer comparison and the least-squares grids and learning curves |
| `repeats.py` | 20 seeds per mini-batch and SGD rate, a decaying rate, the batch stability limit, 200 random starts in an aligned and a rotated valley, and a saddle point |
| `tests/` | 14 tests for the hand steps, the rate sweep, the optimizers, the design, the three curves, orientation and the saddle |
| `results/` | Ubuntu 24.04.5 run of the current scripts (`*-ubuntu.*`), an earlier Windows 11 run made before `repeats.py` (`experiments.txt`, `hand.txt`, `*-windows.json`), and the CI runs (`ci-runner.txt`) |

## Data

Two synthetic quadratics with known minima, and scikit-learn's diabetes regression set (442 rows, 10 standardised features plus an intercept, mean squared error) with a closed-form RMSE of 53.4761.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python repeats.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 14 tests pass.
- The JSON is checked against bounds: the seven learning-rate rows, the five quadratic runs, the diabetes optimum and Gram eigenvalues, the batch, mini-batch and SGD rates, the chosen final RMSEs, the divergence at batch rate 0.3 the three 200-point curves, the seed spread and decayed rate, the stability limit, the settling steps in both valleys and the saddle.
