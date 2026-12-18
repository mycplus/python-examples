# Support Vector Machines

Companion code for [Support Vector Machines](https://www.mycplus.com/computer-science/ai/support-vector-machines/) on MYCPLUS. A hand-checked linear SVM and RBF kernel, a from-scratch hinge-loss solver, and breast-cancer experiments covering scaling, C and gamma.

| File | What it is |
| --- | --- |
| `svm.py` | The data split, the hand kernel and the Pegasos hinge-loss solver |
| `hand_check.py` | The four-point linear SVM, its margin and the RBF kernel values |
| `experiments.py` | The from-scratch runs, three model comparison, scaling, C and gamma sweeps and the 2D margin model |
| `tests/` | 10 tests for the tiny SVM, kernel values, split shapes, scaling and hinge loss |
| `results/` | Captured output and JSON from Windows 11 (`experiments.txt`, `hand.txt`, `*-windows.json`) and Ubuntu 24.04.5 (`*-ubuntu.*`), and the six CI runs on Ubuntu and Windows (`ci-runner.txt`) |

## Data

scikit-learn's breast-cancer set: 569 samples, 30 features, binary label, split 70/30 with stratification and standardised on the training split.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 10 tests pass.
- The JSON is checked against bounds: the tiny SVM has margin 1.4142 and two support vectors, the manual decisions and RBF kernel match the library, the from-scratch solver reaches at least 0.94, scaled features beat raw ones by more than 0.02, C = 1 beats C = 0.01, and gamma = 1 scores below gamma = 0.01.
