# Random Forest

Companion code for [Random Forest](https://www.mycplus.com/computer-science/ai/random-forest/) on MYCPLUS. A single tree against bagging and a random forest on 8x8 digits, with a manual vote and out-of-bag check, a tree-count curve and a comparison of MDI against permutation importance.

| File | What it is |
| --- | --- |
| `forest.py` | The digits split, the tree-vote helper and the manual out-of-bag score |
| `hand_check.py` | A three-tree probability average and vote, and the manual OOB against scikit-learn |
| `experiments.py` | The model comparison, tree-count and max-features sweeps, and both importance measures |
| `tests/` | 9 tests for the split, the probability average, the vote, the argmax and manual OOB |
| `results/` | Captured output and JSON from Windows 11 (`experiments.txt`, `hand.txt`, `*-windows.json`) and Ubuntu 24.04.5 (`*-ubuntu.*`), and the six CI runs on Ubuntu and Windows (`ci-runner.txt`) |

## Data

scikit-learn's handwritten digits: 1,797 images of 8x8 pixels, 64 features in [0, 1], ten classes, split 70/30 with stratification (1,257 training and 540 test).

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
- The 9 tests pass.
- The JSON is checked against bounds: the three-tree probability average matches the forest, the manual OOB equals scikit-learn's, the forest beats bagging and bagging beats the single tree, all-features bagging scores below sqrt, OOB with one tree is below 0.5, and MDI and permutation importance disagree on r4c4.
