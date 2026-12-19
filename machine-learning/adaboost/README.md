# AdaBoost

Companion code for [AdaBoost](https://www.mycplus.com/computer-science/ai/adaboost/) on MYCPLUS. A from-scratch discrete AdaBoost with decision stumps, a hand-worked tiny dataset, a breast-cancer experiment and a label-noise comparison.

| File | What it is |
| --- | --- |
| `adaboost.py` | The breast-cancer split, the tiny dataset and the from-scratch boosting loop |
| `hand_check.py` | The tiny errors, alphas, weights and votes against scikit-learn, and the breast agreement |
| `experiments.py` | Single stump, stump-count sweep, random-forest baseline, label-noise test |
| `tests/` | 9 tests for the tiny weights and alpha, the vote, normalisation and the breast agreement |
| `results/` | Ubuntu 24.04.5 run of the current script (`*-ubuntu.*`, `python-ubuntu.txt`), an earlier Windows 11 run without the ten-draw noise repeats (`experiments.txt`, `hand.txt`, `*-windows.json`), and the CI runs (`ci-runner.txt`) |

## Data

scikit-learn's breast-cancer set: 569 samples, 30 features, binary label, stratified 70/30 split (398 training and 171 test). The tiny dataset is eight points on a line.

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
- The JSON is checked against bounds: the tiny errors and alphas match scikit-learn, the from-scratch breast errors and alphas agree within 1e-12 and predict all rows identically, 200 stumps beat the single stump and the forest, and at 20 percent label noise AdaBoost scores below the forest. Over ten independent label-flip draws at 10 and 20 percent noise, AdaBoost's mean accuracy is below the forest's and it trails in at least eight of the ten draws.
