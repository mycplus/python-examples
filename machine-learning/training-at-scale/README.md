# Training at Scale

Companion code for [Training at Scale](https://www.mycplus.com/computer-science/ai/training-at-scale/) on MYCPLUS. Gradient accumulation, warmup and cosine decay, batch-size scaling and clipping, measured on the transformer block from the previous article.

| File | What it is |
| --- | --- |
| `training.py` | The training loop, learning-rate schedules, accumulation and clipping |
| `transformer.py` | The transformer block, reused from the previous article |
| `experiments.py` | Accumulation equality, six schedule runs, three batch runs and three clipping runs |
| `tests/` | 9 tests for the schedule, gradient equality, accumulated training, loss history, clipping norms and data shapes |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Synthetic sequences generated with fixed seeds: random values in [0, 1], the target is the first value. 512 training and 256 test sequences at length 40.

## Run

```sh
python -m pip install -r requirements.txt
python experiments.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with PyTorch 2.15.0 and NumPy 2.5.5.
- `ruff check` is clean.
- The 9 tests pass.
- The JSON is checked against bounds: the accumulated and full-batch gradients agree, warmup beats constant at 0.03 and 0.05, both schedules fail at 0.08, and batch 512 at 0.08 is worse than at 0.01. Clipping is recorded but not asserted, because its direction flipped between builds.
- The stable results are checked with tight tolerances; the unstable regimes differ between builds and the article reports both.
