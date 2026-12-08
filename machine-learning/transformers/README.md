# Transformers

Companion code for [Transformers](https://www.mycplus.com/computer-science/ai/transformers/) on MYCPLUS. A pre-norm transformer block, a hand-checked layer norm, and an ablation of attention, the feed-forward layer, residuals and layer normalisation on delayed recall.

| File | What it is |
| --- | --- |
| `transformer.py` | The block, the ablations, the per-head weights and a hand layer normalisation |
| `hand_check.py` | The layer-norm check against PyTorch and a small forward-shape check |
| `experiments.py` | Six block variants at length 160, their errors, parameters and timings, and per-head attention weights |
| `tests/` | 9 tests for layer norm, output shapes, per-head weights, parameter counts, permutation invariance and reproducibility |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Synthetic sequences generated with fixed seeds: random values in [0, 1], the target is the first value. 512 training and 256 test sequences at length 160.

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
- The 9 tests pass.
- The JSON is checked against bounds: every attention variant stays below 0.005, the no-attention control exceeds 0.05, the single head puts more than 0.5 of its weight on position zero, and the parameter counts match.
- Training is checked with tolerances; the variants differ in the fourth decimal between CPU builds.
