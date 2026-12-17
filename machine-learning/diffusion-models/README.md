# Diffusion Models

Companion code for [Diffusion Models](https://www.mycplus.com/computer-science/ai/diffusion-models/) on MYCPLUS. Forward noising, a trained reverse denoiser and sampling on a two-moon dataset.

| File | What it is |
| --- | --- |
| `diffusion.py` | The β schedule, the forward marginal, the reverse step, the posterior mean and the 2D denoiser |
| `hand_check.py` | The forward value, the posterior identity and the marginal statistics |
| `experiments.py` | Training, sampling at 200 and 50 steps, nearest-neighbour distances and the denoising error |
| `tests/` | 10 tests for the schedule, the forward and reverse formulas, the output shapes, training progress and the data |
| `results/` | The hand check on Windows 11 (`hand.txt`, `hand-windows.json`) and Ubuntu 24.04.5 (`hand-ubuntu.*`), the experiment on Ubuntu 24.04.5 (`experiments-ubuntu.txt`, `diffusion-ubuntu.json`, `diffusion.json`), and the six CI runs on Ubuntu and Windows (`ci-runner.txt`) |

## Data

A two-moon set generated with fixed seeds: 4,000 training points and 500 held-out points, with Gaussian jitter.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with PyTorch 2.15.0, NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 10 tests pass.
- The JSON is checked against bounds: the generated nearest-neighbour distance stays below 0.03 and within three times the real distance, the 50-step sampler is more than three times worse than the 200-step one, and every denoising error is finite and small.
- Training is checked with tolerances; the distances match across builds and the timings differ with the machine.
