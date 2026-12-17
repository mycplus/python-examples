# Generative Adversarial Networks

Companion code for [Generative Adversarial Networks](https://www.mycplus.com/computer-science/ai/generative-adversarial-network/) on MYCPLUS. An eight-Gaussian GAN trained across five seeds, with mode coverage measured beside the losses.

| File | What it is |
| --- | --- |
| `gan.py` | The eight-Gaussian data, the generator and discriminator, the training loop and the coverage metric |
| `experiments.py` | Five seeds, coverage counts, nearest-neighbour distances, and the best and collapsed runs |
| `tests/` | 9 tests for coverage, the network shapes, the data radius, the training history and the noise |
| `results/` | Captured output and JSON from Windows 11 (`experiments.txt`, `gan-windows.json`) and Ubuntu 24.04.5 (`experiments-ubuntu.txt`, `gan-ubuntu.json`), and the six CI runs on Ubuntu and Windows (`ci-runner.txt`) |

## Data

Eight Gaussians on a circle of radius 2, standard deviation 0.10, with fixed seeds.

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
- The JSON is checked against bounds: the best seed covers all eight modes, the worst covers at most three, at least two seeds cover all eight, and the real nearest-neighbour distance is below 0.02.
- The mode pattern is checked rather than exact losses, because the two builds differ in the third decimal.
